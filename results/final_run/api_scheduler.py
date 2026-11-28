from __future__ import annotations

import fcntl
import json
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Iterator, Mapping
from zoneinfo import ZoneInfo


class SchedulerLimitError(RuntimeError):
    def __init__(self, kind: str, details: dict[str, Any]) -> None:
        super().__init__(kind)
        self.kind = kind
        self.details = details


@dataclass(frozen=True)
class SchedulerConfig:
    max_requests_per_window: int = 10
    window_seconds: float = 60.0
    max_concurrent_requests: int = 1
    min_spacing_seconds: float = 6.0
    daily_caps_by_model: dict[str, int] = field(
        default_factory=lambda: {"default": 450}
    )
    default_model: str = "default"
    breaker_threshold: int = 8
    breaker_pause_seconds: float = 600.0
    daily_reset_timezone: str = "America/Los_Angeles"

    @classmethod
    def from_network_policy(cls, policy: Mapping[str, Any]) -> SchedulerConfig:
        caps = {
            str(model): int(cap)
            for model, cap in policy["per_model_daily_caps_pt"].items()
        }
        default_model = str(policy.get("default_daily_cap_model") or next(iter(caps)))
        return cls(
            max_requests_per_window=int(policy["max_requests_per_60s"]),
            window_seconds=float(policy["rolling_window_seconds"]),
            max_concurrent_requests=int(policy["max_concurrent_requests"]),
            min_spacing_seconds=float(policy["wait_between_requests_seconds"]),
            daily_caps_by_model=caps,
            default_model=default_model,
            breaker_threshold=int(policy["circuit_breaker_503_threshold"]),
            breaker_pause_seconds=float(policy["circuit_breaker_pause_seconds"]),
            daily_reset_timezone=str(policy["daily_quota_reset_timezone"]),
        )


@dataclass(frozen=True)
class SlotInfo:
    acquired_at_utc: str
    quota_date_pt: str
    model: str
    rolling_count: int
    consecutive_503: int
    daily_usage: int
    daily_cap: int
    wait_seconds: float
    breaker_pause_seconds: float
    breaker_open: bool


class RequestSlot:
    def __init__(self, scheduler: GeminiScheduler, info: SlotInfo) -> None:
        self.scheduler = scheduler
        self.info = info

    def record(
        self,
        http_status: int | None,
        retry_delay_s: float = 0.0,
        final_status: str = "pending",
    ) -> dict[str, Any]:
        return self.scheduler.record_outcome(
            self.info,
            http_status=http_status,
            retry_delay_s=retry_delay_s,
            final_status=final_status,
        )


class GeminiScheduler:
    def __init__(
        self,
        config: SchedulerConfig,
        state_path: Path,
        call_log_path: Path | None = None,
        time_fn: Callable[[], float] = time.time,
        monotonic_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        random_fn: Callable[[], float] = random.random,
    ) -> None:
        self.config = config
        self.state_path = Path(state_path)
        self.call_log_path = Path(call_log_path) if call_log_path else None
        self._time = time_fn
        self._monotonic = monotonic_fn
        self._sleep = sleep_fn
        self._random = random_fn
        self._thread_lock = RLock()
        self._state_lock_path = self.state_path.with_name(self.state_path.name + ".lock")
        self._concurrency_lock_path = self.state_path.with_name(
            self.state_path.name + ".concurrency.lock"
        )

    @contextmanager
    def slot(self, model: str | None = None) -> Iterator[RequestSlot]:
        model_name = str(model or self.config.default_model)
        if model_name not in self.config.daily_caps_by_model:
            raise SchedulerLimitError(
                "unknown_model",
                {
                    "model": model_name,
                    "known_models": sorted(self.config.daily_caps_by_model),
                },
            )
        with self._concurrency_lock():
            reserved: SlotInfo | None = None
            while True:
                wait_seconds = 0.0
                with self._state_transaction() as state:
                    self._normalize_state(state)
                    mono_now = self._monotonic()
                    wall_now = self._time()
                    starts = state["starts"]
                    counts = state["daily_counts_by_model"]
                    daily_usage = int(counts.get(model_name, 0))
                    daily_cap = int(self.config.daily_caps_by_model[model_name])
                    breaker_open_until = float(state.get("breaker_open_until", 0.0))
                    if breaker_open_until > wall_now:
                        wait_seconds = breaker_open_until - wall_now
                    elif len(starts) >= self.config.max_requests_per_window:
                        wait_seconds = (
                            float(starts[0]["at_monotonic"])
                            + self.config.window_seconds
                            - mono_now
                        )
                    elif starts and mono_now - float(starts[-1]["at_monotonic"]) < self.config.min_spacing_seconds:
                        wait_seconds = self.config.min_spacing_seconds - (
                            mono_now - float(starts[-1]["at_monotonic"])
                        )
                    elif daily_usage >= daily_cap:
                        raise SchedulerLimitError(
                            "daily_cap",
                            {
                                "quota_date_pt": state["quota_day_pt"],
                                "model": model_name,
                                "daily_usage": daily_usage,
                                "daily_cap": daily_cap,
                            },
                        )
                    else:
                        starts.append(
                            {"at_wall": wall_now, "at_monotonic": mono_now}
                        )
                        counts[model_name] = daily_usage + 1
                        state["daily_count"] = sum(int(value) for value in counts.values())
                        state["updated_at_utc"] = self._utc_iso(wall_now)
                        reserved = SlotInfo(
                            acquired_at_utc=self._utc_iso(wall_now),
                            quota_date_pt=str(state["quota_day_pt"]),
                            model=model_name,
                            rolling_count=len(starts),
                            consecutive_503=int(state.get("consecutive_503", 0)),
                            daily_usage=daily_usage + 1,
                            daily_cap=daily_cap,
                            wait_seconds=max(0.0, wait_seconds),
                            breaker_pause_seconds=float(
                                state.get("breaker_last_pause_seconds", 0.0)
                            ),
                            breaker_open=breaker_open_until > wall_now,
                        )
                if reserved is not None:
                    break
                if wait_seconds > 0:
                    self._sleep(wait_seconds)
                else:
                    self._sleep(0.01)
            assert reserved is not None
            yield RequestSlot(self, reserved)

    def snapshot(self) -> dict[str, Any]:
        with self._state_transaction() as state:
            self._normalize_state(state)
            wall_now = self._time()
            counts = dict(state["daily_counts_by_model"])
            default_usage = int(counts.get(self.config.default_model, 0))
            return {
                "quota_date_pt": str(state["quota_day_pt"]),
                "rolling_count": len(state["starts"]),
                "consecutive_503_count": int(state.get("consecutive_503", 0)),
                "daily_usage": default_usage,
                "daily_usage_by_model": {
                    model: int(counts.get(model, 0))
                    for model in self.config.daily_caps_by_model
                },
                "daily_cap": int(
                    self.config.daily_caps_by_model[self.config.default_model]
                ),
                "daily_caps_by_model": dict(self.config.daily_caps_by_model),
                "breaker_open": float(state.get("breaker_open_until", 0.0)) > wall_now,
                "breaker_pause_seconds": float(
                    state.get("breaker_last_pause_seconds", 0.0)
                ),
                "updated_at_utc": str(state.get("updated_at_utc", "")),
            }

    def record_outcome(
        self,
        slot_info: SlotInfo,
        http_status: int | None,
        retry_delay_s: float = 0.0,
        final_status: str = "pending",
    ) -> dict[str, Any]:
        with self._state_transaction() as state:
            self._normalize_state(state)
            wall_now = self._time()
            pause_seconds = 0.0
            if http_status == 503:
                state["consecutive_503"] = int(state.get("consecutive_503", 0)) + 1
                breaker_open_until = float(state.get("breaker_open_until", 0.0))
                if (
                    int(state["consecutive_503"]) >= self.config.breaker_threshold
                    and breaker_open_until <= wall_now
                ):
                    pause_seconds = self.config.breaker_pause_seconds
                    state["breaker_open_until"] = wall_now + pause_seconds
                    state["breaker_last_pause_seconds"] = pause_seconds
                    state["breaker_trips"] = int(state.get("breaker_trips", 0)) + 1
                else:
                    pause_seconds = float(state.get("breaker_last_pause_seconds", 0.0))
            else:
                state["consecutive_503"] = 0
                state["breaker_open_until"] = 0.0
                state["breaker_last_pause_seconds"] = 0.0
            state["updated_at_utc"] = self._utc_iso(self._time())
            daily_usage = int(state["daily_counts_by_model"].get(slot_info.model, 0))
            return {
                "acquired_at_utc": slot_info.acquired_at_utc,
                "quota_date_pt": slot_info.quota_date_pt,
                "model": slot_info.model,
                "rolling_count": slot_info.rolling_count,
                "consecutive_503_count": int(state["consecutive_503"]),
                "daily_usage": daily_usage,
                "daily_usage_by_model": {
                    model: int(state["daily_counts_by_model"].get(model, 0))
                    for model in self.config.daily_caps_by_model
                },
                "daily_cap": int(self.config.daily_caps_by_model[slot_info.model]),
                "daily_caps_by_model": dict(self.config.daily_caps_by_model),
                "retry_delay_s": max(0.0, float(retry_delay_s)),
                "circuit_breaker_pause_s": max(0.0, float(pause_seconds)),
                "breaker_open": float(state.get("breaker_open_until", 0.0)) > wall_now,
                "final_status": final_status,
            }

    @contextmanager
    def _concurrency_lock(self) -> Iterator[None]:
        with self._thread_lock:
            self._concurrency_lock_path.parent.mkdir(parents=True, exist_ok=True)
            with self._concurrency_lock_path.open("a+") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def _state_transaction(self) -> Iterator[dict[str, Any]]:
        self._state_lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self._state_lock_path.open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                state = self._load_state_unlocked()
                yield state
                self._save_state_unlocked(state)
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _load_state_unlocked(self) -> dict[str, Any]:
        if self.state_path.exists():
            try:
                loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    return loaded
            except (OSError, ValueError):
                pass
        day = self.quota_day(self._time())
        counts = self._daily_counts_from_log(day)
        return {
            "version": 2,
            "quota_day_pt": day,
            "starts": [],
            "daily_count": sum(counts.values()),
            "daily_counts_by_model": counts,
            "consecutive_503": 0,
            "breaker_open_until": 0.0,
            "breaker_last_pause_seconds": 0.0,
            "breaker_trips": 0,
            "updated_at_utc": "",
        }

    def _save_state_unlocked(self, state: dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.state_path.with_name(self.state_path.name + ".tmp")
        temp_path.write_text(
            json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temp_path.replace(self.state_path)

    def _normalize_state(self, state: dict[str, Any]) -> None:
        wall_now = self._time()
        mono_now = self._monotonic()
        day = self.quota_day(wall_now)
        if state.get("quota_day_pt") != day:
            state["quota_day_pt"] = day
            state["daily_counts_by_model"] = self._daily_counts_from_log(day)
            state["starts"] = []
        state.setdefault("version", 1)
        state.setdefault("consecutive_503", 0)
        state.setdefault("breaker_open_until", 0.0)
        state.setdefault("breaker_last_pause_seconds", 0.0)
        state.setdefault("breaker_trips", 0)
        state.setdefault("daily_count", 0)
        if int(state.get("version", 1)) < 2 or not isinstance(
            state.get("daily_counts_by_model"), dict
        ):
            state["daily_counts_by_model"] = self._daily_counts_from_log(day)
            state["version"] = 2
        state["daily_counts_by_model"] = {
            str(model): int(value)
            for model, value in state["daily_counts_by_model"].items()
        }
        state["daily_count"] = sum(state["daily_counts_by_model"].values())
        state["consecutive_503"] = int(state["consecutive_503"])
        normalized_starts = []
        for entry in state.get("starts", []):
            try:
                at_wall = float(entry["at_wall"])
            except (KeyError, TypeError, ValueError):
                continue
            age = max(0.0, wall_now - at_wall)
            at_monotonic = mono_now - age
            if mono_now - at_monotonic <= self.config.window_seconds:
                normalized_starts.append(
                    {"at_wall": at_wall, "at_monotonic": at_monotonic}
                )
        state["starts"] = normalized_starts

    def _daily_counts_from_log(self, day: str) -> dict[str, int]:
        counts: dict[str, int] = {
            model: 0 for model in self.config.daily_caps_by_model
        }
        if self.call_log_path is None or not self.call_log_path.exists():
            return counts
        for line in self.call_log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            row_day = row.get("quota_date_pt") or row.get("date")
            if row_day != day or row.get("fresh") is not True:
                continue
            model = str(row.get("model") or self.config.default_model)
            if model in counts:
                counts[model] += 1
        return counts

    def quota_day(self, timestamp: float | None = None) -> str:
        when = self._time() if timestamp is None else timestamp
        tz = ZoneInfo(self.config.daily_reset_timezone)
        return datetime.fromtimestamp(when, tz).strftime("%Y-%m-%d")

    def _utc_iso(self, timestamp: float | None = None) -> str:
        when = self._time() if timestamp is None else timestamp
        return datetime.fromtimestamp(when, timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.%f+00:00"
        )
