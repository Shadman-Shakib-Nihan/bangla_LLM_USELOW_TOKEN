from __future__ import annotations

import copy
import json
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
FINAL_RUN = ROOT / "results" / "final_run"
BANGLA_ROOT = ROOT / "bangla-rag"
sys.path.insert(0, str(FINAL_RUN))
sys.path.insert(0, str(BANGLA_ROOT))

import run_final  # noqa: E402
import run_stage1  # noqa: E402
from api_scheduler import GeminiScheduler, SchedulerConfig, SchedulerLimitError  # noqa: E402
from src.batch2_gemini import GeminiAPIError  # noqa: E402


class FakeClock:
    def __init__(self) -> None:
        self.wall = datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc).timestamp()
        self.mono = 0.0

    def time(self) -> float:
        return self.wall

    def monotonic(self) -> float:
        return self.mono

    def sleep(self, seconds: float) -> None:
        self.wall += seconds
        self.mono += seconds


class FakeLedger:
    def __init__(self) -> None:
        self.fresh = 0
        self.cached = 0
        self.cost = 0.0
        self.events: list[dict[str, Any]] = []

    def check(self, cap: float) -> None:
        if self.cost + cap > 2.0:
            raise AssertionError("fake ledger cap exceeded")

    def note(self, event: dict[str, Any]) -> None:
        self.events.append(event)
        self.cost += float(event.get("cost_usd", 0.0))
        if event.get("cached"):
            self.cached += 1
        else:
            self.fresh += 1


class FakeResult:
    cached = False

    def __init__(self) -> None:
        self.usage = type("Usage", (), {"input_tokens": 10, "output_tokens": 20, "thinking_tokens": 0})()


def make_scheduler(
    tmp_path: Path,
    clock: FakeClock,
    *,
    max_requests_per_window: int = 10,
    window_seconds: float = 60.0,
    min_spacing_seconds: float = 0.0,
    daily_cap: int = 450,
    daily_caps_by_model: dict[str, int] | None = None,
    breaker_threshold: int = 8,
    breaker_pause_seconds: float = 600.0,
) -> GeminiScheduler:
    caps = dict(daily_caps_by_model or {"test-model": daily_cap})
    config = SchedulerConfig(
        max_requests_per_window=max_requests_per_window,
        window_seconds=window_seconds,
        min_spacing_seconds=min_spacing_seconds,
        daily_caps_by_model=caps,
        default_model=next(iter(caps)),
        breaker_threshold=breaker_threshold,
        breaker_pause_seconds=breaker_pause_seconds,
        daily_reset_timezone="UTC",
    )
    return GeminiScheduler(
        config,
        tmp_path / "api_scheduler_state.json",
        tmp_path / "call_log.jsonl",
        clock.time,
        clock.monotonic,
        clock.sleep,
        lambda: 0.5,
    )


def test_rolling_window_and_spacing_are_enforced(tmp_path: Path) -> None:
    clock = FakeClock()
    scheduler = make_scheduler(
        tmp_path, clock, max_requests_per_window=2, window_seconds=10.0, min_spacing_seconds=3.0
    )
    for _ in range(3):
        with scheduler.slot():
            pass
    assert clock.mono >= 10.0


def test_daily_cap_blocks_further_outbound_attempts(tmp_path: Path) -> None:
    clock = FakeClock()
    call_log = tmp_path / "call_log.jsonl"
    day = "2026-11-25"
    for _ in range(4):
        call_log.write_text(
            call_log.read_text(encoding="utf-8") if call_log.exists() else ""
        )
        with call_log.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "quota_date_pt": day,
                        "date": day,
                        "fresh": True,
                        "model": "test-model",
                    }
                )
                + "\n"
            )
    scheduler = make_scheduler(tmp_path, clock, daily_cap=5)
    with scheduler.slot():
        pass
    with pytest.raises(SchedulerLimitError) as caught:
        with scheduler.slot():
            pass
    assert caught.value.kind == "daily_cap"
    assert caught.value.details["daily_usage"] == 5
    assert caught.value.details["model"] == "test-model"


def test_daily_caps_are_tracked_per_model(tmp_path: Path) -> None:
    clock = FakeClock()
    call_log = tmp_path / "call_log.jsonl"
    day = "2026-11-25"
    generation_model = "gemini-3.1-flash-lite"
    judge_model = "gemini-3.5-flash-lite"
    rows = [
        {"quota_date_pt": day, "date": day, "fresh": True, "model": model}
        for model, count in ((generation_model, 5), (judge_model, 1))
        for _ in range(count)
    ]
    call_log.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    scheduler = make_scheduler(
        tmp_path,
        clock,
        daily_caps_by_model={generation_model: 5, judge_model: 5},
    )
    with pytest.raises(SchedulerLimitError) as caught:
        with scheduler.slot(generation_model):
            pass
    assert caught.value.kind == "daily_cap"
    assert caught.value.details["model"] == generation_model
    assert caught.value.details["daily_usage"] == 5
    with scheduler.slot(judge_model):
        pass
    snapshot = scheduler.snapshot()
    assert snapshot["daily_usage_by_model"] == {generation_model: 5, judge_model: 2}
    assert snapshot["daily_caps_by_model"] == {generation_model: 5, judge_model: 5}


def test_normal_daily_cap_does_not_downshift_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    config = run_final.load_config()
    before = copy.deepcopy(config)
    monkeypatch.setattr(
        run_stage1, "successful_requests_today", lambda day, model=None: 300
    )
    normal_stop = {"kind": "daily_cap", "daily_usage": 480, "daily_cap": 480}
    assert run_stage1.should_downshift_cap(normal_stop) is False
    assert (
        run_stage1.downshift_config_for_http_429(config, "2026-11-26", normal_stop)
        is None
    )
    assert config == before
    http_429 = {
        "kind": "daily_quota_exhausted",
        "http_status": 429,
        "model": config["generation"]["model"],
    }
    assert run_stage1.should_downshift_cap(http_429) is True
    changed = run_stage1.downshift_config_for_http_429(
        config, "2026-11-26", http_429
    )
    assert changed == (config["generation"]["model"], 480, 270)
    assert config["network_policy"]["per_model_daily_caps_pt"][
        config["generation"]["model"]
    ] == 270


def test_503_breaker_opens_and_rearms_only_after_pause(tmp_path: Path) -> None:
    clock = FakeClock()
    scheduler = make_scheduler(tmp_path, clock, breaker_threshold=2, breaker_pause_seconds=60.0)
    for _ in range(2):
        with scheduler.slot() as slot:
            slot.record(503)
    assert scheduler.snapshot()["breaker_open"] is True
    before = clock.mono
    with scheduler.slot():
        pass
    assert clock.mono - before >= 60.0
    with scheduler.slot() as slot:
        slot.record(200)
    snapshot = scheduler.snapshot()
    assert snapshot["breaker_open"] is False
    assert snapshot["consecutive_503_count"] == 0


def test_503_breaker_state_survives_process_restart(tmp_path: Path) -> None:
    first_clock = FakeClock()
    first = make_scheduler(tmp_path, first_clock, breaker_threshold=1, breaker_pause_seconds=60.0)
    with first.slot() as slot:
        slot.record(503)
    state_path = tmp_path / "api_scheduler_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["consecutive_503"] == 1
    assert state["breaker_open_until"] > first_clock.wall

    second_clock = FakeClock()
    second_clock.wall = state["breaker_open_until"] - 10.0
    second_clock.mono = 123.0
    restarted = make_scheduler(tmp_path, second_clock, breaker_threshold=1, breaker_pause_seconds=60.0)
    snapshot = restarted.snapshot()
    assert snapshot["consecutive_503_count"] == 1
    assert snapshot["breaker_open"] is True
    before = second_clock.wall
    with restarted.slot():
        pass
    assert second_clock.wall - before >= 10.0


def test_concurrent_calls_are_serialized(tmp_path: Path) -> None:
    clock = FakeClock()
    scheduler = make_scheduler(tmp_path, clock)
    started = threading.Event()
    release = threading.Event()
    entered = threading.Event()

    def first() -> None:
        with scheduler.slot():
            started.set()
            release.wait(2)

    def second() -> None:
        with scheduler.slot():
            entered.set()

    first_thread = threading.Thread(target=first)
    second_thread = threading.Thread(target=second)
    first_thread.start()
    assert started.wait(2)
    second_thread.start()
    time.sleep(0.1)
    assert entered.is_set() is False
    release.set()
    first_thread.join(2)
    second_thread.join(2)
    assert entered.is_set() is True


def test_retry_after_header_and_retry_info_are_parsed() -> None:
    body = json.dumps(
        {
            "error": {
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "12s",
                    }
                ]
            }
        }
    )
    error = GeminiAPIError(429, body, {"Retry-After": "20"})
    assert error.retry_after_seconds == 20.0
    assert error.is_rate_limit is True
    daily = GeminiAPIError(429, "RESOURCE_EXHAUSTED: quota exceeded for the day")
    assert daily.is_daily_quota_exhausted is True
    per_minute = GeminiAPIError(429, "RESOURCE_EXHAUSTED: per minute quota")
    assert per_minute.is_rate_limit is True
    assert per_minute.is_daily_quota_exhausted is False


def test_active_context_selection_preserves_only_approved_arms() -> None:
    config = run_final.load_config()
    expected = run_final.arm_ids(config)
    all_arms = (
        "C0",
        "dense_top5_C1",
        "M1_B256",
        "M1_B512",
        "M1_B1024",
        "M2_B256",
        "M2_B512",
        "hybrid_M2_B1024",
    )
    contexts = [
        {"item_id": f"item-{index}", "arm_id": arm}
        for index in range(3)
        for arm in all_arms
    ]
    active = run_final.select_active_contexts(contexts, config)
    assert [row["arm_id"] for row in active] == expected * 3
    assert len(contexts) == 24


def test_call_once_retries_429_with_parsed_delay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FakeClock()
    scheduler = make_scheduler(tmp_path, clock)
    monkeypatch.setattr(run_final, "CALL_LOG", tmp_path / "call_log.jsonl")
    monkeypatch.setattr(run_final.time, "sleep", clock.sleep)
    monkeypatch.setattr(run_final.random, "uniform", lambda low, high: 0.1)
    calls: list[int] = []

    def generate() -> Any:
        calls.append(len(calls) + 1)
        if len(calls) == 1:
            raise GeminiAPIError(
                429,
                json.dumps({"error": {"details": [{"retryDelay": "5s"}]}}),
                {"Retry-After": "7"},
            )
        return FakeResult()

    result = run_final.call_once(
        generate,
        {
            "stage": "stage0",
            "kind": "generation",
            "arm_id": "C0",
            "item_id": "item-1",
            "qualified_row_id": "C0:item-1",
            "model": "test-model",
            "cached_probe": False,
        },
        1.0,
        FakeLedger(),
        {"input_per_m_usd": 0.25, "output_per_m_usd": 1.5},
        scheduler,
    )
    assert isinstance(result, FakeResult)
    assert calls == [1, 2]
    assert clock.mono >= 7.0
    logs = [json.loads(line) for line in (tmp_path / "call_log.jsonl").read_text().splitlines()]
    assert logs[0]["final_status"] == "retry_scheduled"
    assert logs[0]["http_status"] == 429
    assert logs[0]["retry_delay_s"] >= 7.0
    assert logs[1]["final_status"] == "success"
    assert logs[1]["daily_usage"] == 2


def test_daily_quota_429_stops_immediately_and_saves_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FakeClock()
    scheduler = make_scheduler(tmp_path, clock)
    monkeypatch.setattr(run_final, "CALL_LOG", tmp_path / "call_log.jsonl")
    monkeypatch.setattr(run_final.time, "sleep", clock.sleep)
    monkeypatch.setattr(run_final.random, "uniform", lambda low, high: 0.1)
    saved: list[dict[str, Any]] = []
    monkeypatch.setattr(run_final, "write_state", lambda status, **extra: saved.append({"status": status, **extra}))

    def generate() -> Any:
        raise GeminiAPIError(429, "RESOURCE_EXHAUSTED: quota exceeded for the day")

    with pytest.raises(run_final.StopRun) as caught:
        run_final.call_once(
            generate,
            {
                "stage": "stage0",
                "kind": "generation",
                "arm_id": "C0",
                "item_id": "item-quota",
                "qualified_row_id": "C0:item-quota",
                "model": "test-model",
                "cached_probe": False,
            },
            1.0,
            FakeLedger(),
            {"input_per_m_usd": 0.25, "output_per_m_usd": 1.5},
            scheduler,
        )
    assert caught.value.info["kind"] == "daily_quota_exhausted"
    assert clock.mono == 0.0
    assert len(saved) == 1
    assert saved[0]["status"] == "stopped_before_judge"
    assert saved[0]["stop_reason"] == "daily_quota_429"


def test_per_minute_429_waits_for_parsed_delay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FakeClock()
    scheduler = make_scheduler(tmp_path, clock)
    monkeypatch.setattr(run_final, "CALL_LOG", tmp_path / "call_log.jsonl")
    monkeypatch.setattr(run_final.time, "sleep", clock.sleep)
    monkeypatch.setattr(run_final.random, "uniform", lambda low, high: 0.0)
    calls: list[int] = []

    def generate() -> Any:
        calls.append(len(calls) + 1)
        if len(calls) == 1:
            raise GeminiAPIError(
                429,
                json.dumps({"error": {"details": [{"retryDelay": "4s"}]}}),
                {"Retry-After": "6"},
            )
        return FakeResult()

    run_final.call_once(
        generate,
        {
            "stage": "stage0",
            "kind": "generation",
            "arm_id": "C0",
            "item_id": "item-rpm",
            "qualified_row_id": "C0:item-rpm",
            "model": "test-model",
            "cached_probe": False,
        },
        1.0,
        FakeLedger(),
        {"input_per_m_usd": 0.25, "output_per_m_usd": 1.5},
        scheduler,
    )
    assert calls == [1, 2]
    assert clock.mono >= 6.0


def test_call_once_defers_after_503_retry_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FakeClock()
    scheduler = make_scheduler(tmp_path, clock)
    monkeypatch.setattr(run_final, "CALL_LOG", tmp_path / "call_log.jsonl")
    monkeypatch.setattr(run_final.time, "sleep", clock.sleep)
    monkeypatch.setattr(run_final.random, "uniform", lambda low, high: 0.1)
    calls: list[int] = []

    def generate() -> Any:
        calls.append(len(calls) + 1)
        raise GeminiAPIError(503, '{"error":{"message":"UNAVAILABLE"}}')

    with pytest.raises(run_final.DeferRow):
        run_final.call_once(
            generate,
            {
                "stage": "stage0",
                "kind": "generation",
                "arm_id": "C0",
                "item_id": "item-2",
                "qualified_row_id": "C0:item-2",
                "model": "test-model",
                "cached_probe": False,
            },
            1.0,
            FakeLedger(),
            {"input_per_m_usd": 0.25, "output_per_m_usd": 1.5},
            scheduler,
        )
    assert calls == [1, 2]
    logs = [json.loads(line) for line in (tmp_path / "call_log.jsonl").read_text().splitlines()]
    assert logs[0]["final_status"] == "retry_scheduled"
    assert logs[1]["final_status"] == "deferred"


def test_call_once_stops_immediately_on_400(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FakeClock()
    scheduler = make_scheduler(tmp_path, clock)
    monkeypatch.setattr(run_final, "CALL_LOG", tmp_path / "call_log.jsonl")
    monkeypatch.setattr(run_final.time, "sleep", clock.sleep)
    calls: list[int] = []

    def generate() -> Any:
        calls.append(len(calls) + 1)
        raise GeminiAPIError(400, "bad request")

    with pytest.raises(run_final.StopRun):
        run_final.call_once(
            generate,
            {
                "stage": "stage0",
                "kind": "judge",
                "arm_id": "C0",
                "item_id": "item-3",
                "qualified_row_id": "C0:item-3",
                "model": "test-model",
                "cached_probe": False,
            },
            1.0,
            FakeLedger(),
            {"input_per_m_usd": 0.25, "output_per_m_usd": 1.5},
            scheduler,
        )
    assert calls == [1]
