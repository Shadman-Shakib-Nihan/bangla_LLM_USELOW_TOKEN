"""API clients with raw caching, retry handling, and quota guards."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

try:  # package import
    from .common import (
        OUT_ROOT,
        RAW_CACHE,
        CallFailure,
        CallResult,
        ConfigurationError,
        DailyQuotaExceeded,
        sanitize,
        sha256_text,
        utc_day,
        utc_now,
        write_json,
    )
except ImportError:  # direct script import
    from common import (
        OUT_ROOT,
        RAW_CACHE,
        CallFailure,
        CallResult,
        ConfigurationError,
        DailyQuotaExceeded,
        sanitize,
        sha256_text,
        utc_day,
        utc_now,
        write_json,
    )

from src.batch2_gemini import (
    GeminiAPIError,
    GeminiCallSpec,
    GeminiClient,
    compute_backoff,
    extract_text,
    parse_usage,
)
from src.batch2_text import BATCH2_SEED

DEFAULT_SEED = BATCH2_SEED
DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_VERIFICATION_PATH = OUT_ROOT / "groq_model_verification.json"

THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.IGNORECASE | re.DOTALL)
THINK_OPEN_RE = re.compile(r"<think\b[^>]*>", re.IGNORECASE)
THINK_CLOSE_RE = re.compile(r"</think\s*>", re.IGNORECASE)
HEX64_RE = re.compile(r"[0-9a-f]{64}")
_MISSING = object()


class RawCache:
    """Persist raw JSON payloads under ``results/mdpi_revision/raw_cache``."""

    def __init__(self, root: str | Path = RAW_CACHE) -> None:
        self.root = Path(root)

    @staticmethod
    def key_for(payload: Any) -> str:
        canonical = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return sha256_text(canonical)

    @staticmethod
    def _is_digest(value: Any) -> bool:
        return isinstance(value, str) and HEX64_RE.fullmatch(value) is not None

    def path_for(self, key: str) -> Path:
        if not self._is_digest(key):
            raise ValueError("raw cache key must be a 64-character SHA-256 hex digest")
        return self.root / f"{key}.json"

    def get(self, key_or_payload: Any) -> Any | None:
        key = key_or_payload if self._is_digest(key_or_payload) else self.key_for(key_or_payload)
        path = self.path_for(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, key_or_payload: Any, payload: Any = _MISSING) -> Path:
        if payload is _MISSING:
            value = key_or_payload
            key = self.key_for(key_or_payload)
        else:
            key = key_or_payload if self._is_digest(key_or_payload) else self.key_for(key_or_payload)
            value = payload
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)
        return path

    def has(self, key_or_payload: Any) -> bool:
        key = key_or_payload if self._is_digest(key_or_payload) else self.key_for(key_or_payload)
        return self.path_for(key).exists()


class _NoopCache:
    def get(self, cache_key: str) -> None:
        return None

    def put(self, spec: Any, result: Any) -> None:
        return None


class GeminiCaller:
    """Deterministic Gemini wrapper with raw cache, retries, and daily guard."""

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        daily_limit: int | None = 900,
        max_attempts: int = 4,
        timeout: int = 90,
        raw_cache: RawCache | None = None,
        seed: int = DEFAULT_SEED,
        thinking_budget: int | None = 0,
        sleep: Callable[[float], None] = time.sleep,
        day_fn: Callable[[], str] = utc_day,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        self.daily_limit = daily_limit
        self.max_attempts = int(max_attempts)
        self.seed = seed
        self.thinking_budget = thinking_budget
        self.raw_cache = raw_cache if raw_cache is not None else RawCache()
        self._sleep = sleep
        self._day_fn = day_fn
        self._client = GeminiClient(
            api_key=self.api_key, cache=_NoopCache(), timeout=timeout
        )
        self._lock = threading.Lock()
        self._day = self._day_fn()
        self._requests_today = 0

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    @property
    def requests_today(self) -> int:
        with self._lock:
            self._roll_day()
            return self._requests_today

    def _roll_day(self) -> None:
        today = self._day_fn()
        if today != self._day:
            self._day = today
            self._requests_today = 0

    def _reserve_request(self) -> None:
        if self.daily_limit is None:
            return
        with self._lock:
            self._roll_day()
            limit = int(self.daily_limit)
            if self._requests_today >= limit:
                raise DailyQuotaExceeded(
                    f"daily request guard reached ({limit} requests)"
                )
            self._requests_today += 1

    def _result_from_raw(self, raw: dict[str, Any], latency_ms: float) -> CallResult:
        text = extract_text(raw).strip()
        if not text:
            raise CallFailure(error="empty response", raw=raw, retryable=True)
        usage = parse_usage(raw)
        return CallResult(
            text=text,
            raw=raw,
            model=self.model,
            latency_ms=latency_ms,
            had_think_block=False,
            reasoning_tokens=usage.thinking_tokens,
        )

    def call(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        max_output_tokens: int = 512,
        response_schema: dict[str, Any] | None = None,
    ) -> CallResult:
        if not self.api_key:
            raise ConfigurationError("GEMINI_API_KEY is not set")

        spec = GeminiCallSpec(
            model=self.model,
            prompt=prompt,
            temperature=0.0,
            seed=self.seed,
            max_output_tokens=max_output_tokens,
            response_schema=response_schema,
            thinking_budget=self.thinking_budget,
            system_instruction=system_instruction,
        )
        cache_key = spec.cache_key()
        cached = self.raw_cache.get(cache_key)
        if cached is not None:
            return self._result_from_raw(cached, latency_ms=0.0)

        for attempt in range(1, self.max_attempts + 1):
            self._reserve_request()
            started = time.perf_counter()
            try:
                result = self._client.generate(spec, use_cache=False)
            except GeminiAPIError as exc:
                latency_ms = (time.perf_counter() - started) * 1000.0
                if exc.is_daily_quota_exhausted:
                    raise DailyQuotaExceeded(sanitize(str(exc))) from exc
                if (
                    exc.is_rate_limit or exc.is_transient
                ) and attempt < self.max_attempts:
                    delay = compute_backoff(attempt, exc.retry_after_seconds)
                    self._sleep(delay)
                    continue
                raise CallFailure(
                    error=sanitize(str(exc)),
                    raw={
                        "status": exc.status,
                        "body": sanitize(exc.body)[:2000],
                        "latency_ms": latency_ms,
                    },
                    retryable=exc.is_rate_limit or exc.is_transient,
                ) from exc
            except Exception as exc:
                latency_ms = (time.perf_counter() - started) * 1000.0
                lowered = str(exc).lower()
                retryable = (
                    isinstance(exc, (TimeoutError, ConnectionError))
                    or "timed out" in lowered
                    or "timeout" in lowered
                )
                if retryable and attempt < self.max_attempts:
                    self._sleep(compute_backoff(attempt))
                    continue
                raise CallFailure(
                    error=sanitize(str(exc)),
                    raw={"latency_ms": latency_ms, "error_type": type(exc).__name__},
                    retryable=retryable,
                ) from exc

            latency_ms = (time.perf_counter() - started) * 1000.0
            text = (result.text or "").strip()
            if not text:
                raise CallFailure(
                    error="empty response", raw=result.raw, retryable=True
                )
            self.raw_cache.put(cache_key, result.raw)
            return CallResult(
                text=text,
                raw=result.raw,
                model=result.model or self.model,
                latency_ms=latency_ms,
                had_think_block=False,
                reasoning_tokens=result.usage.thinking_tokens,
            )

        raise CallFailure(error="gemini call failed", retryable=True)


class _SlidingWindowLimiter:
    """Sliding-window token limiter for TPM and TPD constraints."""

    def __init__(
        self,
        tpm_limit: int,
        tpd_limit: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if tpm_limit <= 0 or tpd_limit <= 0:
            raise ValueError("token limits must be positive")
        self.tpm_limit = int(tpm_limit)
        self.tpd_limit = int(tpd_limit)
        self._clock = clock
        self._sleep = sleep
        self._minute: deque[tuple[float, int]] = deque()
        self._day: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        while self._minute and now - self._minute[0][0] >= 60.0:
            self._minute.popleft()
        while self._day and now - self._day[0][0] >= 86400.0:
            self._day.popleft()

    @staticmethod
    def _total(window: deque[tuple[float, int]]) -> int:
        return sum(tokens for _, tokens in window)

    @staticmethod
    def _wait_for(
        window: deque[tuple[float, int]],
        excess: int,
        window_seconds: float,
        now: float,
    ) -> float:
        cumulative = 0
        for started_at, tokens in window:
            cumulative += tokens
            if cumulative >= excess:
                return max(0.0, started_at + window_seconds - now)
        return 0.0

    def consume(self, tokens: int) -> None:
        tokens = int(tokens)
        if tokens <= 0:
            return
        if tokens > self.tpm_limit or tokens > self.tpd_limit:
            raise ValueError(
                f"request needs {tokens} tokens; tpm={self.tpm_limit}, "
                f"tpd={self.tpd_limit}"
            )
        with self._lock:
            while True:
                now = self._clock()
                self._prune(now)
                minute_total = self._total(self._minute)
                day_total = self._total(self._day)
                if day_total + tokens > self.tpd_limit:
                    raise DailyQuotaExceeded(
                        "groq TPD exhausted: "
                        f"used={day_total} request={tokens} limit={self.tpd_limit}"
                    )
                waits: list[float] = []
                if minute_total + tokens > self.tpm_limit:
                    waits.append(
                        self._wait_for(
                            self._minute,
                            minute_total + tokens - self.tpm_limit,
                            60.0,
                            now,
                        )
                    )
                if not waits:
                    self._minute.append((now, tokens))
                    self._day.append((now, tokens))
                    return
                self._sleep(max(0.01, max(waits)))

    def used_last_minute(self) -> int:
        with self._lock:
            now = self._clock()
            self._prune(now)
            return self._total(self._minute)

    def used_today(self) -> int:
        with self._lock:
            now = self._clock()
            self._prune(now)
            return self._total(self._day)


class _RequestRateLimiter:
    """Sliding-window request limiter for an RPM constraint."""

    def __init__(
        self,
        rpm_limit: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if rpm_limit <= 0:
            raise ValueError("rpm limit must be positive")
        self.rpm_limit = int(rpm_limit)
        self._clock = clock
        self._sleep = sleep
        self._requests: deque[float] = deque()
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        while self._requests and now - self._requests[0] >= 60.0:
            self._requests.popleft()

    def wait(self) -> None:
        with self._lock:
            while True:
                now = self._clock()
                self._prune(now)
                if len(self._requests) < self.rpm_limit:
                    self._requests.append(now)
                    return
                delay = max(0.01, self._requests[0] + 60.0 - now)
                self._sleep(delay)


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    try:
        return dict(value)
    except Exception:
        return {"repr": repr(value)}


def _message_content(raw: dict[str, Any]) -> str:
    choices = raw.get("choices") or []
    if not choices:
        return ""
    message = (choices[0] or {}).get("message") or {}
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("text"):
                parts.append(str(part["text"]))
        return "".join(parts)
    return str(content)


def strip_think_blocks(text: str) -> tuple[str, bool]:
    if not text:
        return "", False
    had_think_block = THINK_OPEN_RE.search(text) is not None
    cleaned = THINK_BLOCK_RE.sub("", text)
    dangling = THINK_OPEN_RE.search(cleaned)
    if dangling is not None:
        cleaned = cleaned[: dangling.start()]
    cleaned = THINK_CLOSE_RE.sub("", cleaned)
    return cleaned.strip(), had_think_block


def _extract_reasoning_tokens(usage: Any) -> int | None:
    usage_dict = _as_dict(usage)
    if not usage_dict:
        return None
    candidates = (
        usage_dict.get("reasoning_tokens"),
        _as_dict(usage_dict.get("completion_tokens_details")).get("reasoning_tokens"),
        _as_dict(usage_dict.get("output_tokens_details")).get("reasoning_tokens"),
    )
    for value in candidates:
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _groq_text(raw: dict[str, Any]) -> tuple[str, bool, int | None]:
    text, had_think_block = strip_think_blocks(_message_content(raw))
    return text, had_think_block, _extract_reasoning_tokens(raw.get("usage"))


def _is_retryable_error(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "status", None)
    if status in {429, 500, 502, 503, 504}:
        return True
    lowered = str(exc).lower()
    return any(
        marker in lowered
        for marker in (
            "rate limit",
            "timeout",
            "timed out",
            "overloaded",
            "temporarily unavailable",
        )
    )


def _is_daily_quota_error(exc: BaseException) -> bool:
    lowered = str(exc).lower()
    return any(
        marker in lowered
        for marker in (
            "tokens per day",
            "per day (tpd",
            "tpd limit",
            "requests per day",
            "per day (rpd",
            "rpd limit",
            "daily limit",
            "daily quota",
        )
    )


def _retry_after_seconds(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    value = headers.get("retry-after") if hasattr(headers, "get") else None
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None


_TOKEN_ENCODER: Any = None


def _count_tokens(text: str) -> int:
    global _TOKEN_ENCODER
    if not text:
        return 0
    if _TOKEN_ENCODER is None:
        try:
            import tiktoken

            _TOKEN_ENCODER = tiktoken.get_encoding("o200k_base")
        except Exception:
            _TOKEN_ENCODER = False
    if _TOKEN_ENCODER is False:
        return max(1, len(text) // 4)
    return len(_TOKEN_ENCODER.encode(text))


def _estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 2
    for message in messages:
        total += 4
        total += _count_tokens(str(message.get("content") or ""))
    return total


class GroqCaller:
    """Groq chat caller using the OpenAI-compatible endpoint."""

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        tpm_limit: int = 6500,
        tpd_limit: int = 185000,
        rpm_limit: int | None = None,
        max_attempts: int = 4,
        timeout: float = 90.0,
        raw_cache: RawCache | None = None,
        seed: int = DEFAULT_SEED,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model = model or os.environ.get("GROQ_MODEL") or "qwen/qwen3.8-27b"
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        self.base_url = (
            base_url
            or os.environ.get("GROQ_BASE_URL")
            or DEFAULT_GROQ_BASE_URL
        )
        if not self.api_key:
            raise ConfigurationError("GROQ_API_KEY is not set")
        self.seed = seed
        self.max_attempts = max(1, int(max_attempts))
        self.raw_cache = raw_cache if raw_cache is not None else RawCache()
        self._limiter = _SlidingWindowLimiter(
            tpm_limit, tpd_limit, clock=clock, sleep=sleep
        )
        self._rpm = (
            _RequestRateLimiter(rpm_limit, clock=clock, sleep=sleep)
            if rpm_limit is not None
            else None
        )
        self._sleep = sleep
        self._client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            max_retries=0,
            timeout=timeout,
        )

    def verify_model(self) -> dict[str, Any]:
        active_ids = self._list_model_ids()
        payload = {
            "verified_at_utc": utc_now(),
            "configured_model": self.model,
            "model_available": bool(self.model and self.model in active_ids),
            "active_model_ids": active_ids,
        }
        write_json(GROQ_VERIFICATION_PATH, payload)
        if not self.model:
            raise ConfigurationError("GROQ_MODEL is not set")
        if self.model not in active_ids:
            raise ConfigurationError(
                f"GROQ_MODEL={self.model!r} is not active; "
                f"active models: {', '.join(active_ids) or '<none>'}"
            )
        return payload

    def _list_model_ids(self) -> list[str]:
        listing = self._client.models.list()
        rows = getattr(listing, "data", listing)
        active: set[str] = set()
        for row in rows:
            model_id = getattr(row, "id", None)
            if model_id is None and isinstance(row, dict):
                model_id = row.get("id")
            if model_id:
                active.add(str(model_id))
        return sorted(active)

    def _result_from_raw(self, raw: dict[str, Any], latency_ms: float) -> CallResult:
        text, had_think_block, reasoning_tokens = _groq_text(raw)
        if not text:
            raise CallFailure(error="empty response", raw=raw, retryable=True)
        return CallResult(
            text=text,
            raw=raw,
            model=str(raw.get("model") or self.model),
            latency_ms=latency_ms,
            had_think_block=had_think_block,
            reasoning_tokens=reasoning_tokens,
        )

    def call(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 512,
        response_format: dict[str, Any] | None = None,
    ) -> CallResult:
        if not self.model:
            raise ConfigurationError("GROQ_MODEL is not set")
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "seed": self.seed,
            "max_tokens": max_tokens,
            "extra_body": {"reasoning_effort": "none"},
        }
        if response_format is not None:
            request["response_format"] = response_format
        cache_key = RawCache.key_for(request)
        cached = self.raw_cache.get(cache_key)
        if cached is not None:
            return self._result_from_raw(cached, latency_ms=0.0)

        estimated_tokens = _estimate_messages_tokens(messages) + max(
            0, int(max_tokens)
        )
        for attempt in range(1, self.max_attempts + 1):
            self._limiter.consume(estimated_tokens)
            if self._rpm is not None:
                self._rpm.wait()
            started = time.perf_counter()
            try:
                response = self._client.chat.completions.create(**request)
            except Exception as exc:
                latency_ms = (time.perf_counter() - started) * 1000.0
                if _is_daily_quota_error(exc):
                    raise DailyQuotaExceeded(sanitize(str(exc))) from exc
                retryable = _is_retryable_error(exc)
                if retryable and attempt < self.max_attempts:
                    delay = compute_backoff(
                        attempt, _retry_after_seconds(exc)
                    )
                    self._sleep(delay)
                    continue
                raise CallFailure(
                    error=sanitize(str(exc)),
                    raw={
                        "error_type": type(exc).__name__,
                        "latency_ms": latency_ms,
                    },
                    retryable=retryable,
                ) from exc

            latency_ms = (time.perf_counter() - started) * 1000.0
            raw = _as_dict(response)
            text, had_think_block, reasoning_tokens = _groq_text(raw)
            if not text:
                if attempt < self.max_attempts:
                    self._sleep(compute_backoff(attempt))
                    continue
                raise CallFailure(
                    error="empty response", raw=raw, retryable=True
                )
            self.raw_cache.put(cache_key, raw)
            return CallResult(
                text=text,
                raw=raw,
                model=str(raw.get("model") or self.model),
                latency_ms=latency_ms,
                had_think_block=had_think_block,
                reasoning_tokens=reasoning_tokens,
            )

        raise CallFailure(error="groq call failed", retryable=True)
