from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from openai import OpenAI

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
load_dotenv(REPO_ROOT / "bangla-rag" / ".env")

from common import (  # noqa: E402
    OUT_ROOT,
    ROOT,
    CallFailure,
    ConfigurationError,
    DailyQuotaExceeded,
    append_jsonl,
    assert_no_secrets_in_outputs,
    item_rows,
    read_json,
    read_jsonl,
    sanitize,
    sha256_text,
    utc_day,
    utc_now,
    write_json,
)
from clients import RawCache  # noqa: E402
from src.batch2_gemini import parse_json_text  # noqa: E402
from src.phase5_eval import normalize_answer  # noqa: E402

SEED = 20261110
DEFAULT_ARMS = ("C0", "dense_top5_C1", "M1_B512", "M2_B512")
SAMPLE_PER_ARM_DEFAULT = 25
SAMPLE_MANIFEST_PATH = OUT_ROOT / "second_judge_sample_200.json"
HUMAN_TIEBREAK_CSV = OUT_ROOT / "human_tiebreak_40.csv"
HUMAN_TIEBREAK_KEY = OUT_ROOT / "human_tiebreak_40_key.json"
GEN_GEMINI = "gemini-3.1-flash-lite"
GEN_QWEN = "qwen/qwen3.8-27b"
ORIGINAL_JUDGE = "gemini-3.5-flash-lite"
PRIMARY_MODEL = "openai/gpt-oss-120b"
FALLBACK_MODEL = "openai/gpt-oss-20b"
MAX_ROW_ATTEMPTS = 3
MAX_API_ATTEMPTS = 5
MAX_OUTPUT_TOKENS = 1024
RPM_LIMIT = 25
TPM_LIMIT = 6500
DEFAULT_DAY_LIMIT = 185000
BOOTSTRAP_RESAMPLES = 10000

CHECKPOINTS = OUT_ROOT / "checkpoints"
SECOND_JUDGE_PATH = CHECKPOINTS / "judges_second.jsonl"
SUMMARY_PATH = OUT_ROOT / "second_judge_summary.json"
MODEL_VERIFICATION_PATH = CHECKPOINTS / "second_judge_model_verification.json"
USAGE_PATH = CHECKPOINTS / "second_judge_usage.json"
TABLE_DIR = OUT_ROOT / "tables"
SUBSET_PATH = OUT_ROOT / "groq_subset_100_ids.json"
CONTEXTS_PATH = OUT_ROOT / "contexts.jsonl"
GENERATION_PATH = CHECKPOINTS / "generations.jsonl"
JUDGE_PATH = CHECKPOINTS / "judges.jsonl"
FROZEN_GEMINI_GENERATION_PATHS = (
    ROOT / "results" / "final_run" / "stage0_generations.jsonl",
    ROOT / "results" / "final_run" / "stage1_generations.jsonl",
)
FROZEN_GEMINI_JUDGMENT_PATHS = (
    ROOT / "results" / "final_run" / "stage0_judgments.jsonl",
    ROOT / "results" / "final_run" / "stage1_judgments.jsonl",
)
JUDGE_PROMPT_PATH = (
    ROOT / "results" / "judge_validation" / "model_judge_v1" / "judge_prompt_FROZEN.md"
)
JUDGE_CONFIG_PATH = (
    ROOT / "results" / "judge_validation" / "model_judge_v1" / "judge_config.json"
)
EXPECTED_LABELS = {
    "correct": {"yes", "partly", "no", "abstained"},
    "supported": {"yes", "partly", "no", "n/a"},
    "abstain_appropriate": {"yes", "no", "n/a"},
}
TABLE_PATHS = {
    "json": TABLE_DIR / "table_d_second_judge.json",
    "md": TABLE_DIR / "table_d_second_judge.md",
    "tex": TABLE_DIR / "table_d_second_judge.tex",
}


def as_dict(value: Any) -> Any:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, (list, tuple)):
        return [as_dict(item) for item in value]
    return value


def estimate_tokens(text: str) -> int:
    try:
        import tiktoken

        encoder = tiktoken.get_encoding("o200k_base")
        return len(encoder.encode(text))
    except Exception:
        return max(1, math.ceil(len(text) / 4))


def parse_labels(text: str) -> tuple[dict[str, str], str]:
    empty = {"correct": "", "supported": "", "abstain_appropriate": "", "reason": ""}
    try:
        parsed = parse_json_text(text)
        if not isinstance(parsed, dict):
            raise ValueError("judge output is not a JSON object")
        labels: dict[str, str] = {}
        for key, allowed in EXPECTED_LABELS.items():
            value = parsed.get(key)
            if value not in allowed:
                raise ValueError(f"invalid {key}: {value!r}")
            labels[key] = str(value)
        reason = parsed.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("invalid reason")
        labels["reason"] = " ".join(reason.split())[:500]
        return labels, ""
    except Exception as exc:
        return empty, sanitize(str(exc))[:500]


def cohen_kappa(a: list[str], b: list[str]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    labels = sorted(set(a) | set(b))
    po = sum(1 for x, y in zip(a, b) if x == y) / len(a)
    pa = Counter(a)
    pb = Counter(b)
    pe = sum((pa[label] / len(a)) * (pb[label] / len(b)) for label in labels)
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def raw_agreement(a: list[str], b: list[str]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    index = max(0, min(len(sorted_values) - 1, int(round(fraction * (len(sorted_values) - 1)))))
    return sorted_values[index]


def wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> dict[str, float]:
    if n <= 0:
        return {"low": 0.0, "high": 0.0}
    phat = successes / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    margin = (z / denom) * math.sqrt((phat * (1.0 - phat) / n) + (z * z) / (4.0 * n * n))
    return {"low": round(max(0.0, center - margin), 6), "high": round(min(1.0, center + margin), 6)}


def bootstrap_pair_ci(first: list[str], second: list[str]) -> dict[str, float]:
    if not first:
        return {
            "observed_agreement": 0.0,
            "agreement_wilson_ci_low": 0.0,
            "agreement_wilson_ci_high": 0.0,
            "observed_kappa": 0.0,
            "kappa_bootstrap_ci_low": 0.0,
            "kappa_bootstrap_ci_high": 0.0,
        }
    rng = random.Random(SEED)
    kappas: list[float] = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        indexes = [rng.randrange(len(first)) for _ in range(len(first))]
        sampled_first = [first[index] for index in indexes]
        sampled_second = [second[index] for index in indexes]
        kappas.append(cohen_kappa(sampled_first, sampled_second))
    kappas.sort()
    agree_count = sum(1 for x, y in zip(first, second) if x == y)
    agree_wilson = wilson_ci(agree_count, len(first))
    return {
        "observed_agreement": round(raw_agreement(first, second), 6),
        "agreement_wilson_ci_low": agree_wilson["low"],
        "agreement_wilson_ci_high": agree_wilson["high"],
        "observed_kappa": round(cohen_kappa(first, second), 6),
        "kappa_bootstrap_ci_low": round(percentile(kappas, 0.025), 6),
        "kappa_bootstrap_ci_high": round(percentile(kappas, 0.975), 6),
    }


class GroqRateLimiter:
    def __init__(self, *, day_limit: int, sleep: Callable[[float], None] = time.sleep) -> None:
        self.day_limit = int(day_limit)
        self.sleep = sleep
        self.requests: deque[float] = deque()
        self.tokens: deque[tuple[float, int]] = deque()
        self.day = utc_day()
        self.day_tokens = 0
        self.lock_errors: list[str] = []
        usage = read_json(USAGE_PATH) if USAGE_PATH.exists() else {}
        if usage.get("day") == self.day:
            self.day_tokens = int(usage.get("tokens") or 0)

    def _roll_day(self) -> None:
        today = utc_day()
        if today != self.day:
            self.day = today
            self.day_tokens = 0
            self.save()

    def save(self) -> None:
        write_json(
            USAGE_PATH,
            {
                "day": self.day,
                "tokens": self.day_tokens,
                "limit": self.day_limit,
                "updated_at_utc": utc_now(),
            },
        )

    def acquire(self, tokens: int) -> int:
        tokens = int(tokens)
        while True:
            self._roll_day()
            now = time.monotonic()
            while self.requests and now - self.requests[0] >= 60.0:
                self.requests.popleft()
            while self.tokens and now - self.tokens[0][0] >= 60.0:
                self.tokens.popleft()
            if self.day_tokens + tokens > self.day_limit:
                raise DailyQuotaExceeded(
                    "groq daily token guard reached: "
                    f"used={self.day_tokens} request={tokens} limit={self.day_limit}"
                )
            minute_tokens = sum(value for _, value in self.tokens)
            waits: list[float] = []
            if len(self.requests) >= RPM_LIMIT:
                waits.append(60.0 - (now - self.requests[0]))
            if minute_tokens + tokens > TPM_LIMIT:
                for started_at, value in self.tokens:
                    minute_tokens -= value
                    if minute_tokens + tokens <= TPM_LIMIT:
                        waits.append(60.0 - (now - started_at))
                        break
            if not waits:
                self.requests.append(now)
                self.tokens.append((now, tokens))
                self.day_tokens += tokens
                self.save()
                return tokens
            self.sleep(max(0.01, max(waits)))

    def record_actual(self, tokens: int) -> None:
        self._roll_day()
        self.day_tokens += max(0, int(tokens or 0))
        self.save()


class SecondJudgeClient:
    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        raw_cache: RawCache,
        limiter: GroqRateLimiter,
        seed: int,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.raw_cache = raw_cache
        self.limiter = limiter
        self.seed = int(seed)
        self.sleep = sleep
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            max_retries=0,
            timeout=120.0,
        )

    def verify_model(self) -> dict[str, Any]:
        listing = self.client.models.list()
        data = as_dict(listing)
        rows = data.get("data", []) if isinstance(data, dict) else []
        active = sorted(
            str(row["id"])
            for row in rows
            if isinstance(row, dict) and row.get("id")
        )
        selected = self.model
        fallback_used = False
        if selected not in active:
            if selected == PRIMARY_MODEL and FALLBACK_MODEL in active:
                selected = FALLBACK_MODEL
                fallback_used = True
            else:
                raise ConfigurationError(
                    f"requested model {self.model!r} is not active; active={active}"
                )
        self.model = selected
        payload = {
            "verified_at_utc": utc_now(),
            "requested_model": self.model,
            "resolved_model": selected,
            "fallback_used": fallback_used,
            "active_models": active,
        }
        write_json(MODEL_VERIFICATION_PATH, payload)
        return payload

    @staticmethod
    def _text_from_raw(raw: dict[str, Any]) -> str:
        try:
            message = raw["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            return ""
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
                elif isinstance(item, dict) and item.get("text"):
                    parts.append(str(item.get("text")))
            return "".join(parts).strip()
        return ""

    @staticmethod
    def _usage(raw: dict[str, Any]) -> dict[str, int | None]:
        usage = raw.get("usage") if isinstance(raw, dict) else None
        if not isinstance(usage, dict):
            return {}
        details = usage.get("completion_tokens_details")
        reasoning = usage.get("reasoning_tokens")
        if reasoning is None and isinstance(details, dict):
            reasoning = details.get("reasoning_tokens")
        return {
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": reasoning,
            "total_tokens": usage.get("total_tokens"),
        }

    @staticmethod
    def _finish_reason(raw: dict[str, Any]) -> str:
        try:
            return str(raw["choices"][0].get("finish_reason") or "")
        except (KeyError, IndexError, TypeError):
            return ""

    @staticmethod
    def _daily_quota(message: str) -> bool:
        lowered = message.lower()
        return "quota" in lowered and (
            "day" in lowered or "daily" in lowered or "tpd" in lowered
        )

    def _retry_delay(self, exc: Exception, attempt: int) -> float:
        headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
        retry_after = headers.get("retry-after") if hasattr(headers, "get") else None
        try:
            retry_after_seconds = float(retry_after)
        except (TypeError, ValueError):
            retry_after_seconds = 0.0
        return max(retry_after_seconds, float(2 ** attempt))

    def call(self, prompt: str, response_format: dict[str, Any]) -> dict[str, Any]:
        request = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "seed": self.seed,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "extra_body": {"reasoning_effort": "low"},
            "response_format": response_format,
        }
        cache_key = self.raw_cache.key_for(request)
        cached = self.raw_cache.get(cache_key)
        if cached is not None:
            raw = cached
            cache_hit = True
            attempts = 0
        else:
            cache_hit = False
            reserved = self.limiter.acquire(estimate_tokens(prompt) + MAX_OUTPUT_TOKENS)
            attempts = 0
            raw = None
            for attempt in range(1, MAX_API_ATTEMPTS + 1):
                attempts = attempt
                started = time.perf_counter()
                if attempt > 1:
                    self.limiter.acquire(reserved)
                try:
                    response = self.client.chat.completions.create(**request)
                    raw = as_dict(response)
                    break
                except Exception as exc:
                    status = int(getattr(exc, "status_code", 0) or getattr(exc, "status", 0) or 0)
                    message = sanitize(str(exc))
                    if status == 429 and self._daily_quota(message):
                        raise DailyQuotaExceeded(message) from exc
                    retryable = status in {429, 503}
                    if retryable and attempt < MAX_API_ATTEMPTS:
                        delay = self._retry_delay(exc, attempt)
                        print(f"[retry] groq status={status} attempt={attempt} wait={delay:.1f}s")
                        self.sleep(delay)
                        continue
                    raise CallFailure(
                        error=message[:500],
                        raw={"status": status, "latency_ms": (time.perf_counter() - started) * 1000.0},
                        retryable=retryable,
                    ) from exc
            if raw is None:
                raise CallFailure(error="groq call failed", retryable=True)
            self.raw_cache.put(cache_key, raw)

        usage = self._usage(raw)
        text = self._text_from_raw(raw)
        if not text:
            raise CallFailure(error="empty judge response", raw=raw, retryable=True)
        if not cache_hit and usage.get("total_tokens"):
            self.limiter.record_actual(int(usage["total_tokens"]))
        return {
            "text": text,
            "raw": raw,
            "model": str(raw.get("model") or self.model),
            "usage": usage,
            "finish_reason": self._finish_reason(raw),
            "cache_key": cache_key,
            "cache_hit": cache_hit,
            "attempts": attempts,
        }


def row_key(item_id: str, arm: str, generator_model: str, judge_model: str) -> str:
    return f"{item_id}|{arm}|{generator_model}|{judge_model}"


def load_subset(arms: list[str]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    payload = read_json(SUBSET_PATH)
    items = {str(row["item_id"]): row for row in payload["items"]}
    subset_ids = [str(item_id) for item_id in payload["item_ids"]]
    for item_id in subset_ids:
        if item_id not in items:
            raise ConfigurationError(f"subset item missing from items: {item_id}")
    for arm in arms:
        if arm not in DEFAULT_ARMS:
            raise ConfigurationError(f"unsupported arm: {arm}")
    return items, subset_ids


def load_answers(
    *,
    arms: list[str],
    subset_ids: list[str],
) -> dict[tuple[str, str, str], dict[str, Any]]:
    subset = set(subset_ids)
    answers: dict[tuple[str, str, str], dict[str, Any]] = {}
    for path in FROZEN_GEMINI_GENERATION_PATHS:
        if not path.exists():
            continue
        for row in read_jsonl(path):
            arm = str(row.get("arm_id") or "")
            item_id = str(row.get("item_id") or "")
            if arm not in arms or item_id not in subset:
                continue
            if not row.get("parse_ok") or not str(row.get("text") or "").strip():
                continue
            answers[(item_id, arm, GEN_GEMINI)] = row
    for row in read_jsonl(GENERATION_PATH):
        arm = str(row.get("arm_id") or "")
        item_id = str(row.get("item_id") or "")
        model = str(row.get("model") or row.get("model_returned") or "")
        if arm not in arms or item_id not in subset:
            continue
        if model != GEN_QWEN or row.get("status") != "ok":
            continue
        if not str(row.get("text") or "").strip():
            continue
        answers[(item_id, arm, GEN_QWEN)] = row
    return answers


def build_queue(
    *,
    arms: list[str],
    subset_ids: list[str],
    answers: dict[tuple[str, str, str], dict[str, Any]],
    judge_model: str,
) -> list[dict[str, Any]]:
    queue: list[dict[str, Any]] = []
    for (item_id, arm, generator_model), answer_row in answers.items():
        queue.append(
            {
                "item_id": item_id,
                "arm": arm,
                "generator_model": generator_model,
                "judge_model": judge_model,
                "answer_row": answer_row,
                "key": row_key(item_id, arm, generator_model, judge_model),
            }
        )
    rng = random.Random(SEED)
    rng.shuffle(queue)
    return queue


def select_pilot(queue: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    half = n // 2
    gems = [row for row in queue if row["generator_model"] == GEN_GEMINI][:half]
    qwens = [row for row in queue if row["generator_model"] == GEN_QWEN][: n - half]
    selected = gems + qwens
    if len(selected) < n:
        raise ConfigurationError(
            f"pilot {n} unavailable: {len(gems)} Gemini answers, {len(qwens)} Qwen answers"
        )
    random.Random(SEED).shuffle(selected)
    return selected


def load_contexts() -> dict[tuple[str, str], dict[str, Any]]:
    rows = read_jsonl(CONTEXTS_PATH)
    return {(str(row.get("arm_id")), str(row.get("item_id"))): row for row in rows}


def render_prompt(
    *,
    template: str,
    item: dict[str, Any],
    context_row: dict[str, Any] | None,
    answer_row: dict[str, Any],
) -> str:
    if item["item_id"].startswith("A:"):
        context = str((context_row or {}).get("context_sent") or "")
    else:
        context = str((context_row or {}).get("context_sent") or "")
    return template.format(
        question=item["question"],
        gold_answer=item["gold_answer"],
        context=context or "NO CONTEXT",
        model_answer=str(answer_row.get("text") or ""),
    )


def frozen_schema(config: dict[str, Any]) -> dict[str, Any]:
    source = config["response_schema"]
    properties: dict[str, Any] = {}
    for key, value in source["properties"].items():
        prop = dict(value)
        prop["type"] = str(prop.get("type", "STRING")).lower()
        properties[key] = prop
    return {
        "type": "object",
        "properties": properties,
        "required": list(source["required"]),
        "additionalProperties": False,
    }


def response_format_for(schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "frozen_judge_schema",
            "strict": True,
            "schema": schema,
        },
    }


def failure_row(base: dict[str, Any], reason: str, exc: Exception, raw: Any = None) -> dict[str, Any]:
    return {
        **base,
        "text": "",
        "labels": {},
        "correct": "",
        "supported": "",
        "abstain_appropriate": "",
        "reason": "",
        "judge_parse_ok": False,
        "parse_error": sanitize(str(exc))[:500],
        "reasoning_tokens": None,
        "finish_reason": "",
        "usage": {},
        "latency_ms": None,
        "model_returned": None,
        "status": "failed",
        "failure_reason": reason,
        "raw": raw,
        "created_at_utc": utc_now(),
    }


def run_rows(
    *,
    selected: list[dict[str, Any]],
    client: SecondJudgeClient,
    items: dict[str, dict[str, Any]],
    contexts: dict[tuple[str, str], dict[str, Any]],
    template: str,
    template_hash: str,
    schema: dict[str, Any],
    existing: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    quota_stop = None
    metrics = {"processed": 0, "skipped": 0, "missing_answer": 0, "ok": 0, "failed": 0, "parse_ok": 0}
    response_format = response_format_for(schema)
    for selected_row in selected:
        key = str(selected_row["key"])
        existing_row = existing.get(key)
        if existing_row is not None and existing_row.get("status") == "ok":
            metrics["skipped"] += 1
            print(f"[skip] {key}")
            continue
        attempt = int((existing_row or {}).get("attempt") or 0) + 1
        if existing_row is not None and attempt > MAX_ROW_ATTEMPTS:
            metrics["skipped"] += 1
            print(f"[skip] {key}: failed attempt limit reached")
            continue
        answer_row = selected_row.get("answer_row")
        if answer_row is None:
            metrics["missing_answer"] += 1
            print(f"[blocked] {key}: answer not generated yet")
            continue

        item = items[str(selected_row["item_id"])]
        context_row = contexts.get((selected_row["arm"], selected_row["item_id"]))
        prompt = render_prompt(
            template=template,
            item=item,
            context_row=context_row,
            answer_row=answer_row,
        )
        base = {
            "second_judge_key": key,
            "key_item_id": selected_row["item_id"],
            "key_arm": selected_row["arm"],
            "key_generator_model": selected_row["generator_model"],
            "key_judge_model": selected_row["judge_model"],
            "item_id": item["item_id"],
            "arm": selected_row["arm"],
            "generator_model": selected_row["generator_model"],
            "judge_model": client.model,
            "category": item["category"],
            "gold_answer": item["gold_answer"],
            "question": item["question"],
            "model_answer": str(answer_row.get("text") or ""),
            "model_answer_sha256": sha256_text(str(answer_row.get("text") or "")),
            "source_generation_call_id": answer_row.get("call_id"),
            "source_stage": answer_row.get("stage"),
            "prompt": prompt,
            "prompt_sha256": sha256_text(prompt),
            "template_sha256": template_hash,
            "seed": SEED,
            "temperature": 0.0,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "reasoning_effort": "low",
            "attempt": attempt,
        }
        started = time.perf_counter()
        try:
            result = client.call(prompt, response_format)
            labels, parse_error = parse_labels(result["text"])
            status = "ok" if not parse_error else "failed"
            if result["finish_reason"] == "length" and not labels:
                status = "failed"
                parse_error = "finish_reason=length"
            row = {
                **base,
                "text": result["text"],
                "labels": labels,
                **labels,
                "judge_parse_ok": not bool(parse_error),
                "parse_error": parse_error,
                "reasoning_tokens": result["usage"].get("reasoning_tokens"),
                "finish_reason": result["finish_reason"],
                "usage": result["usage"],
                "latency_ms": (time.perf_counter() - started) * 1000.0,
                "model_returned": result["model"],
                "status": status,
                "failure_reason": parse_error,
                "raw": result["raw"],
                "cache_key": result["cache_key"],
                "cache_hit": result["cache_hit"],
                "api_attempts": result["attempts"],
                "created_at_utc": utc_now(),
            }
            if status == "ok":
                metrics["ok"] += 1
                metrics["parse_ok"] += 1
            else:
                metrics["failed"] += 1
        except DailyQuotaExceeded as exc:
            quota_stop = {
                "at_utc": utc_now(),
                "message": sanitize(str(exc)),
                "row_key": key,
            }
            break
        except ConfigurationError as exc:
            row = failure_row(base, "configuration_error", exc)
            metrics["failed"] += 1
        except CallFailure as exc:
            row = failure_row(base, "call_failure", exc, raw=exc.raw)
            metrics["failed"] += 1
        except Exception as exc:
            row = failure_row(base, "exception", exc)
            metrics["failed"] += 1
        metrics["processed"] += 1
        append_jsonl(SECOND_JUDGE_PATH, row)
        existing[key] = row
        print(
            f"[second_judge] {row['status']} {key} "
            f"reasoning_tokens={row['reasoning_tokens']} finish_reason={row['finish_reason']}"
        )
    return quota_stop, metrics


def load_original_judges(
    *, arms: list[str], subset_ids: list[str]
) -> dict[tuple[str, str, str], dict[str, Any]]:
    subset = set(subset_ids)
    original: dict[tuple[str, str, str], dict[str, Any]] = {}
    for path in FROZEN_GEMINI_JUDGMENT_PATHS:
        if not path.exists():
            continue
        for row in read_jsonl(path):
            arm = str(row.get("arm_id") or "")
            item_id = str(row.get("item_id") or "")
            if arm not in arms or item_id not in subset:
                continue
            if row.get("parse_ok") is not True or str(row.get("model_returned") or "") != ORIGINAL_JUDGE:
                continue
            original[(item_id, arm, GEN_GEMINI)] = row
    qwen_call_ids = {
        str(row.get("call_id") or "")
        for row in read_jsonl(GENERATION_PATH)
        if row.get("status") == "ok" and str(row.get("model") or "") == GEN_QWEN
    }
    for row in read_jsonl(JUDGE_PATH):
        arm = str(row.get("arm_id") or "")
        item_id = str(row.get("item_id") or "")
        model = str(row.get("model") or row.get("model_returned") or "")
        call_id = str(row.get("generation_call_id") or "")
        if arm not in arms or item_id not in subset:
            continue
        if model != ORIGINAL_JUDGE or row.get("status") != "ok":
            continue
        if call_id not in qwen_call_ids:
            continue
        original[(item_id, arm, GEN_QWEN)] = row
    return original


def load_manifest_if_any() -> dict[str, Any] | None:
    return read_json(SAMPLE_MANIFEST_PATH) if SAMPLE_MANIFEST_PATH.exists() else None


def hard_row_evidence(
    *,
    item_id: str,
    arm: str,
    answers: dict[tuple[str, str, str], dict[str, Any]],
    original: dict[tuple[str, str, str], dict[str, Any]],
) -> list[str]:
    evidence: list[str] = []
    for generator in (GEN_GEMINI, GEN_QWEN):
        label = "gemini" if generator == GEN_GEMINI else "qwen"
        answer = answers.get((item_id, arm, generator))
        if answer is not None:
            text = normalize_answer(str(answer.get("text") or ""))
            if text in {"INSUFFICIENT_EVIDENCE", "DONT_KNOW"}:
                evidence.append(f"{label}:abstained")
        judge = original.get((item_id, arm, generator))
        if judge is not None and str(judge.get("correct") or "") in {"no", "partly"}:
            evidence.append(f"{label}:judge_{judge.get('correct')}")
    return evidence


def build_hard_enriched_manifest(
    *,
    arms: list[str],
    sample_per_arm: int,
    subset_ids: list[str],
    answers: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    if not 1 <= sample_per_arm <= 25:
        raise ConfigurationError("sample_per_arm must be between 1 and 25")
    original = load_original_judges(arms=arms, subset_ids=subset_ids)
    rng = random.Random(SEED)
    item_rows_out: list[dict[str, Any]] = []
    for arm in arms:
        hard: list[str] = []
        evidence_by_item: dict[str, list[str]] = {}
        for item_id in subset_ids:
            evidence = hard_row_evidence(
                item_id=item_id, arm=arm, answers=answers, original=original
            )
            evidence_by_item[item_id] = evidence
            if evidence:
                hard.append(item_id)
        hard_sorted = sorted(hard)
        hard_set = set(hard_sorted)
        easy_sorted = sorted(item_id for item_id in subset_ids if item_id not in hard_set)
        if len(hard_sorted) > sample_per_arm:
            selected_hard = rng.sample(hard_sorted, sample_per_arm)
            selected_easy: list[str] = []
        else:
            selected_hard = hard_sorted
            remaining = sample_per_arm - len(selected_hard)
            if remaining > len(easy_sorted):
                raise ConfigurationError(
                    f"not enough items for arm {arm}: need {sample_per_arm}, "
                    f"hard={len(hard_sorted)} easy={len(easy_sorted)}"
                )
            selected_easy = rng.sample(easy_sorted, remaining)
        selected_hard_set = set(selected_hard)
        selected_easy_set = set(selected_easy)
        selected_ids = sorted(selected_hard_set | selected_easy_set)
        hard_probability = (
            min(len(hard_sorted), sample_per_arm) / len(hard_sorted)
            if hard_sorted
            else 0.0
        )
        easy_probability = (
            (sample_per_arm - min(len(hard_sorted), sample_per_arm)) / len(easy_sorted)
            if easy_sorted
            else 0.0
        )
        for item_id in selected_ids:
            is_hard = item_id in hard_set
            probability = hard_probability if is_hard else easy_probability
            for generator in (GEN_GEMINI, GEN_QWEN):
                item_rows_out.append(
                    {
                        "item_id": item_id,
                        "arm": arm,
                        "generator_model": generator,
                        "is_hard_row": is_hard,
                        "hard_evidence": evidence_by_item.get(item_id, []),
                        "hard_pool_size": len(hard_sorted),
                        "easy_pool_size": len(easy_sorted),
                        "eligible_pool_size": len(subset_ids),
                        "selected_hard": item_id in selected_hard_set,
                        "selected_easy": item_id in selected_easy_set,
                        "stratum": "hard" if is_hard else "easy",
                        "inclusion_probability": round(probability, 8),
                        "ipw_weight": round(1.0 / probability, 8) if probability > 0 else None,
                        "answer_available": (item_id, arm, generator) in answers,
                        "original_judge_available": (item_id, arm, generator) in original,
                    }
                )
    item_rows_out.sort(
        key=lambda row: (row["arm"], row["item_id"], row["generator_model"])
    )
    manifest = {
        "generated_at_utc": utc_now(),
        "seed": SEED,
        "arms": arms,
        "sample_per_arm": sample_per_arm,
        "total_items": len({(r["item_id"], r["arm"]) for r in item_rows_out}),
        "total_evaluations": len(item_rows_out),
        "hard_evaluations": sum(1 for row in item_rows_out if row["is_hard_row"]),
        "generators": [GEN_GEMINI, GEN_QWEN],
        "sampling_rule": (
            "Within each arm, include hard items where either generator abstained "
            "or the frozen Gemini-3.5-flash-lite judge labeled the answer no/partly; "
            "if more than sample_per_arm qualify, sample deterministically; otherwise "
            "fill remaining slots at random from non-hard items. The same selected item "
            "IDs are used for both Gemini and Qwen answers."
        ),
        "rows": item_rows_out,
    }
    write_json(SAMPLE_MANIFEST_PATH, manifest)
    return manifest


def manifest_to_selected_rows(
    manifest: dict[str, Any], *, judge_model: str
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for row in manifest.get("rows", []):
        generator = str(row["generator_model"])
        selected.append(
            {
                "item_id": str(row["item_id"]),
                "arm": str(row["arm"]),
                "generator_model": generator,
                "judge_model": judge_model,
                "is_hard_row": bool(row.get("is_hard_row")),
                "stratum": row.get("stratum"),
                "inclusion_probability": row.get("inclusion_probability"),
                "ipw_weight": row.get("ipw_weight"),
                "key": row_key(str(row["item_id"]), str(row["arm"]), generator, judge_model),
            }
        )
    random.Random(SEED).shuffle(selected)
    return selected


def weighted_agreement(paired: list[dict[str, Any]]) -> float:
    if not paired:
        return 0.0
    num = 0.0
    den = 0.0
    for row in paired:
        weight = float(row.get("ipw_weight") or 1.0)
        den += weight
        if row.get("second_correct") == row.get("original_correct"):
            num += weight
    return num / den if den else 0.0


def export_human_tiebreak(paired: list[dict[str, Any]]) -> None:
    if not paired:
        return
    disagreements = sorted(
        (row for row in paired if row["second_correct"] != row["original_correct"]),
        key=lambda row: (row["item_id"], row["arm"], row["generator_model"]),
    )
    agreements = sorted(
        (row for row in paired if row["second_correct"] == row["original_correct"]),
        key=lambda row: (row["item_id"], row["arm"], row["generator_model"]),
    )
    rng = random.Random(SEED)
    chosen = disagreements[:]
    remaining_slots = max(0, 40 - len(chosen))
    if remaining_slots > 0 and agreements:
        chosen.extend(rng.sample(agreements, min(remaining_slots, len(agreements))))
    chosen = chosen[:40]
    rng.shuffle(chosen)
    import csv

    key_rows = []
    with HUMAN_TIEBREAK_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "blind_id",
                "question",
                "gold_answer",
                "model_answer",
                "correct_A",
                "supported_A",
                "abstain_appropriate_A",
                "reason_A",
                "correct_B",
                "supported_B",
                "abstain_appropriate_B",
                "reason_B",
                "human_correct",
                "human_supported",
                "human_abstain_appropriate",
                "human_notes",
            ],
        )
        writer.writeheader()
        for index, row in enumerate(chosen, start=1):
            blind_id = f"T{index:03d}"
            flip = (index % 2 == 0)
            a_prefix = "original" if not flip else "second"
            b_prefix = "second" if not flip else "original"
            writer.writerow(
                {
                    "blind_id": blind_id,
                    "question": row["question"],
                    "gold_answer": row["gold_answer"],
                    "model_answer": row["model_answer"],
                    "correct_A": row[f"{a_prefix}_correct"],
                    "supported_A": row[f"{a_prefix}_supported"],
                    "abstain_appropriate_A": row[f"{a_prefix}_abstain"],
                    "reason_A": row[f"{a_prefix}_reason"],
                    "correct_B": row[f"{b_prefix}_correct"],
                    "supported_B": row[f"{b_prefix}_supported"],
                    "abstain_appropriate_B": row[f"{b_prefix}_abstain"],
                    "reason_B": row[f"{b_prefix}_reason"],
                    "human_correct": "",
                    "human_supported": "",
                    "human_abstain_appropriate": "",
                    "human_notes": "",
                }
            )
            key_rows.append(
                {
                    "blind_id": blind_id,
                    "item_id": row["item_id"],
                    "arm": row["arm"],
                    "generator_model": row["generator_model"],
                    "is_hard_row": row.get("is_hard_row"),
                    "judge_A": "gemini-3.5-flash-lite" if a_prefix == "original" else row["judge_model"],
                    "judge_B": "gemini-3.5-flash-lite" if b_prefix == "original" else row["judge_model"],
                }
            )
    write_json(HUMAN_TIEBREAK_KEY, {"rows": key_rows, "count": len(key_rows)})


def analyze(rows: list[dict[str, Any]], *, arms: list[str]) -> dict[str, Any]:
    subset_ids = read_json(SUBSET_PATH)["item_ids"]
    original = load_original_judges(arms=arms, subset_ids=subset_ids)
    manifest = load_manifest_if_any() or {"rows": []}
    manifest_lookup = {
        (str(r["item_id"]), str(r["arm"]), str(r["generator_model"])): r
        for r in manifest.get("rows", [])
    }
    paired: list[dict[str, Any]] = []
    for row in rows:
        if row.get("status") != "ok" or row.get("judge_parse_ok") is not True:
            continue
        key = (str(row.get("item_id")), str(row.get("arm")), str(row.get("generator_model")))
        judge_row = original.get(key)
        if judge_row is None:
            continue
        manifest_row = manifest_lookup.get(key, {})
        paired.append(
            {
                "item_id": key[0],
                "arm": key[1],
                "generator_model": key[2],
                "question": row.get("question") or "",
                "gold_answer": row.get("gold_answer") or "",
                "model_answer": row.get("model_answer") or "",
                "second_correct": str(row.get("correct") or ""),
                "original_correct": str(judge_row.get("correct") or ""),
                "second_supported": str(row.get("supported") or ""),
                "original_supported": str(judge_row.get("supported") or ""),
                "second_abstain": str(row.get("abstain_appropriate") or ""),
                "original_abstain": str(judge_row.get("abstain_appropriate") or ""),
                "second_reason": str(row.get("reason") or ""),
                "original_reason": str(judge_row.get("reason") or ""),
                "judge_model": str(row.get("judge_model") or ""),
                "is_hard_row": bool(manifest_row.get("is_hard_row")),
                "inclusion_probability": manifest_row.get("inclusion_probability"),
                "ipw_weight": manifest_row.get("ipw_weight"),
            }
        )

    by_generator: dict[str, Any] = {}
    for generator in (GEN_GEMINI, GEN_QWEN):
        subset_rows = [row for row in paired if row["generator_model"] == generator]
        a = [row["second_correct"] for row in subset_rows]
        b = [row["original_correct"] for row in subset_rows]
        by_generator[generator] = {
            "n": len(subset_rows),
            "sample_observed": bootstrap_pair_ci(a, b),
            "ipw_weighted_agreement": round(weighted_agreement(subset_rows), 6),
        }

    accuracy: dict[str, Any] = {}
    for generator in (GEN_GEMINI, GEN_QWEN):
        accuracy[generator] = {}
        for arm in arms:
            arm_rows = [row for row in paired if row["generator_model"] == generator and row["arm"] == arm]
            accuracy[generator][arm] = {
                "n": len(arm_rows),
                "gemini_judge_strict_accuracy": round(sum(1 for row in arm_rows if row["original_correct"] == "yes") / len(arm_rows), 6) if arm_rows else 0.0,
                "second_judge_strict_accuracy": round(sum(1 for row in arm_rows if row["second_correct"] == "yes") / len(arm_rows), 6) if arm_rows else 0.0,
            }

    arm_rankings: dict[str, dict[str, list[str]]] = {}
    arm_rankings_invariant: dict[str, bool] = {}
    for generator in (GEN_GEMINI, GEN_QWEN):
        arm_rankings[generator] = {}
        for judge_name, accuracy_key in (
            ("gemini_judge", "gemini_judge_strict_accuracy"),
            ("second_judge", "second_judge_strict_accuracy"),
        ):
            arm_rankings[generator][judge_name] = sorted(
                arms,
                key=lambda arm: (-accuracy[generator][arm][accuracy_key], arm),
            )
        arm_rankings_invariant[generator] = (
            arm_rankings[generator]["gemini_judge"]
            == arm_rankings[generator]["second_judge"]
        )

    overall_a = [row["second_correct"] for row in paired]
    overall_b = [row["original_correct"] for row in paired]
    result = {
        "generated_at_utc": utc_now(),
        "seed": SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "paired_rows": len(paired),
        "by_generator": by_generator,
        "overall": {"n": len(paired), "sample_observed": bootstrap_pair_ci(overall_a, overall_b), "ipw_weighted_agreement": round(weighted_agreement(paired), 6)},
        "strict_accuracy_by_arm": accuracy,
        "arm_rankings": arm_rankings,
        "arm_rankings_invariant": arm_rankings_invariant,
        "notes": [
            "Agreement is reported with a 95% Wilson score interval; Cohen's kappa uses a 10,000-resample paired bootstrap 95% CI.",
            "Sample-observed values reflect hard-row oversampling; IPW-weighted agreement restores population weights using manifest inclusion probabilities.",
            "Per-arm accuracy is a secondary consistency check on the sampled answer set; full arm rankings rest on the 275-item frozen Gemini-3.5-flash-lite judge.",
            "Arm-ranking invariance compares rankings from the second judge with the frozen Gemini-3.5-flash-lite rankings on this sample only.",
        ],
    }
    preserve_human = False
    if HUMAN_TIEBREAK_CSV.exists():
        import csv

        with HUMAN_TIEBREAK_CSV.open(encoding="utf-8-sig", newline="") as fh:
            preserve_human = any(
                str(row.get("human_correct") or "").strip()
                for row in csv.DictReader(fh)
            )
    if not preserve_human:
        export_human_tiebreak(paired)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    write_json(TABLE_PATHS["json"], result)
    TABLE_PATHS["md"].write_text(markdown_table(result, arms), encoding="utf-8")
    TABLE_PATHS["tex"].write_text(latex_table(result, arms), encoding="utf-8")
    return result


def fmt_ci(entry: dict[str, float]) -> str:
    return (
        f"{entry['observed_agreement']:.4f} "
        f"[{entry['agreement_wilson_ci_low']:.4f}, {entry['agreement_wilson_ci_high']:.4f}] / "
        f"{entry['observed_kappa']:.4f} "
        f"[{entry['kappa_bootstrap_ci_low']:.4f}, {entry['kappa_bootstrap_ci_high']:.4f}]"
    )


def markdown_table(result: dict[str, Any], arms: list[str]) -> str:
    lines = [
        "# Table D: second-judge agreement and bias",
        "",
        "Agreement uses a 95% Wilson score interval; Cohen's kappa uses a 10,000-resample paired bootstrap 95% CI. IPW restores population weights after hard-row oversampling.",
        "",
        "| generator family | n | agreement [Wilson CI] / kappa [bootstrap CI] | IPW agreement |",
        "|---|---:|---:|---:|",
    ]
    for generator in (GEN_GEMINI, GEN_QWEN):
        group = result["by_generator"][generator]
        entry = group["sample_observed"]
        label = "Gemini answers" if generator == GEN_GEMINI else "Qwen answers"
        lines.append(f"| {label} | {group['n']} | {fmt_ci(entry)} | {group['ipw_weighted_agreement']:.4f} |")
    lines.extend(
        [
            "",
            "## Strict accuracy by arm",
            "",
            "| generator family | arm | n | Gemini judge | second judge |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for generator in (GEN_GEMINI, GEN_QWEN):
        label = "Gemini answers" if generator == GEN_GEMINI else "Qwen answers"
        for arm in arms:
            values = result["strict_accuracy_by_arm"][generator][arm]
            lines.append(
                f"| {label} | {arm} | {values['n']} | "
                f"{values['gemini_judge_strict_accuracy']:.4f} | "
                f"{values['second_judge_strict_accuracy']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## Arm rankings",
            "",
            f"- Gemini answers invariant: {result['arm_rankings_invariant'][GEN_GEMINI]}",
            f"- Qwen answers invariant: {result['arm_rankings_invariant'][GEN_QWEN]}",
            "",
            "## Notes",
            "",
        ] + [f"- {note}" for note in result.get("notes", [])] + [
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def latex_escape(text: str) -> str:
    return text.replace("_", "\\_").replace("%", "\\%")


def latex_table(result: dict[str, Any], arms: list[str]) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Second-judge agreement and family self-preference diagnostics.}",
        "\\label{tab:second-judge}",
        "\\begin{tabular}{llrr}",
        "\\toprule",
        "Generator family & Arm & Gemini judge & Second judge \\\\",
        "\\midrule",
    ]
    for generator in (GEN_GEMINI, GEN_QWEN):
        label = "Gemini answers" if generator == GEN_GEMINI else "Qwen answers"
        group = result["by_generator"][generator]
        entry = group["sample_observed"]
        lines.append(
            f"\\multicolumn{{4}}{{l}}{{{label}: agreement {entry['observed_agreement']:.4f} "
            f"[{entry['agreement_wilson_ci_low']:.4f}, {entry['agreement_wilson_ci_high']:.4f}], "
            f"$\\kappa$ {entry['observed_kappa']:.4f} "
            f"[{entry['kappa_bootstrap_ci_low']:.4f}, {entry['kappa_bootstrap_ci_high']:.4f}], "
            f"IPW agreement {group['ipw_weighted_agreement']:.4f}}} \\\\"
        )
        for arm in arms:
            values = result["strict_accuracy_by_arm"][generator][arm]
            lines.append(
                f"{latex_escape(label)} & {latex_escape(arm)} & "
                f"{values['gemini_judge_strict_accuracy']:.4f} & "
                f"{values['second_judge_strict_accuracy']:.4f} \\\\"
            )
    lines.extend(
        [
            "\\midrule",
            "\\multicolumn{4}{p{0.92\\linewidth}}{\\footnotesize Agreement uses Wilson 95\\% CI; "
            "$\\kappa$ uses 10,000-resample paired bootstrap 95\\% CI. IPW corrects for hard-row "
            "oversampling. Per-arm accuracy is a secondary consistency check; full arm rankings "
            "rest on the 275-item frozen Gemini-3.5-flash-lite judge.} \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build/reuse the deterministic sample manifest and report cached vs remaining rows",
    )
    parser.add_argument("--sample-per-arm", type=int, default=SAMPLE_PER_ARM_DEFAULT)
    parser.add_argument(
        "--arms",
        default=",".join(DEFAULT_ARMS),
        help="comma-separated arms; default all four",
    )
    parser.add_argument("--model", default=PRIMARY_MODEL)
    parser.add_argument("--max-groq-tokens-per-day", type=int, default=DEFAULT_DAY_LIMIT)
    args = parser.parse_args()

    if str(args.model).startswith("qwen/"):
        raise ConfigurationError(f"qwen models are forbidden as judges: {args.model}")
    arms = [value.strip() for value in args.arms.split(",") if value.strip()]
    if not arms:
        raise ConfigurationError("--arms cannot be empty")
    for arm in arms:
        if arm not in DEFAULT_ARMS:
            raise ConfigurationError(f"unsupported arm: {arm}")

    items, subset_ids = load_subset(arms)
    answers = load_answers(arms=arms, subset_ids=subset_ids)

    if args.analyze:
        all_rows = read_jsonl(SECOND_JUDGE_PATH)
        result = analyze(all_rows, arms=arms)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    manifest = load_manifest_if_any()
    if (
        manifest is None
        or manifest.get("seed") != SEED
        or manifest.get("arms") != arms
        or int(manifest.get("sample_per_arm") or 0) != args.sample_per_arm
    ):
        manifest = build_hard_enriched_manifest(
            arms=arms,
            sample_per_arm=args.sample_per_arm,
            subset_ids=subset_ids,
            answers=answers,
        )
        print(f"[sample] wrote {SAMPLE_MANIFEST_PATH}")
    else:
        print(f"[sample] reusing {SAMPLE_MANIFEST_PATH}")

    selected = manifest_to_selected_rows(manifest, judge_model=args.model)
    for selected_row in selected:
        selected_row["answer_row"] = answers.get(
            (
                selected_row["item_id"],
                selected_row["arm"],
                selected_row["generator_model"],
            )
        )

    existing_rows = read_jsonl(SECOND_JUDGE_PATH)
    existing = {
        str(row.get("second_judge_key")): row
        for row in existing_rows
        if row.get("second_judge_key")
    }
    selected_keys = {str(row["key"]) for row in selected}
    cached_keys = {
        key
        for key in selected_keys
        if existing.get(key, {}).get("status") == "ok"
    }
    missing_answer_rows = [row for row in selected if row["answer_row"] is None]
    generators = Counter(row["generator_model"] for row in selected)
    hard_rows = sum(1 for row in selected if row["is_hard_row"])

    if args.dry_run:
        original = load_original_judges(arms=arms, subset_ids=subset_ids)
        missing_original = sum(
            1
            for row in selected
            if (row["item_id"], row["arm"], row["generator_model"]) not in original
        )
        by_generator = {
            generator: {
                "selected": sum(1 for row in selected if row["generator_model"] == generator),
                "cached": sum(
                    1
                    for row in selected
                    if row["generator_model"] == generator and row["key"] in cached_keys
                ),
                "missing_answer": sum(
                    1
                    for row in selected
                    if row["generator_model"] == generator and row["answer_row"] is None
                ),
            }
            for generator in (GEN_GEMINI, GEN_QWEN)
        }
        print(
            json.dumps(
                {
                    "manifest": str(SAMPLE_MANIFEST_PATH),
                    "manifest_rows": len(manifest.get("rows", [])),
                    "selected": len(selected),
                    "hard_rows": hard_rows,
                    "cached_rows": len(cached_keys),
                    "remaining_rows": len(selected) - len(cached_keys),
                    "missing_answer_rows": len(missing_answer_rows),
                    "missing_original_judge_rows": missing_original,
                    "preserved_checkpoint_rows": len(existing_rows),
                    "by_generator": by_generator,
                    "by_arm": {
                        arm: sum(1 for row in selected if row["arm"] == arm)
                        for arm in arms
                    },
                    "judge_model": args.model,
                    "api_called": False,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ConfigurationError("GROQ_API_KEY is not set")
    template = JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
    template_hash = sha256_text(template)
    judge_config = read_json(JUDGE_CONFIG_PATH)
    schema = frozen_schema(judge_config)
    contexts = load_contexts()
    cache = RawCache()
    limiter = GroqRateLimiter(day_limit=args.max_groq_tokens_per_day)
    client = SecondJudgeClient(
        model=args.model,
        api_key=api_key,
        raw_cache=cache,
        limiter=limiter,
        seed=SEED,
    )
    verification = client.verify_model()
    print(
        "[model] "
        f"requested={verification['requested_model']} "
        f"resolved={verification['resolved_model']} "
        f"fallback={verification['fallback_used']}"
    )
    print(
        "[queue] "
        f"selected={len(selected)} gemini_answers={generators[GEN_GEMINI]} "
        f"qwen_answers={generators[GEN_QWEN]} hard_rows={hard_rows} "
        f"cached={len(cached_keys)} missing_answers={len(missing_answer_rows)} "
        f"judge={client.model}"
    )

    quota_stop, metrics = run_rows(
        selected=selected,
        client=client,
        items=items,
        contexts=contexts,
        template=template,
        template_hash=template_hash,
        schema=schema,
        existing=existing,
    )

    final_rows = read_jsonl(SECOND_JUDGE_PATH)
    final_by_key = {
        str(row.get("second_judge_key")): row
        for row in final_rows
        if row.get("second_judge_key")
    }
    remaining = sum(
        1
        for key in selected_keys
        if final_by_key.get(key, {}).get("status") != "ok"
    )
    completed_rows = [
        final_by_key[key]
        for key in selected_keys
        if final_by_key.get(key, {}).get("status") == "ok"
    ]

    secret_scan = {"ok": True}
    try:
        secret_scan = assert_no_secrets_in_outputs()
    except SystemExit as exc:
        secret_scan = {"ok": False, "error": sanitize(str(exc))}

    analysis = analyze(completed_rows, arms=arms) if remaining == 0 else None
    reasonings = [
        int(row["reasoning_tokens"])
        for row in completed_rows
        if isinstance(row.get("reasoning_tokens"), int)
    ]
    total_tokens = 0
    for row in completed_rows:
        usage = row.get("usage") or {}
        value = usage.get("total_tokens")
        if not isinstance(value, (int, float)):
            value = (usage.get("input_tokens") or 0) + (usage.get("output_tokens") or 0)
        total_tokens += int(value or 0)
    tokens_per_row = total_tokens / len(completed_rows) if completed_rows else 0.0
    target_tokens = int(round(tokens_per_row * len(selected)))
    target_days = math.ceil(target_tokens / args.max_groq_tokens_per_day) if target_tokens else 0

    resume_command = (
        "bangla-rag/.venv/bin/python experiments/mdpi_revision/run_second_judge.py"
        f" --sample-per-arm {args.sample_per_arm} --arms {args.arms}"
        f" --max-groq-tokens-per-day {args.max_groq_tokens_per_day}"
    )
    summary = {
        "generated_at_utc": utc_now(),
        "seed": SEED,
        "mode": f"sample_{len(selected)}",
        "sample_manifest": str(SAMPLE_MANIFEST_PATH),
        "arms": arms,
        "answers_available": {
            generator: sum(
                1 for key, row in answers.items() if key[2] == generator
            )
            for generator in (GEN_GEMINI, GEN_QWEN)
        },
        "selected": len(selected),
        "hard_rows": hard_rows,
        "generators": dict(generators),
        "cached_at_start": len(cached_keys),
        "missing_answer_rows_at_start": len(missing_answer_rows),
        "model_verification": verification,
        "template_sha256": template_hash,
        "schema": schema,
        "metrics": metrics,
        "remaining": remaining,
        "quota_stop": quota_stop,
        "resume_command": None if remaining == 0 else resume_command,
        "token_estimate": {
            "observed_total_tokens": total_tokens,
            "tokens_per_completed_row": round(tokens_per_row, 2),
            "target_row_token_estimate": target_tokens,
            "max_tokens_per_day": args.max_groq_tokens_per_day,
            "estimated_target_days": target_days,
        },
        "secret_scan": secret_scan,
        "analysis": analysis,
    }
    write_json(SUMMARY_PATH, summary)

    parse_rate = (
        metrics["parse_ok"] / metrics["processed"] if metrics["processed"] else 0.0
    )
    print(
        json.dumps(
            {
                "valid_json_parse_rate": round(parse_rate, 6),
                "reasoning_tokens_mean": round(sum(reasonings) / len(reasonings), 2) if reasonings else 0.0,
                "reasoning_tokens_max": max(reasonings) if reasonings else 0,
                "agreement_vs_gemini_judge": (
                    analysis["by_generator"] if analysis is not None else None
                ),
                "target_row_token_estimate": target_tokens,
                "estimated_target_days": target_days,
                "remaining": remaining,
                "quota_stop": quota_stop,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if quota_stop is not None:
        print(f"[stop] quota exhausted; resume with: {resume_command}")
    elif remaining:
        print(f"[stop] {remaining} rows remain; rerun to continue")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DailyQuotaExceeded as exc:
        print(f"[stop] daily quota exceeded: {sanitize(str(exc))}")
        raise SystemExit(0)
    except ConfigurationError as exc:
        print(f"[stop] configuration error: {sanitize(str(exc))}")
        raise SystemExit(2)
