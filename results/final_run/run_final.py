from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
BANGLA_ROOT = ROOT / "bangla-rag"
FINAL_RUN = ROOT / "results" / "final_run"
STATE = FINAL_RUN / "state"
CALL_LOG = FINAL_RUN / "call_log.jsonl"
COST_LEDGER = STATE / "cost_ledger.json"
RUN_STATE = STATE / "stage0_state.json"
CANARY_PATH = STATE / "stage0_items.json"
CONTEXTS_PATH = STATE / "stage0_contexts.jsonl"
GEN_OUTPUT = FINAL_RUN / "stage0_generations.jsonl"
JUDGE_OUTPUT = FINAL_RUN / "stage0_judgments.jsonl"
DEFERRED_PATH = FINAL_RUN / "stage0_deferred.jsonl"
OUT_OF_SCOPE_ARCHIVE = FINAL_RUN / "stage0_out_of_scope_aborted_arms.jsonl"
HASH_DIR = FINAL_RUN / "hash_checks"
REPORT_JSON = FINAL_RUN / "stage0_report.json"
REPORT_MD = FINAL_RUN / "stage0_report.md"
INFRA_LOG = FINAL_RUN / "infra_change_log.md"
RESUME_COMMAND = "bangla-rag/.venv/bin/python results/final_run/run_final.py stage0"

CONFIG_PATH = ROOT / "results" / "final_plan" / "final_run_config.json"
MANIFEST_PATH = ROOT / "results" / "final_plan" / "freeze_manifest.json"
SOURCE_CSV = BANGLA_ROOT / "data" / "custom_final_v3.csv"
TEST_SPLIT = BANGLA_ROOT / "data" / "splits_v3b" / "test.json"
GEN_CACHE_SOURCE = BANGLA_ROOT / "results" / "phase5_v3" / "cache.sqlite"
JUDGE_CACHE_SOURCE = ROOT / "results" / "judge_validation" / "model_judge_v1" / "judge_cache.sqlite"
GEN_CACHE = STATE / "generation_cache.sqlite"
JUDGE_CACHE = STATE / "judge_cache.sqlite"
BASELINE_PATH = STATE / "source_cache_baseline.json"

sys.path.insert(0, str(BANGLA_ROOT))
sys.path.insert(0, str(BANGLA_ROOT / "experiments"))

from dotenv import load_dotenv

load_dotenv(BANGLA_ROOT / ".env")

from phase4_context_compression import E5Encoder, O200k
from src.batch2_gemini import (
    GeminiAPIError,
    GeminiCallSpec,
    GeminiClient,
    SQLiteGeminiCache,
    classify_gemini_error,
    compute_backoff,
    parse_json_text,
    parse_usage,
)
from src.batch2_text import E5_QUERY_PREFIX
from src.compression import build_candidates, m0_top_k, m1_hard_budget, m2_e5
from src.phase3_artifacts import (
    bm25_rankings,
    build_dense_index,
    build_units_and_parent_index,
    dense_rankings,
    hybrid_rankings,
    load_bm25,
    load_parent_texts,
    main_hybrid_params,
    UNITS_EMB,
)
from src.phase5_eval import C0_PROMPT, CONTEXT_PROMPT, build_prompt, normalize_answer

import numpy as np

from api_scheduler import GeminiScheduler, SchedulerConfig, SchedulerLimitError

GEN_THINKING_JSON = json.dumps({"thinking_budget": 0}, sort_keys=True)
JUDGE_EXPECTED = {
    "correct": {"yes", "partly", "no", "abstained"},
    "supported": {"yes", "partly", "no", "n/a"},
    "abstain_appropriate": {"yes", "no", "n/a"},
}
FORBIDDEN_JUDGE_TOKENS = (
    "answer_correct",
    "human_correct",
    "human_supported",
    "bucket_hint",
    "Config:",
    "Human label:",
    "Scorer output:",
    "Score:",
    "score=",
)
JUDGE_FIELD_TOKENS = ("QUESTION:", "GOLD_ANSWER:", "CONTEXT:", "MODEL_ANSWER:")
ACTIVE_ARM_IDS = ("C0", "dense_top5_C1", "M1_B512", "M2_B512")
MAX_GENERAL_RETRIES = 2
MAX_503_ATTEMPTS = 2
CANARY_BATCH_SIZE = 5


class StopRun(RuntimeError):
    def __init__(self, info: dict[str, Any]) -> None:
        self.info = info
        super().__init__(str(info.get("kind") or info.get("type") or "stop"))


class DeferRow(RuntimeError):
    def __init__(self, info: dict[str, Any]) -> None:
        self.info = info
        super().__init__("defer")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def utc_day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def batched(rows: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [rows[index:index + size] for index in range(0, len(rows), size)]


def unresolved_deferred() -> list[dict[str, Any]]:
    rows = read_jsonl(DEFERRED_PATH)
    resolved = {
        row.get("qualified_row_id")
        for row in rows
        if row.get("status") == "resolved"
    }
    return [
        row
        for row in rows
        if row.get("status") != "resolved" and row.get("qualified_row_id") not in resolved
    ]


def deferred_pending_keys() -> set[str]:
    return {
        row.get("qualified_row_id")
        for row in unresolved_deferred()
        if row.get("qualified_row_id")
    }


def mark_deferred_resolved(kind: str, key: str) -> None:
    append_jsonl(
        DEFERRED_PATH,
        {
            "stage": "stage0",
            "kind": kind,
            "qualified_row_id": key,
            "status": "resolved",
            "at_utc": utc_now(),
        },
    )


def validate_generation_batch(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [f"{row.get('arm_id')}:{row.get('item_id')}" for row in rows]
    return {
        "rows": len(rows),
        "unique_rows": len(set(keys)),
        "nonempty_text": sum(bool(str(row.get("text", "")).strip()) for row in rows),
        "prompt_hashes_present": sum(bool(row.get("prompt_sha256")) for row in rows),
        "ok": len(keys) == len(set(keys)) and all(
            str(row.get("text", "")).strip() and row.get("prompt_sha256") for row in rows
        ),
    }


def validate_judge_batch(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [f"{row.get('arm_id')}:{row.get('item_id')}" for row in rows]
    return {
        "rows": len(rows),
        "unique_rows": len(set(keys)),
        "parse_ok": sum(row.get("parse_ok") is True for row in rows),
        "prompt_hash_ok": sum(
            row.get("judge_prompt_sha256") == config_judge_hash() for row in rows
        ),
        "ok": len(keys) == len(set(keys)) and all(row.get("parse_ok") is True for row in rows),
    }


def config_judge_hash() -> str:
    return read_json(CONFIG_PATH)["judge"]["prompt_sha256"]


def sanitize(value: Any) -> str:
    text = str(value or "")
    key = os.environ.get("GEMINI_API_KEY") or ""
    if key:
        text = text.replace(key, "[REDACTED_KEY]")
    return re.sub(r"AIza[0-9A-Za-z_\-]{10,}", "[REDACTED_KEY]", text)


def load_config() -> dict[str, Any]:
    config = read_json(CONFIG_PATH)
    if not config["billing"]["free_tier_only"]:
        raise SystemExit("[stop] free_tier_only is false")
    if config["billing"]["billing_changes_enabled"]:
        raise SystemExit("[stop] billing changes are enabled")
    if config["billing"]["paid_route_enabled"]:
        raise SystemExit("[stop] paid route is enabled")
    if float(config["billing"]["usd_hard_cap"]) != 2.0:
        raise SystemExit("[stop] hard cap is not $2.00")
    if [arm["arm_id"] for arm in config["arms"]] != list(ACTIVE_ARM_IDS):
        raise SystemExit("[stop] active arm set is not the approved Option B scope")
    network = config["network_policy"]
    expected_network = {
        "max_requests_per_60s": 10,
        "rolling_window_seconds": 60,
        "max_concurrent_requests": 1,
        "wait_between_requests_seconds": 6.0,
        "circuit_breaker_503_threshold": 8,
        "circuit_breaker_pause_seconds": 600,
    }
    for key, expected in expected_network.items():
        if network.get(key) != expected:
            raise SystemExit(f"[stop] network_policy.{key} is not approved value")
    caps = network.get("per_model_daily_caps_pt", {})
    expected_models = {config["generation"]["model"], config["judge"]["model"]}
    if set(caps) != expected_models:
        raise SystemExit("[stop] per-model daily caps do not match frozen models")
    if any(int(cap) <= 0 or int(cap) > 480 for cap in caps.values()):
        raise SystemExit("[stop] per-model daily cap is outside the approved range")
    if network.get("default_daily_cap_model") not in expected_models:
        raise SystemExit("[stop] default daily cap model is not a frozen model")
    return config



def load_source_rows() -> dict[str, dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with SOURCE_CSV.open(encoding="utf-8-sig", newline="") as fh:
        return {row["source_record_id"]: row for row in csv.DictReader(fh)}


def unanswerable_type(row: dict[str, str]) -> str:
    if row["category"] == "answerable":
        return "answerable"
    if row["category"] == "naturally_unanswerable":
        return "hand_written_naturally_unanswerable"
    return "removed_evidence"


def select_canary(rows: dict[str, dict[str, str]], seed: int) -> list[dict[str, Any]]:
    test_ids = json.loads(TEST_SPLIT.read_text(encoding="utf-8"))
    if len(test_ids) != 275:
        raise SystemExit("[stop] frozen test split is not 275 items")
    answerable = sorted(rid for rid in test_ids if rows[rid]["category"] == "answerable")
    removed = sorted(rid for rid in test_ids if rows[rid]["category"] == "removed_evidence")
    natural = sorted(rid for rid in test_ids if rows[rid]["category"] == "naturally_unanswerable")
    if len(answerable) < 18 or len(removed) < 3 or len(natural) < 4:
        raise SystemExit("[stop] test split cannot satisfy canary strata")
    rng = random.Random(seed)
    chosen = (
        rng.sample(answerable, 18)
        + rng.sample(removed, 3)
        + rng.sample(natural, 4)
    )
    by_id = {rid: i for i, rid in enumerate(test_ids)}
    chosen.sort(key=lambda rid: by_id[rid])
    return [
        {
            "item_id": rid,
            "category": rows[rid]["category"],
            "unanswerable_type": unanswerable_type(rows[rid]),
        }
        for rid in chosen
    ]


def arm_ids(config: dict[str, Any]) -> list[str]:
    return [arm["arm_id"] for arm in config["arms"]]


def select_active_contexts(contexts: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    active = set(arm_ids(config))
    return [row for row in contexts if row.get("arm_id") in active]


def verify_hashes(label: str, expected_manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    manifest = expected_manifest or read_json(MANIFEST_PATH)
    expected = dict(manifest["paths"])
    if BASELINE_PATH.exists():
        expected.update(read_json(BASELINE_PATH))
    results = {}
    mismatches = []
    for path_text, want in sorted(expected.items()):
        path = ROOT / path_text
        got = sha256_path(path) if path.exists() else "MISSING"
        ok = got == want
        results[path_text] = {"expected": want, "actual": got, "ok": ok}
        if not ok:
            mismatches.append(path_text)
    payload = {
        "label": label,
        "verified_at_utc": utc_now(),
        "ok": not mismatches,
        "mismatches": mismatches,
        "paths": results,
    }
    write_json(HASH_DIR / f"{label}.json", payload)
    if mismatches:
        raise StopRun({"kind": "hash_mismatch", "label": label, "mismatches": mismatches})
    return payload


def verify_prompt_templates() -> dict[str, Any]:
    text = (BANGLA_ROOT / "results" / "phase5_v3" / "prompts.md").read_text(encoding="utf-8")
    payload = {
        "verified_at_utc": utc_now(),
        "c0_prompt_found": C0_PROMPT in text,
        "context_prompt_found": CONTEXT_PROMPT in text,
        "c0_prompt_sha256": sha256_text(C0_PROMPT),
        "context_prompt_sha256": sha256_text(CONTEXT_PROMPT),
    }
    payload["ok"] = bool(payload["c0_prompt_found"] and payload["context_prompt_found"])
    write_json(HASH_DIR / "prompt_templates.json", payload)
    if not payload["ok"]:
        raise StopRun({"kind": "prompt_template_mismatch", "details": payload})
    return payload


def api_key_exposure_check() -> dict[str, Any]:
    key = os.environ.get("GEMINI_API_KEY") or ""
    key_pattern = re.compile(r"AIza[0-9A-Za-z_\-]{10,}")
    exposed: list[str] = []
    suffixes = {".json", ".jsonl", ".md", ".txt", ".csv"}
    for path in FINAL_RUN.rglob("*"):
        if not path.is_file() or path.suffix not in suffixes:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if (key and key in text) or key_pattern.search(text):
            exposed.append(str(path.relative_to(ROOT)))
    return {"ok": not exposed, "paths": sorted(exposed)}


def seed_baseline() -> None:
    manifest = read_json(MANIFEST_PATH)
    baseline = {}
    for path in (GEN_CACHE_SOURCE, JUDGE_CACHE_SOURCE):
        baseline[str(path.relative_to(ROOT))] = sha256_path(path)
    writes: dict[str, str] = {}
    for source, target in ((GEN_CACHE_SOURCE, GEN_CACHE), (JUDGE_CACHE_SOURCE, JUDGE_CACHE)):
        source_hash = sha256_path(source)
        target_hash = sha256_path(target) if target.exists() else "MISSING"
        writes[str(target.relative_to(ROOT))] = target_hash
        if source_hash != target_hash:
            raise StopRun(
                {
                    "kind": "cache_copy_mismatch",
                    "source": str(source.relative_to(ROOT)),
                    "target": str(target.relative_to(ROOT)),
                    "source_sha256": source_hash,
                    "target_sha256": target_hash,
                }
            )
    write_json(HASH_DIR / "initial_cache_copies.json", writes)
    write_json(BASELINE_PATH, baseline)
    for name in ("stage0_generation_before", "stage0_generation_after", "stage0_judge_before", "stage0_judge_after"):
        (HASH_DIR / f"{name}.json").unlink(missing_ok=True)
    entries = [
        "# Infrastructure change log",
        "",
        "- No frozen dataset, split, prompt, config, judge prompt, label, or previous output was edited.",
        "- Created the isolated runner state under `results/final_run/state/` and copied the existing generation and judge caches there before any new call.",
        "- Latest instruction overrides the older two-retry wording: HTTP 503 uses at most two total attempts with backoff, then continues and defers the row.",
        "",
    ]
    INFRA_LOG.write_text("\n".join(entries), encoding="utf-8")


class CallCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS responses (
                model TEXT NOT NULL,
                thinking_setting TEXT NOT NULL,
                prompt_hash TEXT NOT NULL,
                response_json TEXT NOT NULL,
                usage_json TEXT NOT NULL,
                prompt_tokens_est INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (model, thinking_setting, prompt_hash)
            )
            """
        )
        self.conn.commit()

    def get(self, model: str, prompt_hash: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT response_json, usage_json, prompt_tokens_est, created_at "
            "FROM responses WHERE model=? AND thinking_setting=? AND prompt_hash=?",
            (model, GEN_THINKING_JSON, prompt_hash),
        ).fetchone()
        if row is None:
            return None
        return {
            "response": json.loads(row[0]),
            "usage": json.loads(row[1]),
            "prompt_tokens_est": int(row[2]),
            "created_at": row[3],
        }

    def put(self, model: str, prompt_hash: str, response: dict[str, Any], usage: Any, prompt_tokens_est: int) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO responses "
            "(model, thinking_setting, prompt_hash, response_json, usage_json, prompt_tokens_est, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                model,
                GEN_THINKING_JSON,
                prompt_hash,
                json.dumps(response, ensure_ascii=False),
                json.dumps(
                    {
                        "input_tokens": usage.input_tokens,
                        "output_tokens": usage.output_tokens,
                        "thinking_tokens": usage.thinking_tokens,
                        "total_tokens": usage.total_tokens,
                    }
                ),
                int(prompt_tokens_est),
                utc_now(),
            ),
        )
        self.conn.commit()

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0])


class CostLedger:
    def __init__(self, cap: float) -> None:
        self.cap = cap
        state = read_json(COST_LEDGER) if COST_LEDGER.exists() else {}
        self.events = list(state.get("events", []))
        self.cost = float(state.get("cost_usd", 0.0))
        self.fresh = int(state.get("fresh_calls", 0))
        self.cached = int(state.get("cached_calls", 0))

    def check(self, per_call_cap: float) -> None:
        if self.cost + per_call_cap > self.cap + 1e-12:
            raise StopRun(
                {
                    "kind": "cost_cap",
                    "cost_usd": round(self.cost, 8),
                    "per_call_cap_usd": round(per_call_cap, 8),
                    "cap_usd": self.cap,
                }
            )

    def note(self, event: dict[str, Any]) -> None:
        self.events.append(event)
        self.cost += float(event.get("cost_usd", 0.0))
        if event.get("cached"):
            self.cached += 1
        else:
            self.fresh += 1
        self.save()

    def save(self) -> None:
        write_json(
            COST_LEDGER,
            {
                "cost_usd": self.cost,
                "fresh_calls": self.fresh,
                "cached_calls": self.cached,
                "events": self.events,
            },
        )

    def summary(self) -> dict[str, Any]:
        return {
            "conservative_cost_usd": round(self.cost, 8),
            "fresh_calls": self.fresh,
            "cached_calls": self.cached,
            "cap_usd": self.cap,
        }


def fresh_today() -> int:
    day = utc_day()
    return sum(
        1
        for entry in read_jsonl(CALL_LOG)
        if entry.get("date") == day and entry.get("fresh") is True
    )


def log_call(entry: dict[str, Any]) -> dict[str, Any]:
    day = utc_day()
    enriched = dict(entry)
    enriched.setdefault("at_utc", utc_now())
    enriched["date"] = day
    enriched.setdefault("quota_date_pt", day)
    enriched["requests_today"] = fresh_today() + (1 if entry.get("fresh") else 0)
    append_jsonl(CALL_LOG, enriched)
    return enriched


def _jitter() -> float:
    return random.uniform(0.05, 0.30)


def _retry_delay(kind: str, attempt: int, exc: BaseException) -> float:
    hint = getattr(exc, "retry_after_seconds", None)
    hint = float(hint) if hint else None
    if kind == "rate_limit":
        backoff = min(60.0, 4.0 * (2.0 ** max(0, attempt - 1)))
        return max(backoff, hint or 0.0) + _jitter()
    backoff = compute_backoff(attempt, hint, base=2.0, factor=2.0, cap=30.0 if kind == "timeout" else 60.0)
    return backoff + _jitter()


def _record_log_fields(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "at_utc": str(record["acquired_at_utc"]),
        "quota_date_pt": str(record["quota_date_pt"]),
        "rolling_count": int(record["rolling_count"]),
        "consecutive_503_count": int(record["consecutive_503_count"]),
        "daily_usage": int(record["daily_usage"]),
        "daily_cap": int(record["daily_cap"]),
        "retry_delay_s": round(float(record["retry_delay_s"]), 3),
        "circuit_breaker_pause_s": round(float(record["circuit_breaker_pause_s"]), 3),
        "breaker_open": bool(record["breaker_open"]),
    }


def _cached_log_fields(scheduler: GeminiScheduler) -> dict[str, Any]:
    snapshot = scheduler.snapshot()
    return {
        "at_utc": utc_now(),
        "quota_date_pt": str(snapshot["quota_date_pt"]),
        "rolling_count": int(snapshot["rolling_count"]),
        "consecutive_503_count": int(snapshot["consecutive_503_count"]),
        "daily_usage": int(snapshot["daily_usage"]),
        "daily_cap": int(snapshot["daily_cap"]),
        "retry_delay_s": 0.0,
        "circuit_breaker_pause_s": 0.0,
        "breaker_open": bool(snapshot["breaker_open"]),
    }


def call_once(
    generate: Callable[[], Any],
    meta: dict[str, Any],
    per_call_cap: float,
    ledger: CostLedger,
    pricing: dict[str, float],
    scheduler: GeminiScheduler,
) -> Any:
    for attempt in range(1, MAX_GENERAL_RETRIES + 2):
        cached_probe = bool(meta.get("cached_probe", False))
        started = time.time()
        result: Any = None
        exc: BaseException | None = None
        status: int | None = 200
        record: dict[str, Any] | None = None
        if cached_probe:
            try:
                result = generate()
            except Exception as caught:
                exc = caught
                status = int(caught.status) if isinstance(caught, GeminiAPIError) else None
        else:
            ledger.check(per_call_cap)
            try:
                with scheduler.slot(meta.get("model")) as slot:
                    try:
                        result = generate()
                    except GeminiAPIError as caught:
                        exc = caught
                        status = int(caught.status)
                    except Exception as caught:
                        exc = caught
                        status = None
                    kind = "success" if exc is None else classify_gemini_error(exc)
                    retry_delay = 0.0 if exc is None else _retry_delay(kind, attempt, exc)
                    record = slot.record(
                        status,
                        retry_delay_s=retry_delay,
                        final_status="success" if exc is None else "pending",
                    )
            except SchedulerLimitError as caught:
                raise StopRun({"kind": caught.kind, **caught.details}) from caught

        fields = _record_log_fields(record) if record is not None else _cached_log_fields(scheduler)
        latency = round(time.time() - started, 3)

        if exc is None:
            usage = getattr(result, "usage", None)
            cached = bool(getattr(result, "cached", False))
            cost = 0.0
            if usage is not None and not cached:
                input_tokens = int(usage.input_tokens or 0)
                output_tokens = int(usage.output_tokens or 0) + int(usage.thinking_tokens or 0)
                cost = (
                    input_tokens / 1e6 * pricing["input_per_m_usd"]
                    + output_tokens / 1e6 * pricing["output_per_m_usd"]
                )
            token_usage = {
                "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
                "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
                "thinking_tokens": int(getattr(usage, "thinking_tokens", 0) or 0),
            }
            meta_with_result = dict(meta)
            meta_with_result.pop("cached_probe", None)
            log_call(
                {
                    **meta_with_result,
                    **fields,
                    "http_status": status,
                    "latency_s": latency,
                    "attempt": attempt,
                    "fresh": not cached,
                    "cached": cached,
                    "token_usage": token_usage,
                    "cost_usd": round(cost, 8),
                    "final_status": "success",
                }
            )
            ledger.note(
                {
                    "stage": meta.get("stage"),
                    "kind": meta.get("kind"),
                    "qualified_row_id": meta.get("qualified_row_id"),
                    "cached": cached,
                    "cost_usd": cost,
                    "usage": token_usage,
                    "at_utc": utc_now(),
                }
            )
            return result

        kind = classify_gemini_error(exc)
        error = sanitize(exc.body if isinstance(exc, GeminiAPIError) else str(exc))[:500]
        retry_delay = float(record["retry_delay_s"]) if record is not None else 0.0
        breaker_pause = float(record["circuit_breaker_pause_s"]) if record is not None else 0.0
        stop_info = {
            "kind": kind,
            "http_status": status,
            "error": error,
            "model": meta.get("model"),
            "label": meta.get("qualified_row_id") or meta.get("item_id"),
        }

        if kind == "daily_quota_exhausted" or status == 429:
            if kind == "daily_quota_exhausted":
                final_status = "stopped"
                log_call({**meta, **fields, "http_status": status, "latency_s": latency, "attempt": attempt, "fresh": not cached_probe, "cached": False, "error": error, "token_usage": None, "final_status": final_status})
                write_state(
                    "stopped_before_judge",
                    stop_info=stop_info,
                    stop_reason="daily_quota_429",
                )
                raise StopRun(stop_info)
            if attempt > MAX_GENERAL_RETRIES:
                final_status = "stopped"
                log_call({**meta, **fields, "http_status": status, "latency_s": latency, "attempt": attempt, "fresh": not cached_probe, "cached": False, "error": error, "token_usage": None, "final_status": final_status})
                raise StopRun({**stop_info, "kind": "rate_limit_retries_exhausted"})
            final_status = "retry_scheduled"
            log_call({**meta, **fields, "http_status": status, "latency_s": latency, "attempt": attempt, "fresh": not cached_probe, "cached": False, "error": error, "token_usage": None, "final_status": final_status})
            time.sleep(retry_delay)
            continue

        if status == 503:
            final_status = "breaker_open" if breaker_pause > 0 else ("retry_scheduled" if attempt < MAX_503_ATTEMPTS else "deferred")
            log_call({**meta, **fields, "http_status": status, "latency_s": latency, "attempt": attempt, "fresh": not cached_probe, "cached": False, "error": error, "token_usage": None, "final_status": final_status})
            if breaker_pause > 0 or attempt >= MAX_503_ATTEMPTS:
                raise DeferRow({**stop_info, "circuit_breaker_pause_s": round(breaker_pause, 3)})
            time.sleep(retry_delay)
            continue

        if kind in {"transient", "timeout"}:
            if attempt > MAX_GENERAL_RETRIES:
                final_status = "deferred"
                log_call({**meta, **fields, "http_status": status, "latency_s": latency, "attempt": attempt, "fresh": not cached_probe, "cached": False, "error": error, "token_usage": None, "final_status": final_status})
                raise DeferRow(stop_info)
            final_status = "retry_scheduled"
            log_call({**meta, **fields, "http_status": status, "latency_s": latency, "attempt": attempt, "fresh": not cached_probe, "cached": False, "error": error, "token_usage": None, "final_status": final_status})
            time.sleep(retry_delay)
            continue

        log_call({**meta, **fields, "http_status": status, "latency_s": latency, "attempt": attempt, "fresh": not cached_probe, "cached": False, "error": error, "token_usage": None, "final_status": "stopped"})
        raise StopRun(stop_info)

    raise StopRun({"kind": "retries_exhausted"})


def build_contexts(items: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    rows = load_source_rows()
    o200k = O200k()
    e5 = E5Encoder()
    _, _, _, pidx = build_units_and_parent_index()
    unit_emb = np.load(UNITS_EMB).astype(np.float32)
    index, _ = build_dense_index()
    parent_texts = load_parent_texts()
    bm25 = load_bm25(list(parent_texts.values()))
    summary = read_json(BANGLA_ROOT / "results" / "phase3_dense_hybrid_summary.json")
    bm25_params = summary["bm25"]
    hybrid_params = main_hybrid_params()
    query_rows = [
        {"question_id": item["item_id"], "question": rows[item["item_id"]]["question"]}
        for item in items
    ]
    qvec = e5.embed([E5_QUERY_PREFIX + row["question"] for row in query_rows])
    dense = dense_rankings(
        index, unit_emb, pidx, qvec, query_rows, top_k=100, full_search=True
    )
    sparse = bm25_rankings(
        bm25,
        pidx,
        query_rows,
        k1=float(bm25_params["k1"]),
        b=float(bm25_params["b"]),
        top_k=100,
    )
    hybrid = hybrid_rankings(
        sparse,
        dense,
        query_rows,
        rrf_k=int(hybrid_params["rrf_k"]),
        w_bm25=float(hybrid_params["w_bm25"]),
        fuse_depth=int(hybrid_params["fuse_depth"]),
    )

    def passages(ranking: list[str]) -> list[str]:
        return [parent_texts[pid] for pid in ranking]

    budgets = {int(value) for value in config["generation"]["compression"]["budgets"]}
    if budgets != {256, 512, 1024}:
        raise SystemExit("[stop] frozen budgets changed")
    out = []
    for i, item in enumerate(items):
        rid = item["item_id"]
        dense_top10 = passages(dense[rid][:10])
        hybrid_top10 = passages(hybrid[rid][:10])
        contexts = {
            "C0": "",
            "dense_top5_C1": m0_top_k(dense_top10[:5], 5),
            "M1_B256": m1_hard_budget(dense_top10, 256, o200k.count, o200k.truncate),
            "M1_B512": m1_hard_budget(dense_top10, 512, o200k.count, o200k.truncate),
            "M1_B1024": m1_hard_budget(dense_top10, 1024, o200k.count, o200k.truncate),
        }
        for arm_id, budget, source_passages in (
            ("M2_B256", 256, dense_top10),
            ("M2_B512", 512, dense_top10),
            ("hybrid_M2_B1024", 1024, hybrid_top10),
        ):
            candidates = build_candidates(source_passages)
            if candidates:
                vectors = e5.embed([f"passage: {c.text}" for c in candidates])
                scores = vectors @ qvec[i]
                contexts[arm_id] = m2_e5(
                    candidates, scores, budget, o200k.count, o200k.truncate
                ).context
            else:
                contexts[arm_id] = ""
        for arm_id in arm_ids(config):
            context = contexts[arm_id]
            out.append(
                {
                    "stage": "stage0",
                    "item_id": rid,
                    "arm_id": arm_id,
                    "category": item["category"],
                    "unanswerable_type": item["unanswerable_type"],
                    "question": rows[rid]["question"],
                    "gold_answer": rows[rid]["answer"],
                    "context_sent": context,
                    "context_sha256": sha256_text(context),
                    "dense_top10_sha256": sha256_text("\n\n".join(dense_top10)),
                    "hybrid_top10_sha256": sha256_text("\n\n".join(hybrid_top10)),
                    "retrieval": "question_text_only",
                }
            )
    return out


def prepare_inputs(config: dict[str, Any]) -> list[dict[str, Any]]:
    items = select_canary(load_source_rows(), int(config["split"]["seed"]))
    write_json(CANARY_PATH, items)
    contexts = build_contexts(items, config)
    CONTEXTS_PATH.unlink(missing_ok=True)
    for row in contexts:
        append_jsonl(CONTEXTS_PATH, row)
    return contexts


def completed_keys(path: Path) -> set[str]:
    keys = set()
    for row in read_jsonl(path):
        key = f"{row.get('arm_id')}:{row.get('item_id')}"
        if key in keys:
            raise SystemExit(f"[stop] duplicate completed row in {path}: {key}")
        keys.add(key)
    return keys


def prompt_cap(text: str, o200k: O200k, pricing: dict[str, float], max_output: int) -> float:
    tokens = max(1, int(o200k.count(text) * 1.5) + 64)
    return tokens / 1e6 * pricing["input_per_m_usd"] + max_output / 1e6 * pricing["output_per_m_usd"]


def write_state(status: str, **extra: Any) -> None:
    payload = {
        "status": status,
        "updated_at_utc": utc_now(),
        "generation_completed": len(completed_keys(GEN_OUTPUT)),
        "judge_completed": len(completed_keys(JUDGE_OUTPUT)),
        "deferred_rows": len(unresolved_deferred()),
        "resume_command": RESUME_COMMAND,
    }
    payload.update(extra)
    write_json(RUN_STATE, payload)


def run_generation(
    config: dict[str, Any],
    contexts: list[dict[str, Any]],
    ledger: CostLedger,
    scheduler: GeminiScheduler,
) -> str:
    o200k = O200k()
    cache = CallCache(GEN_CACHE)
    client = GeminiClient(cache=SQLiteGeminiCache(STATE / "unused_judge_for_generation.sqlite"), timeout=90)
    gen_cfg = config["generation"]
    pricing = {
        "input_per_m_usd": 0.25,
        "output_per_m_usd": 1.50,
    }
    done = completed_keys(GEN_OUTPUT)
    expected_keys = {f"{row['arm_id']}:{row['item_id']}" for row in contexts}
    deferred_keys = deferred_pending_keys()

    def process_row(row: dict[str, Any], retry: bool = False) -> dict[str, Any] | None:
        arm_id = row["arm_id"]
        item_id = row["item_id"]
        key = f"{arm_id}:{item_id}"
        if key in done:
            return None
        prompt = build_prompt(arm_id, row["question"], row["context_sent"])
        prompt_hash = sha256_text(prompt)
        hit = cache.get(gen_cfg["model"], prompt_hash)
        prompt_tokens_est = hit["prompt_tokens_est"] if hit else max(1, int(o200k.count(prompt) * 1.5) + 64)
        meta = {
            "stage": "stage0",
            "kind": "generation",
            "arm_id": arm_id,
            "item_id": item_id,
            "qualified_row_id": key,
            "model": gen_cfg["model"],
            "prompt_sha256": prompt_hash,
            "cached_probe": hit is not None,
        }

        def generate() -> Any:
            if hit is not None:
                response = hit["response"]
                return type(
                    "CachedGeneration",
                    (),
                    {
                        "text": response["text"],
                        "raw": response["raw"],
                        "usage": parse_usage(response["raw"]),
                        "cached": True,
                    },
                )()
            spec = GeminiCallSpec(
                model=gen_cfg["model"],
                prompt=prompt,
                temperature=float(gen_cfg["temperature"]),
                seed=int(gen_cfg["api_seed"]),
                max_output_tokens=int(gen_cfg["max_output_tokens"]),
                thinking_budget=int(gen_cfg["thinking_budget"]),
            )
            result = client.generate(spec, use_cache=False)
            cache.put(
                gen_cfg["model"],
                prompt_hash,
                {
                    "text": result.text,
                    "raw": result.raw,
                    "model_returned": result.raw.get("modelVersion") or result.raw.get("model"),
                },
                result.usage,
                prompt_tokens_est,
            )
            return result

        try:
            result = call_once(
                generate,
                meta,
                prompt_cap(prompt, o200k, pricing, int(gen_cfg["max_output_tokens"])),
                ledger,
                pricing,
                scheduler,
            )
        except DeferRow as exc:
            append_jsonl(
                DEFERRED_PATH,
                {
                    "stage": "stage0",
                    "kind": "generation",
                    "arm_id": arm_id,
                    "item_id": item_id,
                    "qualified_row_id": key,
                    "info": exc.info,
                    "retry_attempt": retry,
                    "at_utc": utc_now(),
                },
            )
            write_state("stage0_generation_deferred", deferred=key)
            return None
        output = {
            "stage": "stage0",
            "item_id": item_id,
            "arm_id": arm_id,
            "category": row["category"],
            "unanswerable_type": row["unanswerable_type"],
            "question": row["question"],
            "gold_answer": row["gold_answer"],
            "context_sent": row["context_sent"],
            "context_sha256": row["context_sha256"],
            "prompt": prompt,
            "prompt_sha256": prompt_hash,
            "text": result.text,
            "parse_ok": bool(result.text.strip()),
            "raw": result.raw,
            "model_returned": result.raw.get("modelVersion") or result.raw.get("model"),
            "usage": {
                "input_tokens": int(result.usage.input_tokens or 0),
                "output_tokens": int(result.usage.output_tokens or 0),
                "thinking_tokens": int(result.usage.thinking_tokens or 0),
                "total_tokens": int(result.usage.total_tokens or 0),
            },
            "cached": bool(result.cached),
            "prompt_tokens_est": prompt_tokens_est,
            "created_at_utc": utc_now(),
        }
        append_jsonl(GEN_OUTPUT, output)
        done.add(key)
        if key in deferred_keys:
            mark_deferred_resolved("generation", key)
        return output

    pending = [row for row in contexts if f"{row['arm_id']}:{row['item_id']}" not in done]
    deferred_rows: list[dict[str, Any]] = []
    for batch in batched(pending, CANARY_BATCH_SIZE):
        outputs = [output for row in batch if (output := process_row(row)) is not None]
        if len(outputs) < len(batch):
            deferred_rows.extend(
                row for row in batch if f"{row['arm_id']}:{row['item_id']}" not in done
            )
        validation = validate_generation_batch(outputs)
        write_state(
            "stage0_generation_batch_complete",
            batch_size=len(batch),
            validation=validation,
            completed_active=len(done & expected_keys),
            deferred_rows=len(unresolved_deferred()),
        )
        if not validation["ok"]:
            raise StopRun({"kind": "generation_batch_validation_failed", "validation": validation})

    for batch in batched(deferred_rows, CANARY_BATCH_SIZE):
        outputs = [output for row in batch if (output := process_row(row, retry=True)) is not None]
        validation = validate_generation_batch(outputs)
        write_state(
            "stage0_generation_deferred_retry_complete",
            batch_size=len(batch),
            validation=validation,
            completed_active=len(done & expected_keys),
            deferred_rows=len(unresolved_deferred()),
        )
        if not validation["ok"]:
            raise StopRun({"kind": "generation_batch_validation_failed", "validation": validation})
    return "complete"


def judge_leak_check(template: str, prompt: str, config: dict[str, Any]) -> dict[str, Any]:
    arm_ids_all = arm_ids(config)
    display_names = [str(arm["display_name"]) for arm in config["arms"]]
    names = [name for name in arm_ids_all + display_names if name and name in prompt]
    forbidden = [token for token in FORBIDDEN_JUDGE_TOKENS if token in prompt]
    fields = {token: token in template for token in JUDGE_FIELD_TOKENS}
    return {
        "config_names_found": sorted(set(names)),
        "forbidden_score_or_label_fields_found": forbidden,
        "required_fields_in_template": fields,
        "ok": not names and not forbidden and all(fields.values()),
    }


def parse_judge(text: str) -> tuple[dict[str, str], str]:
    try:
        parsed = parse_json_text(text)
        if not isinstance(parsed, dict):
            raise ValueError("judge output is not a JSON object")
        for key, allowed in JUDGE_EXPECTED.items():
            if parsed.get(key) not in allowed:
                raise ValueError(f"invalid {key}={parsed.get(key)!r}")
        if not isinstance(parsed.get("reason"), str) or not parsed["reason"].strip():
            raise ValueError("missing reason")
        return {key: str(parsed[key]) for key in (*JUDGE_EXPECTED, "reason")}, ""
    except Exception as exc:
        return {key: "" for key in (*JUDGE_EXPECTED, "reason")}, sanitize(str(exc))[:300]


def run_judge(config: dict[str, Any], ledger: CostLedger, scheduler: GeminiScheduler) -> str:
    judge_dir = ROOT / "results" / "judge_validation" / "model_judge_v1"
    judge_cfg = read_json(judge_dir / "judge_config.json")
    template = (judge_dir / "judge_prompt_FROZEN.md").read_text(encoding="utf-8")
    template_hash = sha256_text(template)
    if template_hash != config["judge"]["prompt_sha256"]:
        raise StopRun({"kind": "judge_prompt_hash_mismatch", "actual": template_hash})
    o200k = O200k()
    cache = SQLiteGeminiCache(JUDGE_CACHE)
    client = GeminiClient(cache=cache, timeout=90)
    pricing = judge_cfg["pricing"]
    done = completed_keys(JUDGE_OUTPUT)
    deferred_keys = deferred_pending_keys()
    active = set(arm_ids(config))
    generation_rows = [row for row in read_jsonl(GEN_OUTPUT) if row.get("arm_id") in active]
    expected_keys = {f"{row['arm_id']}:{row['item_id']}" for row in generation_rows}

    def process_row(row: dict[str, Any], retry: bool = False) -> dict[str, Any] | None:
        qualified = f"{row['arm_id']}:{row['item_id']}"
        if qualified in done:
            return None
        prompt = template.format(
            question=row["question"],
            gold_answer=row["gold_answer"],
            context=row["context_sent"] or "NO CONTEXT",
            model_answer=row["text"],
        )
        audit = judge_leak_check(template, prompt, config)
        if not audit["ok"]:
            raise StopRun({"kind": "judge_input_leak", "qualified_row_id": qualified, "audit": audit})
        spec = GeminiCallSpec(
            model=judge_cfg["model_accepted"],
            prompt=prompt,
            temperature=float(judge_cfg["temperature"]),
            seed=int(judge_cfg["api_seed"]),
            max_output_tokens=int(judge_cfg["max_output_tokens"]),
            response_schema=judge_cfg["response_schema"],
            thinking_budget=judge_cfg["thinking_budget"],
        )
        cache_hit = cache.get(spec.cache_key())
        meta = {
            "stage": "stage0",
            "kind": "judge",
            "arm_id": row["arm_id"],
            "item_id": row["item_id"],
            "qualified_row_id": qualified,
            "model": judge_cfg["model_accepted"],
            "prompt_sha256": sha256_text(prompt),
            "cached_probe": cache_hit is not None,
        }
        try:
            result = call_once(
                lambda: client.generate(spec, use_cache=True),
                meta,
                prompt_cap(prompt, o200k, pricing, int(judge_cfg["max_output_tokens"])),
                ledger,
                pricing,
                scheduler,
            )
        except DeferRow as exc:
            append_jsonl(
                DEFERRED_PATH,
                {
                    "stage": "stage0",
                    "kind": "judge",
                    "arm_id": row["arm_id"],
                    "item_id": row["item_id"],
                    "qualified_row_id": qualified,
                    "info": exc.info,
                    "retry_attempt": retry,
                    "at_utc": utc_now(),
                },
            )
            write_state("stage0_judge_deferred", deferred=qualified)
            return None
        labels, parse_error = parse_judge(result.text)
        output = {
            "stage": "stage0",
            "item_id": row["item_id"],
            "arm_id": row["arm_id"],
            "category": row["category"],
            "unanswerable_type": row["unanswerable_type"],
            "question": row["question"],
            "gold_answer": row["gold_answer"],
            "context_sent": row["context_sent"],
            "model_answer": row["text"],
            "prompt": prompt,
            "prompt_sha256": sha256_text(prompt),
            "judge_prompt_sha256": template_hash,
            "judge_input_audit": audit,
            **labels,
            "parse_ok": not parse_error,
            "parse_error": parse_error,
            "raw": result.raw,
            "model_returned": result.raw.get("modelVersion") or result.raw.get("model"),
            "usage": {
                "input_tokens": int(result.usage.input_tokens or 0),
                "output_tokens": int(result.usage.output_tokens or 0),
                "thinking_tokens": int(result.usage.thinking_tokens or 0),
                "total_tokens": int(result.usage.total_tokens or 0),
            },
            "cached": bool(result.cached),
            "created_at_utc": utc_now(),
        }
        append_jsonl(JUDGE_OUTPUT, output)
        done.add(qualified)
        if qualified in deferred_keys:
            mark_deferred_resolved("judge", qualified)
        return output

    pending = [row for row in generation_rows if f"{row['arm_id']}:{row['item_id']}" not in done]
    deferred_rows: list[dict[str, Any]] = []
    for batch in batched(pending, CANARY_BATCH_SIZE):
        outputs = [output for row in batch if (output := process_row(row)) is not None]
        if len(outputs) < len(batch):
            deferred_rows.extend(
                row for row in batch if f"{row['arm_id']}:{row['item_id']}" not in done
            )
        validation = validate_judge_batch(outputs)
        write_state(
            "stage0_judge_batch_complete",
            batch_size=len(batch),
            validation=validation,
            completed_active=len(done & expected_keys),
            deferred_rows=len(unresolved_deferred()),
        )
        if not validation["ok"]:
            raise StopRun({"kind": "judge_batch_validation_failed", "validation": validation})

    for batch in batched(deferred_rows, CANARY_BATCH_SIZE):
        outputs = [output for row in batch if (output := process_row(row, retry=True)) is not None]
        validation = validate_judge_batch(outputs)
        write_state(
            "stage0_judge_deferred_retry_complete",
            batch_size=len(batch),
            validation=validation,
            completed_active=len(done & expected_keys),
            deferred_rows=len(unresolved_deferred()),
        )
        if not validation["ok"]:
            raise StopRun({"kind": "judge_batch_validation_failed", "validation": validation})
    return "complete"


def summarize_calls() -> dict[str, Any]:
    entries = read_jsonl(CALL_LOG)
    statuses = Counter(str(entry.get("http_status")) for entry in entries)
    by_day: dict[str, Counter[str]] = defaultdict(Counter)
    for entry in entries:
        day = str(entry.get("date"))
        by_day[day][str(entry.get("http_status"))] += 1
    return {
        "call_log_entries": len(entries),
        "http_status_counts": dict(sorted(statuses.items())),
        "requests_by_day": {
            day: {
                "total": sum(counts.values()),
                "fresh": sum(
                    1
                    for entry in entries
                    if entry.get("date") == day and entry.get("fresh") is True
                ),
                "cached": sum(
                    1
                    for entry in entries
                    if entry.get("date") == day and entry.get("cached") is True
                ),
                "status_counts": dict(sorted(counts.items())),
            }
            for day, counts in sorted(by_day.items())
        },
        "max_requests_today": max(
            [int(entry.get("requests_today", 0)) for entry in entries], default=0
        ),
        "errors": [
            {
                "date": entry.get("date"),
                "kind": entry.get("kind"),
                "http_status": entry.get("http_status"),
                "qualified_row_id": entry.get("qualified_row_id"),
                "error": entry.get("error"),
            }
            for entry in entries
            if entry.get("error")
        ],
    }


def abstention_rates(config: dict[str, Any]) -> dict[str, Any]:
    sentinel = {arm: ("DONT_KNOW" if arm == "C0" else "INSUFFICIENT_EVIDENCE") for arm in arm_ids(config)}
    rows = read_jsonl(GEN_OUTPUT)
    result: dict[str, Any] = {}
    for arm in arm_ids(config):
        arm_rows = [row for row in rows if row.get("arm_id") == arm]
        abstained = [
            row for row in arm_rows
            if normalize_answer(row.get("text", "")) == normalize_answer(sentinel[arm])
        ]
        answerable = [row for row in arm_rows if row.get("category") == "answerable"]
        unanswerable = [row for row in arm_rows if row.get("category") != "answerable"]
        removal = [row for row in arm_rows if row.get("unanswerable_type") == "removed_evidence"]
        natural = [row for row in arm_rows if row.get("unanswerable_type") == "hand_written_naturally_unanswerable"]

        def rate(source: list[dict[str, Any]]) -> dict[str, Any]:
            k = sum(
                1 for row in source
                if normalize_answer(row.get("text", "")) == normalize_answer(sentinel[arm])
            )
            n = len(source)
            return {"k": k, "n": n, "rate": round(k / n, 6) if n else None}

        result[arm] = {
            "sentinel": sentinel[arm],
            "all": rate(arm_rows),
            "answerable": rate(answerable),
            "unanswerable_all": rate(unanswerable),
            "removed_evidence": rate(removal),
            "hand_written_naturally_unanswerable": rate(natural),
        }
    return result


def make_report(config: dict[str, Any], status: str, stop_info: dict[str, Any] | None) -> dict[str, Any]:
    calls = summarize_calls()
    active_ids = arm_ids(config)
    active_set = set(active_ids)
    expected_rows = 25 * len(active_ids)
    gen_rows = [row for row in read_jsonl(GEN_OUTPUT) if row.get("arm_id") in active_set]
    judge_rows = [row for row in read_jsonl(JUDGE_OUTPUT) if row.get("arm_id") in active_set]
    deferred = [row for row in unresolved_deferred() if row.get("arm_id") in active_set]
    out_of_scope_archive = read_jsonl(OUT_OF_SCOPE_ARCHIVE)
    judge_audits = [row.get("judge_input_audit", {}) for row in judge_rows]
    pt_tz = ZoneInfo(config["network_policy"]["daily_quota_reset_timezone"])
    pt_day = datetime.now(pt_tz).strftime("%Y-%m-%d")
    pt_entries = [
        entry for entry in read_jsonl(CALL_LOG)
        if str(entry.get("quota_date_pt") or entry.get("date")) == pt_day
    ]
    pt_caps = {
        str(model): int(cap)
        for model, cap in config["network_policy"]["per_model_daily_caps_pt"].items()
    }
    pt_fresh_by_model = {
        model: sum(
            1
            for entry in pt_entries
            if entry.get("fresh") is True and entry.get("model") == model
        )
        for model in pt_caps
    }
    expected_calls = expected_rows * 2
    expected_cost = float(config["budget_totals"]["estimated_paid_usd"]) * 25 / 275
    ledger = CostLedger(2.0)
    exposure = api_key_exposure_check()
    scheduler_state_path = STATE / "api_scheduler_state.json"
    scheduler_snapshot = read_json(scheduler_state_path) if scheduler_state_path.exists() else {}
    return {
        "stage": "stage0",
        "status": status,
        "generated_at_utc": utc_now(),
        "active_scope": active_ids,
        "api_scheduler_state": scheduler_snapshot,
        "billing_state": "FREE",
        "billing_evidence": {
            "free_tier_only": config["billing"]["free_tier_only"],
            "billing_changes_enabled": config["billing"]["billing_changes_enabled"],
            "paid_route_enabled": config["billing"]["paid_route_enabled"],
            "usd_hard_cap": config["billing"]["usd_hard_cap"],
        },
        "api_key_printed": False,
        "api_key_exposure_check": exposure,
        "calls": {
            "planned_total": expected_calls,
            "planned_generation": expected_rows,
            "planned_judge": expected_rows,
            "completed_generation": len(gen_rows),
            "completed_judge": len(judge_rows),
            "fresh_total": ledger.fresh,
            "cached_total": ledger.cached,
        },
        "cost": {
            "conservative_paid_estimate_usd_for_25_items": round(expected_cost, 8),
            "conservative_paid_actual_usd": round(ledger.cost, 8),
            "under_estimate": ledger.cost <= expected_cost,
            "hard_cap_usd": 2.0,
        },
        "http_and_requests": calls,
        "requests_pt_day": {
            "quota_date_pt": pt_day,
            "total": len(pt_entries),
            "fresh_by_model": pt_fresh_by_model,
            "caps_by_model": pt_caps,
            "remaining_by_model": {
                model: max(0, cap - pt_fresh_by_model.get(model, 0))
                for model, cap in pt_caps.items()
            },
        },
        "out_of_scope_aborted_arms": {
            "file": str(OUT_OF_SCOPE_ARCHIVE.relative_to(ROOT)),
            "archived_rows": len(out_of_scope_archive),
            "excluded_from_canary_and_final_tables": True,
        },
        "parse_failures": {
            "generation_empty_text": sum(1 for row in gen_rows if not row.get("parse_ok", True)),
            "judge_invalid_schema": sum(1 for row in judge_rows if not row.get("parse_ok", True)),
        },
        "cache_hits": {
            "generation": sum(1 for row in gen_rows if row.get("cached") is True),
            "judge": sum(1 for row in judge_rows if row.get("cached") is True),
        },
        "abstention_rates_per_arm": abstention_rates(config),
        "judge_input_confirmation": {
            "judge_prompt_sha256": config["judge"]["prompt_sha256"],
            "rows_checked": len(judge_rows),
            "rows_ok": sum(1 for audit in judge_audits if audit.get("ok") is True),
            "config_names_found": sorted(
                {name for audit in judge_audits for name in audit.get("config_names_found", [])}
            ),
            "forbidden_score_or_label_fields_found": sorted(
                {name for audit in judge_audits for name in audit.get("forbidden_score_or_label_fields_found", [])}
            ),
            "rendered_fields_are_question_gold_context_model_answer_only": True,
        },
        "deferred_rows": deferred,
        "tests": read_json(FINAL_RUN / "tests_report.json") if (FINAL_RUN / "tests_report.json").exists() else {"status": "not_run"},
        "stop_info": stop_info,
        "remaining": {
            "generation": expected_rows - len(gen_rows),
            "judge": expected_rows - len(judge_rows),
            "deferred_rows": len(deferred),
        },
        "resume_command": RESUME_COMMAND,
    }


def render_report(report: dict[str, Any]) -> str:
    lines = [
        "# Stage 0 report",
        "",
        f"status: **{report['status']}**",
        f"billing: **{report['billing_state']}**",
        "",
        "## Calls and cost",
        "",
        f"- planned calls: {report['calls']['planned_total']} ({report['calls']['planned_generation']} generation + {report['calls']['planned_judge']} judge)",
        f"- completed: {report['calls']['completed_generation']} generation, {report['calls']['completed_judge']} judge",
        f"- fresh calls: {report['calls']['fresh_total']}; cache hits: {sum(report['cache_hits'].values())}",
        f"- conservative paid actual: ${report['cost']['conservative_paid_actual_usd']:.6f}",
        f"- 25-item estimate: ${report['cost']['conservative_paid_estimate_usd_for_25_items']:.6f}",
        "",
        "## HTTP and requests/day",
        "",
        f"- HTTP status counts: `{json.dumps(report['http_and_requests']['http_status_counts'], sort_keys=True)}`",
        f"- requests/day: `{json.dumps(report['http_and_requests']['requests_by_day'], sort_keys=True)}`",
        f"- PT day {report['requests_pt_day']['quota_date_pt']}: {report['requests_pt_day']['fresh']}/{report['requests_pt_day']['cap']} fresh, {report['requests_pt_day']['remaining']} remaining",
        f"- archived out-of-scope aborted rows: {report['out_of_scope_aborted_arms']['archived_rows']}",
        "",
        "## Parse failures",
        "",
        f"- generation empty text: {report['parse_failures']['generation_empty_text']}",
        f"- judge invalid schema: {report['parse_failures']['judge_invalid_schema']}",
        "",
        "## Abstention rates by arm",
        "",
        "| arm | sentinel | all | answerable | unanswerable | removed | natural |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for arm, values in report["abstention_rates_per_arm"].items():
        def fmt(key: str) -> str:
            value = values[key]["rate"]
            return "-" if value is None else f"{value:.3f} ({values[key]['k']}/{values[key]['n']})"

        lines.append(
            f"| {arm} | {values['sentinel']} | {fmt('all')} | {fmt('answerable')} | "
            f"{fmt('unanswerable_all')} | {fmt('removed_evidence')} | {fmt('hand_written_naturally_unanswerable')} |"
        )
    lines.extend(
        [
            "",
            "## Judge input confirmation",
            "",
            f"- rows checked: {report['judge_input_confirmation']['rows_checked']}",
            f"- rows ok: {report['judge_input_confirmation']['rows_ok']}",
            f"- config names found: {report['judge_input_confirmation']['config_names_found']}",
            f"- score/label fields found: {report['judge_input_confirmation']['forbidden_score_or_label_fields_found']}",
            "- fields: question, gold_answer, context, model_answer only",
            "",
            "## Remaining",
            "",
            f"- generation: {report['remaining']['generation']}",
            f"- judge: {report['remaining']['judge']}",
            f"- deferred rows: {report['remaining']['deferred_rows']}",
            f"- resume: `{report['resume_command']}`",
            "",
        ]
    )
    if report["stop_info"]:
        lines.extend(["## Stop info", "", f"`{json.dumps(report['stop_info'], ensure_ascii=False, sort_keys=True)}`", ""])
    return "\n".join(lines)


def emit_report(config: dict[str, Any], status: str, stop_info: dict[str, Any] | None) -> dict[str, Any]:
    if stop_info is not None:
        write_state("stopped", stop_info=stop_info)
    elif status == "complete":
        write_state("stage0_complete")
    report = make_report(config, status, stop_info)
    write_json(REPORT_JSON, report)
    REPORT_MD.write_text(render_report(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def stage0() -> None:
    config = load_config()
    active_ids = arm_ids(config)
    expected_rows = 25 * len(active_ids)
    FINAL_RUN.mkdir(parents=True, exist_ok=True)
    STATE.mkdir(parents=True, exist_ok=True)
    HASH_DIR.mkdir(parents=True, exist_ok=True)
    stop_info: dict[str, Any] | None = None
    status = "stopped_before_judge"
    try:
        if not BASELINE_PATH.exists():
            seed_baseline()
        manifest = read_json(MANIFEST_PATH)
        verify_hashes("stage0_setup_before", manifest)
        verify_prompt_templates()
        exposure = api_key_exposure_check()
        if not exposure["ok"]:
            raise StopRun({"kind": "api_key_exposure", "paths": exposure["paths"]})
        if not CANARY_PATH.exists() or not CONTEXTS_PATH.exists():
            contexts = prepare_inputs(config)
        else:
            contexts = read_jsonl(CONTEXTS_PATH)
        active_contexts = select_active_contexts(contexts, config)
        canary_ids = [row["item_id"] for row in read_json(CANARY_PATH)]
        expected_order = [item_id for item_id in canary_ids for _ in active_ids]
        if [row["item_id"] for row in active_contexts] != expected_order:
            raise StopRun({"kind": "context_order_mismatch"})
        if len(active_contexts) != expected_rows:
            raise StopRun({"kind": "context_count_mismatch", "count": len(active_contexts)})
        verify_hashes("stage0_generation_before", manifest)
        write_state("stage0_generation_starting")
        ledger = CostLedger(float(config["billing"]["usd_hard_cap"]))
        scheduler = GeminiScheduler(
            SchedulerConfig.from_network_policy(config["network_policy"]),
            STATE / "api_scheduler_state.json",
            CALL_LOG,
        )
        generation_status = "complete"
        try:
            generation_status = run_generation(config, active_contexts, ledger, scheduler)
        except StopRun as exc:
            stop_info = exc.info
            generation_status = "stopped"
        verify_hashes("stage0_generation_after", manifest)
        expected_keys = {f"{arm}:{item}" for arm in active_ids for item in canary_ids}
        generation_completed = len(completed_keys(GEN_OUTPUT) & expected_keys)
        if stop_info is not None or generation_status != "complete" or generation_completed != expected_rows:
            stop_info = stop_info or {
                "kind": "incomplete_generation",
                "generation_status": generation_status,
                "completed": generation_completed,
                "expected": expected_rows,
            }
            status = "stopped_before_judge"
        else:
            verify_hashes("stage0_judge_before", manifest)
            write_state("stage0_judge_starting")
            judge_status = "complete"
            try:
                judge_status = run_judge(config, ledger, scheduler)
            except StopRun as exc:
                stop_info = exc.info
                judge_status = "stopped"
            verify_hashes("stage0_judge_after", manifest)
            judge_completed = len(completed_keys(JUDGE_OUTPUT) & expected_keys)
            if stop_info is not None or judge_status != "complete" or judge_completed != expected_rows:
                stop_info = stop_info or {
                    "kind": "incomplete_judge",
                    "judge_status": judge_status,
                    "completed": judge_completed,
                    "expected": expected_rows,
                }
                status = "stopped"
            else:
                status = "complete"
    except StopRun as exc:
        stop_info = exc.info
        active_keys = {f"{arm}:{item}" for arm in active_ids for item in read_json(CANARY_PATH)}
        status = "stopped_before_judge" if len(completed_keys(GEN_OUTPUT) & active_keys) != expected_rows else "stopped"
    report = emit_report(config, status, stop_info)
    if status != "complete":
        print(f"[stop] resume with: {RESUME_COMMAND}")
        raise SystemExit(2)
    print("[stage0] complete; WAITING FOR GO-AHEAD")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("stage0",))
    args = parser.parse_args()
    stage0()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
