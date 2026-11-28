from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

RUN_DIR = Path(__file__).resolve().parent
ROOT = RUN_DIR.parents[1]
sys.path.insert(0, str(RUN_DIR))

import run_final as rf

FINAL_RUN = ROOT / "results" / "final_run"
STATE = FINAL_RUN / "state"
CANARY_PATH = STATE / "stage0_items.json"
CANARY_CONTEXT_PATH = STATE / "stage0_contexts.jsonl"
STAGE1_CONTEXT_PATH = STATE / "stage1_contexts.jsonl"
STAGE1_STATE_PATH = STATE / "stage1_state.json"
STAGE1_LEDGER_PATH = STATE / "stage1_cost_ledger.json"
STAGE1_GEN_PATH = FINAL_RUN / "stage1_generations.jsonl"
STAGE1_JUDGE_PATH = FINAL_RUN / "stage1_judgments.jsonl"
STAGE1_DEFERRED_PATH = FINAL_RUN / "stage1_deferred.jsonl"
STAGE1_BATCH_LOG_PATH = FINAL_RUN / "stage1_batch_log.jsonl"
DAILY_STATUS_PATH = FINAL_RUN / "daily_status.md"
RESUME_COMMAND = "bangla-rag/.venv/bin/python results/final_run/run_stage1.py stage1"
ITEM_BATCH_SIZE = 25


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_stage1_config() -> dict[str, Any]:
    config = rf.read_json(rf.CONFIG_PATH)
    billing = config["billing"]
    if billing["free_tier_only"] is not True:
        raise SystemExit("[stop] free_tier_only is disabled")
    if billing["billing_changes_enabled"] is not False:
        raise SystemExit("[stop] billing changes are enabled")
    if billing["paid_route_enabled"] is not False:
        raise SystemExit("[stop] paid route is enabled")
    if float(billing["usd_hard_cap"]) != 2.0:
        raise SystemExit("[stop] hard cap is not $2.00")
    if [arm["arm_id"] for arm in config["arms"]] != list(rf.ACTIVE_ARM_IDS):
        raise SystemExit("[stop] active arm set is not the approved Option B scope")
    network = config["network_policy"]
    caps = network.get("per_model_daily_caps_pt", {})
    expected_models = {config["generation"]["model"], config["judge"]["model"]}
    if set(caps) != expected_models:
        raise SystemExit("[stop] per-model daily caps do not match frozen models")
    if any(int(cap) <= 0 or int(cap) > 480 for cap in caps.values()):
        raise SystemExit("[stop] per-model daily cap is outside the approved range")
    if network.get("default_daily_cap_model") not in expected_models:
        raise SystemExit("[stop] default daily cap model is not a frozen model")
    if network["max_requests_per_60s"] != 10:
        raise SystemExit("[stop] rolling-window setting changed")
    if network["rolling_window_seconds"] != 60:
        raise SystemExit("[stop] rolling-window duration changed")
    if network["max_concurrent_requests"] != 1:
        raise SystemExit("[stop] concurrency setting changed")
    if network["wait_between_requests_seconds"] != 6.0:
        raise SystemExit("[stop] inter-request delay changed")
    if network["circuit_breaker_503_threshold"] != 8:
        raise SystemExit("[stop] breaker threshold changed")
    if network["circuit_breaker_pause_seconds"] != 600:
        raise SystemExit("[stop] breaker pause changed")
    if network["daily_quota_reset_timezone"] != "America/Los_Angeles":
        raise SystemExit("[stop] daily reset timezone changed")
    return config


def pt_day(config: dict[str, Any]) -> str:
    zone = ZoneInfo(config["network_policy"]["daily_quota_reset_timezone"])
    return datetime.now(zone).strftime("%Y-%m-%d")


def pt_entries(day: str) -> list[dict[str, Any]]:
    return [
        row
        for row in rf.read_jsonl(rf.CALL_LOG)
        if str(row.get("quota_date_pt") or row.get("date")) == day
    ]


def requests_today(day: str, model: str | None = None) -> int:
    return sum(
        1
        for row in pt_entries(day)
        if row.get("fresh") is True and (model is None or row.get("model") == model)
    )


def successful_requests_today(day: str, model: str | None = None) -> int:
    return sum(
        1
        for row in pt_entries(day)
        if row.get("http_status") == 200
        and (model is None or row.get("model") == model)
    )


def requests_by_model_today(day: str, config: dict[str, Any]) -> dict[str, int]:
    return {
        model: requests_today(day, model)
        for model in config["network_policy"]["per_model_daily_caps_pt"]
    }


def configure_run_final_paths() -> None:
    rf.GEN_OUTPUT = STAGE1_GEN_PATH
    rf.JUDGE_OUTPUT = STAGE1_JUDGE_PATH
    rf.DEFERRED_PATH = STAGE1_DEFERRED_PATH
    rf.RUN_STATE = STAGE1_STATE_PATH
    rf.COST_LEDGER = STAGE1_LEDGER_PATH
    rf.MAX_503_ATTEMPTS = 1


def seed_stage1_ledger() -> None:
    if STAGE1_LEDGER_PATH.exists():
        return
    source = STATE / "cost_ledger.json"
    payload = rf.read_json(source) if source.exists() else {}
    rf.write_json(
        STAGE1_LEDGER_PATH,
        {
            "cost_usd": float(payload.get("cost_usd", 0.0)),
            "fresh_calls": int(payload.get("fresh_calls", 0)),
            "cached_calls": int(payload.get("cached_calls", 0)),
            "events": list(payload.get("events", [])),
        },
    )


def stage1_state(config: dict[str, Any]) -> dict[str, Any]:
    if STAGE1_STATE_PATH.exists():
        return rf.read_json(STAGE1_STATE_PATH)
    return {
        "stage": "stage1",
        "status": "not_started",
        "seed": int(config["split"]["seed"]),
        "item_batch_size": ITEM_BATCH_SIZE,
        "processed_batches": [],
        "updated_at_utc": utc_now(),
    }


def save_state(status: str, **extra: Any) -> dict[str, Any]:
    payload = stage1_state(load_stage1_config())
    payload.update(extra)
    payload["status"] = status
    payload["updated_at_utc"] = utc_now()
    rf.write_json(STAGE1_STATE_PATH, payload)
    return payload


def canary_ids() -> list[str]:
    return [str(row["item_id"]) for row in rf.read_json(CANARY_PATH)]


def remaining_items(config: dict[str, Any]) -> list[dict[str, Any]]:
    source = rf.load_source_rows()
    split_ids = rf.read_json(rf.TEST_SPLIT)
    if len(split_ids) != 275:
        raise SystemExit("[stop] frozen test split is not 275 items")
    canary = set(canary_ids())
    if len(canary) != 25:
        raise SystemExit("[stop] frozen canary is not 25 items")
    rows = []
    for item_id in split_ids:
        if item_id in canary:
            continue
        source_row = source[item_id]
        rows.append(
            {
                "item_id": item_id,
                "category": source_row["category"],
                "unanswerable_type": rf.unanswerable_type(source_row),
            }
        )
    if len(rows) != 250:
        raise SystemExit(f"[stop] remaining test items are {len(rows)}, expected 250")
    return rows


def ensure_contexts(config: dict[str, Any]) -> list[dict[str, Any]]:
    if STAGE1_CONTEXT_PATH.exists():
        rows = rf.read_jsonl(STAGE1_CONTEXT_PATH)
    else:
        rows = rf.build_contexts(remaining_items(config), config)
        for row in rows:
            row["stage"] = "stage1"
        STAGE1_CONTEXT_PATH.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
    active = set(rf.arm_ids(config))
    rows = [row for row in rows if row.get("arm_id") in active]
    expected_ids = [row["item_id"] for row in remaining_items(config)]
    if [row["item_id"] for row in rows if row["arm_id"] == active_arm(config)] != expected_ids:
        raise SystemExit("[stop] stage1 context order mismatch")
    if len(rows) != 250 * len(active):
        raise SystemExit(f"[stop] stage1 context count is {len(rows)}, expected 1000")
    return rows


def active_arm(config: dict[str, Any]) -> str:
    return rf.arm_ids(config)[0]


def item_batches(config: dict[str, Any]) -> list[list[str]]:
    ids = [row["item_id"] for row in remaining_items(config)]
    return [ids[index:index + ITEM_BATCH_SIZE] for index in range(0, len(ids), ITEM_BATCH_SIZE)]


def stage1_deferred_rows() -> list[dict[str, Any]]:
    latest: dict[tuple[Any, Any], dict[str, Any]] = {}
    for row in rf.read_jsonl(STAGE1_DEFERRED_PATH):
        latest[(row.get("kind"), row.get("qualified_row_id"))] = row
    return list(latest.values())


def stage1_unresolved(kind: str | None = None) -> list[dict[str, Any]]:
    return [
        row
        for row in stage1_deferred_rows()
        if row.get("status") != "resolved" and (kind is None or row.get("kind") == kind)
    ]


def stage1_pending(kind: str | None = None) -> list[dict[str, Any]]:
    return [
        row
        for row in stage1_deferred_rows()
        if row.get("status") == "pending" and (kind is None or row.get("kind") == kind)
    ]


def mark_stage1_deferred_resolved(kind: str, key: str) -> None:
    rf.append_jsonl(
        STAGE1_DEFERRED_PATH,
        {
            "stage": "stage1",
            "kind": kind,
            "qualified_row_id": key,
            "status": "resolved",
            "at_utc": utc_now(),
        },
    )


def append_deferred(
    kind: str,
    batch_id: str,
    row: dict[str, Any],
    info: dict[str, Any],
    terminal: bool = False,
) -> None:
    key = f"{row['arm_id']}:{row['item_id']}"
    if not terminal:
        existing = {
            (entry.get("kind"), entry.get("qualified_row_id"))
            for entry in stage1_unresolved()
        }
        if (kind, key) in existing:
            return
    rf.append_jsonl(
        STAGE1_DEFERRED_PATH,
        {
            "stage": "stage1",
            "stage1_batch_id": batch_id,
            "kind": kind,
            "arm_id": row["arm_id"],
            "item_id": row["item_id"],
            "qualified_row_id": key,
            "info": info,
            "attempts": 2 if terminal else 1,
            "status": "exhausted" if terminal else "pending",
            "at_utc": utc_now(),
        },
    )


def rows_by_key(path: Path) -> dict[str, dict[str, Any]]:
    return {
        f"{row['arm_id']}:{row['item_id']}": row
        for row in rf.read_jsonl(path)
    }


def generation_prompt(row: dict[str, Any], gen_cfg: dict[str, Any], o200k: Any) -> tuple[str, str, int]:
    prompt = rf.build_prompt(row["arm_id"], row["question"], row["context_sent"])
    return prompt, rf.sha256_text(prompt), max(1, int(o200k.count(prompt) * 1.5) + 64)


def process_generation_rows(
    rows: list[dict[str, Any]],
    batch_id: str,
    config: dict[str, Any],
    ledger: Any,
    scheduler: Any,
    retry: bool = False,
) -> None:
    o200k = rf.O200k()
    cache = rf.CallCache(rf.GEN_CACHE)
    client = rf.GeminiClient(
        cache=rf.SQLiteGeminiCache(STATE / "unused_judge_for_generation.sqlite"),
        timeout=90,
    )
    gen_cfg = config["generation"]
    pricing = {"input_per_m_usd": 0.25, "output_per_m_usd": 1.50}
    done = rf.completed_keys(STAGE1_GEN_PATH)
    blocked_keys = {
        row.get("qualified_row_id")
        for row in stage1_unresolved("generation")
    }
    pending_keys = {
        row.get("qualified_row_id")
        for row in stage1_pending("generation")
    }
    for row in rows:
        key = f"{row['arm_id']}:{row['item_id']}"
        if key in done or (not retry and key in blocked_keys):
            continue
        prompt, prompt_hash, prompt_tokens_est = generation_prompt(row, gen_cfg, o200k)
        hit = cache.get(gen_cfg["model"], prompt_hash)
        meta = {
            "stage": "stage1",
            "stage1_batch_id": batch_id,
            "kind": "generation",
            "arm_id": row["arm_id"],
            "item_id": row["item_id"],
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
                        "usage": rf.parse_usage(response["raw"]),
                        "cached": True,
                    },
                )()
            spec = rf.GeminiCallSpec(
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
            result = rf.call_once(
                generate,
                meta,
                rf.prompt_cap(prompt, o200k, pricing, int(gen_cfg["max_output_tokens"])),
                ledger,
                pricing,
                scheduler,
            )
        except rf.DeferRow as exc:
            append_deferred("generation", batch_id, row, exc.info, terminal=retry)
            continue
        output = {
            "stage": "stage1",
            "stage1_batch_id": batch_id,
            "item_id": row["item_id"],
            "arm_id": row["arm_id"],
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
        rf.append_jsonl(STAGE1_GEN_PATH, output)
        done.add(key)
        if key in pending_keys:
            mark_stage1_deferred_resolved("generation", key)


def judge_template(config: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    judge_dir = ROOT / "results" / "judge_validation" / "model_judge_v1"
    judge_cfg = rf.read_json(judge_dir / "judge_config.json")
    template = (judge_dir / "judge_prompt_FROZEN.md").read_text(encoding="utf-8")
    if rf.sha256_text(template) != config["judge"]["prompt_sha256"]:
        raise SystemExit("[stop] judge prompt hash mismatch")
    accepted = judge_cfg.get("model_accepted") or judge_cfg.get("model_returned") or judge_cfg.get("model_requested")
    if accepted != config["judge"]["model"]:
        raise SystemExit("[stop] judge model mismatch")
    return template, judge_cfg


def process_judge_rows(
    rows: list[dict[str, Any]],
    batch_id: str,
    config: dict[str, Any],
    ledger: Any,
    scheduler: Any,
    retry: bool = False,
) -> None:
    template, judge_cfg = judge_template(config)
    o200k = rf.O200k()
    cache = rf.SQLiteGeminiCache(rf.JUDGE_CACHE)
    client = rf.GeminiClient(cache=cache, timeout=90)
    pricing = judge_cfg["pricing"]
    done = rf.completed_keys(STAGE1_JUDGE_PATH)
    blocked_keys = {
        row.get("qualified_row_id")
        for row in stage1_unresolved("judge")
    }
    pending_keys = {
        row.get("qualified_row_id")
        for row in stage1_pending("judge")
    }
    for row in rows:
        qualified = f"{row['arm_id']}:{row['item_id']}"
        if qualified in done or (not retry and qualified in blocked_keys):
            continue
        prompt = template.format(
            question=row["question"],
            gold_answer=row["gold_answer"],
            context=row["context_sent"] or "NO CONTEXT",
            model_answer=row["text"],
        )
        audit = rf.judge_leak_check(template, prompt, config)
        if not audit["ok"]:
            raise SystemExit(f"[stop] judge input audit failed for {qualified}")
        spec = rf.GeminiCallSpec(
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
            "stage": "stage1",
            "stage1_batch_id": batch_id,
            "kind": "judge",
            "arm_id": row["arm_id"],
            "item_id": row["item_id"],
            "qualified_row_id": qualified,
            "model": judge_cfg["model_accepted"],
            "prompt_sha256": rf.sha256_text(prompt),
            "cached_probe": cache_hit is not None,
        }
        try:
            result = rf.call_once(
                lambda: client.generate(spec, use_cache=True),
                meta,
                rf.prompt_cap(prompt, o200k, pricing, int(judge_cfg["max_output_tokens"])),
                ledger,
                pricing,
                scheduler,
            )
        except rf.DeferRow as exc:
            append_deferred("judge", batch_id, row, exc.info, terminal=retry)
            continue
        labels, parse_error = rf.parse_judge(result.text)
        output = {
            "stage": "stage1",
            "stage1_batch_id": batch_id,
            "item_id": row["item_id"],
            "arm_id": row["arm_id"],
            "category": row["category"],
            "unanswerable_type": row["unanswerable_type"],
            "question": row["question"],
            "gold_answer": row["gold_answer"],
            "context_sent": row["context_sent"],
            "model_answer": row["text"],
            "prompt": prompt,
            "prompt_sha256": rf.sha256_text(prompt),
            "judge_prompt_sha256": rf.sha256_text(template),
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
        rf.append_jsonl(STAGE1_JUDGE_PATH, output)
        done.add(qualified)
        if qualified in pending_keys:
            mark_stage1_deferred_resolved("judge", qualified)


def retry_deferred_for_batch(
    batch_id: str,
    contexts: list[dict[str, Any]],
    config: dict[str, Any],
    ledger: Any,
    scheduler: Any,
    kinds: set[str],
) -> None:
    pending = stage1_pending()
    batch_entries = [
        entry for entry in pending if entry.get("stage1_batch_id") == batch_id
    ]
    if not batch_entries:
        return
    context_map = {f"{row['arm_id']}:{row['item_id']}": row for row in contexts}
    if "generation" in kinds:
        gen_keys = {
            entry.get("qualified_row_id")
            for entry in batch_entries
            if entry.get("kind") == "generation"
        }
        gen_rows = [context_map[key] for key in sorted(gen_keys) if key in context_map]
        if gen_rows:
            process_generation_rows(gen_rows, batch_id, config, ledger, scheduler, retry=True)
    if "judge" in kinds:
        judge_keys = {
            entry.get("qualified_row_id")
            for entry in batch_entries
            if entry.get("kind") == "judge"
        }
        generation_map = rows_by_key(STAGE1_GEN_PATH)
        judge_rows = [generation_map[key] for key in sorted(judge_keys) if key in generation_map]
        if judge_rows:
            process_judge_rows(judge_rows, batch_id, config, ledger, scheduler, retry=True)


def retry_all_deferred(
    contexts: list[dict[str, Any]],
    config: dict[str, Any],
    ledger: Any,
    scheduler: Any,
) -> None:
    by_batch: dict[str, list[dict[str, Any]]] = {}
    for entry in stage1_pending():
        batch_id = str(entry.get("stage1_batch_id") or "")
        if not batch_id:
            continue
        by_batch.setdefault(batch_id, []).append(entry)
    context_map = {f"{row['arm_id']}:{row['item_id']}": row for row in contexts}
    for batch_id in sorted(by_batch):
        entries = by_batch[batch_id]
        gen_keys = {
            str(entry.get("qualified_row_id"))
            for entry in entries
            if entry.get("kind") == "generation"
        }
        gen_rows = [context_map[key] for key in sorted(gen_keys) if key in context_map]
        if gen_rows:
            process_generation_rows(gen_rows, batch_id, config, ledger, scheduler, retry=True)
        judge_keys = {
            str(entry.get("qualified_row_id"))
            for entry in stage1_pending()
            if entry.get("stage1_batch_id") == batch_id and entry.get("kind") == "judge"
        }
        generation_map = rows_by_key(STAGE1_GEN_PATH)
        judge_rows = [generation_map[key] for key in sorted(judge_keys) if key in generation_map]
        if judge_rows:
            process_judge_rows(judge_rows, batch_id, config, ledger, scheduler, retry=True)


def batch_validation(batch_id: str, expected_keys: set[str]) -> dict[str, Any]:
    gen_rows = [row for row in rf.read_jsonl(STAGE1_GEN_PATH) if row.get("stage1_batch_id") == batch_id]
    judge_rows = [row for row in rf.read_jsonl(STAGE1_JUDGE_PATH) if row.get("stage1_batch_id") == batch_id]
    gen_validation = rf.validate_generation_batch(gen_rows)
    judge_validation = rf.validate_judge_batch(judge_rows)
    unresolved = [
        row
        for row in stage1_unresolved()
        if row.get("stage1_batch_id") == batch_id
    ]
    generation_complete = gen_validation["rows"] == len(expected_keys) == gen_validation["unique_rows"]
    judge_complete = judge_validation["rows"] == len(expected_keys) == judge_validation["unique_rows"]
    judge_hash_ok = judge_validation["prompt_hash_ok"] == len(expected_keys)
    return {
        "batch_id": batch_id,
        "expected_rows": len(expected_keys),
        "generation_rows": len(gen_rows),
        "judge_rows": len(judge_rows),
        "generation_complete": generation_complete,
        "judge_complete": judge_complete,
        "generation_validation": gen_validation,
        "judge_validation": judge_validation,
        "judge_prompt_hash_rows_ok": judge_hash_ok,
        "unresolved_deferred_rows": len(unresolved),
        "ok": (
            gen_validation["ok"]
            and judge_validation["ok"]
            and generation_complete
            and judge_complete
            and judge_hash_ok
            and not unresolved
        ),
    }


def batch_call_stats(batch_id: str, config: dict[str, Any], ledger: Any) -> dict[str, Any]:
    entries = [
        row
        for row in rf.read_jsonl(rf.CALL_LOG)
        if row.get("stage1_batch_id") == batch_id
    ]
    statuses = Counter(str(row.get("http_status")) for row in entries)
    latencies = [float(row["latency_s"]) for row in entries if row.get("latency_s") is not None]
    return {
        "batch_id": batch_id,
        "http_status_counts": dict(sorted(statuses.items())),
        "latency_s": {
            "count": len(latencies),
            "avg": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
            "max": round(max(latencies), 3) if latencies else 0.0,
        },
        "requests_used_today_pt_by_model": requests_by_model_today(pt_day(config), config),
        "daily_cap_pt_by_model": dict(config["network_policy"]["per_model_daily_caps_pt"]),
        "cumulative_cost_usd": round(float(ledger.cost), 8),
        "under_usd_hard_cap": float(ledger.cost) <= float(ledger.cap) + 1e-12,
    }


def completed_stage1_items(config: dict[str, Any]) -> set[str]:
    gen_keys = rf.completed_keys(STAGE1_GEN_PATH)
    judge_keys = rf.completed_keys(STAGE1_JUDGE_PATH)
    complete = set()
    for item_id in [row["item_id"] for row in remaining_items(config)]:
        keys = {f"{arm}:{item_id}" for arm in rf.arm_ids(config)}
        if keys <= gen_keys and keys <= judge_keys:
            complete.add(str(item_id))
    return complete


def write_daily_status(config: dict[str, Any], ledger: Any, stop_info: dict[str, Any] | None = None) -> None:
    day = pt_day(config)
    deferred = stage1_unresolved()
    completed = completed_stage1_items(config)
    usage = requests_by_model_today(day, config)
    caps = dict(config["network_policy"]["per_model_daily_caps_pt"])
    lines = [
        "# Stage 1 daily status",
        "",
        f"- updated_at_utc: `{utc_now()}`",
        f"- pt_day: `{day}`",
        f"- items_completed_stage1: `{len(completed)}/250`",
        f"- items_completed_total_including_canary: `{len(completed) + len(canary_ids())}/275`",
        f"- deferred_rows: `{len(deferred)}`",
        f"- requests_used_today_pt_total: `{sum(usage.values())}`",
        f"- requests_used_today_pt_by_model: `{json.dumps(usage, ensure_ascii=False, sort_keys=True)}`",
        f"- daily_cap_pt_by_model: `{json.dumps(caps, ensure_ascii=False, sort_keys=True)}`",
        f"- cumulative_conservative_cost_usd: `{float(ledger.cost):.8f}`",
        f"- usd_hard_cap: `{float(ledger.cap):.2f}`",
        f"- resume_command: `{RESUME_COMMAND}`",
    ]
    if stop_info is not None:
        lines.append(f"- stop_info: `{json.dumps(stop_info, ensure_ascii=False, sort_keys=True)}`")
    DAILY_STATUS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def should_downshift_cap(stop_info: dict[str, Any] | None) -> bool:
    if not stop_info:
        return False
    try:
        status = int(stop_info.get("http_status") or 0)
    except (TypeError, ValueError):
        return False
    return stop_info.get("kind") == "daily_quota_exhausted" and status == 429


def downshift_config_for_http_429(
    config: dict[str, Any],
    day: str,
    stop_info: dict[str, Any],
) -> tuple[str, int, int] | None:
    if not should_downshift_cap(stop_info):
        return None
    model = str(stop_info.get("model") or "")
    caps = config["network_policy"]["per_model_daily_caps_pt"]
    if model not in caps:
        return None
    successful = successful_requests_today(day, model)
    if successful <= 0:
        return None
    old_cap = int(caps[model])
    new_cap = max(1, math.floor(successful * 0.9))
    caps[model] = new_cap
    budget_calls = (
        config["budget_totals"]["generation_calls"]
        if model == config["generation"]["model"]
        else config["budget_totals"]["judge_calls"]
    )
    config["budget_totals"]["per_model_daily_cap_estimate_days"][model] = math.ceil(
        int(budget_calls) / new_cap
    )
    return model, old_cap, new_cap


def downshift_cap_after_daily_quota(
    config: dict[str, Any],
    day: str,
    stop_info: dict[str, Any],
) -> tuple[str, int, int] | None:
    changed = downshift_config_for_http_429(config, day, stop_info)
    if changed is None:
        return None
    model, old_cap, new_cap = changed
    successful = successful_requests_today(day, model)
    rf.write_json(rf.CONFIG_PATH, config)
    manifest = rf.read_json(rf.MANIFEST_PATH)
    manifest["paths"]["results/final_plan/final_run_config.json"] = rf.sha256_path(rf.CONFIG_PATH)
    old_gate = f"max_{old_cap}_fresh_requests_per_pt_day_per_{model}"
    new_gate = f"max_{new_cap}_fresh_requests_per_pt_day_per_{model}"
    manifest["gates"] = [new_gate if gate == old_gate else gate for gate in manifest["gates"]]
    rf.write_json(rf.MANIFEST_PATH, manifest)
    test_path = ROOT / "results" / "final_plan" / "test_freeze_hashes.py"
    test_text = test_path.read_text(encoding="utf-8")
    dict_old = f'"{model}": {old_cap},'
    dict_new = f'"{model}": {new_cap},'
    if dict_old in test_text:
        test_text = test_text.replace(dict_old, dict_new, 1)
    test_text = test_text.replace(
        f'assert config["network_policy"]["per_model_daily_caps_pt"]["{model}"] == {old_cap}',
        f'assert config["network_policy"]["per_model_daily_caps_pt"]["{model}"] == {new_cap}',
    )
    test_text = test_text.replace(
        f'assert config["budget_totals"]["per_model_daily_cap_estimate_days"]["{model}"] == {math.ceil(int(config["budget_totals"]["generation_calls"] if model == config["generation"]["model"] else config["budget_totals"]["judge_calls"]) / old_cap)}',
        f'assert config["budget_totals"]["per_model_daily_cap_estimate_days"]["{model}"] == {math.ceil(int(config["budget_totals"]["generation_calls"] if model == config["generation"]["model"] else config["budget_totals"]["judge_calls"]) / new_cap)}',
    )
    test_path.write_text(test_text, encoding="utf-8")
    with rf.INFRA_LOG.open("a", encoding="utf-8") as fh:
        fh.write(
            f"- HTTP 429 daily-quota error for {model} on PT day {day} after {successful} "
            f"successful requests; downshifted per-model cap {old_cap} -> {new_cap} "
            f"(90% of successful requests), updated config hash/manifest/test, and saved state.\n"
        )
    rf.verify_hashes("stage1_after_daily_quota_downshift", manifest)
    return changed


def verify_canary_reuse(config: dict[str, Any]) -> None:
    active = set(rf.arm_ids(config))
    canary = set(canary_ids())
    canary_gen = {
        f"{row['arm_id']}:{row['item_id']}"
        for row in rf.read_jsonl(FINAL_RUN / "stage0_generations.jsonl")
        if row.get("arm_id") in active and row.get("item_id") in canary
    }
    canary_judge = {
        f"{row['arm_id']}:{row['item_id']}"
        for row in rf.read_jsonl(FINAL_RUN / "stage0_judgments.jsonl")
        if row.get("arm_id") in active and row.get("item_id") in canary
    }
    if len(canary_gen) != 100 or len(canary_judge) != 100:
        raise SystemExit("[stop] stage0 canary generation/judge records are incomplete")
    if STAGE1_GEN_PATH.exists():
        overlap = rf.completed_keys(STAGE1_GEN_PATH) & canary_gen
        if overlap:
            raise SystemExit("[stop] stage1 generation overlaps stage0 canary")
    if STAGE1_JUDGE_PATH.exists():
        overlap = rf.completed_keys(STAGE1_JUDGE_PATH) & canary_judge
        if overlap:
            raise SystemExit("[stop] stage1 judge overlaps stage0 canary")


def run_stage1() -> int:
    configure_run_final_paths()
    config = load_stage1_config()
    seed_stage1_ledger()
    manifest = rf.read_json(rf.MANIFEST_PATH)
    rf.verify_hashes("stage1_before", manifest)
    verify_canary_reuse(config)
    contexts = ensure_contexts(config)
    context_by_key = {f"{row['arm_id']}:{row['item_id']}": row for row in contexts}
    ledger = rf.CostLedger(float(config["billing"]["usd_hard_cap"]))
    scheduler = rf.GeminiScheduler(
        rf.SchedulerConfig.from_network_policy(config["network_policy"]),
        STATE / "api_scheduler_state.json",
        rf.CALL_LOG,
    )
    state = stage1_state(config)
    batches = item_batches(config)
    stop_info: dict[str, Any] | None = None
    final_status = "complete"
    try:
        retry_all_deferred(contexts, config, ledger, scheduler)
        save_state("running", current_stage="deferred_recovery")
    except rf.StopRun as exc:
        stop_info = exc.info
        final_status = "stopped"
        save_state("stopped", stop_info=stop_info, current_stage="deferred_recovery")
        write_daily_status(config, ledger, stop_info)
    for batch_index, item_ids in enumerate(batches, start=1):
        if stop_info is not None:
            break
        batch_id = f"batch_{batch_index:02d}"
        if batch_id in state.get("processed_batches", []):
            continue
        batch_keys = {f"{arm}:{item}" for arm in rf.arm_ids(config) for item in item_ids}
        batch_contexts = [
            context_by_key[key] for key in sorted(batch_keys) if key in context_by_key
        ]
        try:
            process_generation_rows(batch_contexts, batch_id, config, ledger, scheduler)
            retry_deferred_for_batch(batch_id, batch_contexts, config, ledger, scheduler, {"generation"})
            generation_map = rows_by_key(STAGE1_GEN_PATH)
            judge_rows = [
                generation_map[key] for key in sorted(batch_keys) if key in generation_map
            ]
            process_judge_rows(judge_rows, batch_id, config, ledger, scheduler)
            retry_deferred_for_batch(batch_id, batch_contexts, config, ledger, scheduler, {"judge"})
        except rf.StopRun as exc:
            stop_info = exc.info
            final_status = "stopped"
            save_state("stopped", stop_info=stop_info, current_batch=batch_id)
            write_daily_status(config, ledger, stop_info)
            break
        validation = batch_validation(batch_id, batch_keys)
        stats = batch_call_stats(batch_id, config, ledger)
        rf.append_jsonl(STAGE1_BATCH_LOG_PATH, {**validation, **stats, "at_utc": utc_now()})
        state = save_state(
            "running",
            current_batch=batch_id,
            batch_validation=validation,
            batch_stats=stats,
            processed_batches=sorted(set(state.get("processed_batches", [])) | {batch_id}),
        )
        write_daily_status(config, ledger)
        if not validation["ok"]:
            stop_info = {"kind": "batch_validation_failed", "batch_id": batch_id, "validation": validation}
            save_state("stopped", stop_info=stop_info, current_batch=batch_id)
            write_daily_status(config, ledger, stop_info)
            final_status = "stopped"
            break
    if stop_info is None:
        expected = {f"{arm}:{item['item_id']}" for arm in rf.arm_ids(config) for item in remaining_items(config)}
        unresolved = stage1_unresolved()
        generated = rf.completed_keys(STAGE1_GEN_PATH)
        judged = rf.completed_keys(STAGE1_JUDGE_PATH)
        if generated != expected or judged != expected:
            final_status = "complete_with_unresolved"
            stop_info = {
                "kind": "unresolved_rows",
                "generation_missing": len(expected - generated),
                "judge_missing": len(expected - judged),
                "deferred_rows": len(unresolved),
            }
        save_state(final_status, stop_info=stop_info)
        write_daily_status(config, ledger, stop_info)
    if should_downshift_cap(stop_info):
        downshift_cap_after_daily_quota(config, pt_day(config), stop_info or {})
        write_daily_status(config, ledger, stop_info)
    rf.verify_hashes("stage1_after", rf.read_json(rf.MANIFEST_PATH))
    if final_status == "complete":
        print(f"[stage1] complete; processed_batches={len(batches)}; cost_usd={ledger.cost:.8f}")
        return 0
    print(f"[stage1] {final_status}; resume with: {RESUME_COMMAND}")
    return 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("stage1",))
    parser.parse_args()
    return run_stage1()


if __name__ == "__main__":
    raise SystemExit(main())
