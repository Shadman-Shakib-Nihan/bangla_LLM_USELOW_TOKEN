from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
load_dotenv(REPO_ROOT / "bangla-rag" / ".env")

from common import (  # noqa: E402
    CONTEXTS_PATH,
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
    utc_now,
    write_json,
)
from clients import GeminiCaller, GroqCaller, RawCache  # noqa: E402
from src.batch2_gemini import parse_json_text, parse_usage  # noqa: E402
from src.compression import _select_by_scores, m1_hard_budget, m2_e5  # noqa: E402
from src.phase5_eval import C0_PROMPT, CONTEXT_PROMPT, normalize_answer  # noqa: E402

SEED = 20261110
GEN_SEED = 20261110
JUDGE_SEED = 20261112
GEN_MODEL = "gemini-3.1-flash-lite"
JUDGE_MODEL = "gemini-3.5-flash-lite"
GEN_MAX_OUTPUT_TOKENS = 512
JUDGE_MAX_OUTPUT_TOKENS = 256
STRATA = ("answerable", "hand_written", "removal_based")
STRATUM_FOR_CATEGORY = {
    "answerable": "answerable",
    "naturally_unanswerable": "hand_written",
    "removed_evidence": "removal_based",
}
EXP1_ARM = "RawTrunc_B512"
EXP2_ARMS = (
    "M1_B256",
    "M1_B512",
    "M1_B1024",
    "M2_B256",
    "M2_B512",
    "M2_B1024",
)
EXP3_ARMS = ("C0", "dense_top5_C1", "M1_B512", "M2_B512")
EXP4_ARMS = ("M3_BGERerank_B512", "M4_LLMLingua2_B512")
EXP1_NAME = "exp1_rawtrunc"
EXP2_NAME = "exp2_m1_m2"
EXP3_GROQ_NAME = "exp3_groq_subset"
EXP3_GEMINI_NAME = "exp3_gemini_subset"
EXP4_NAME = "exp4_gemini_baselines"
EXP12_ANSWERABLE_LIMIT = 224
MAX_ROW_ATTEMPTS = 3
JUDGE_EXPECTED = {
    "correct": {"yes", "partly", "no", "abstained"},
    "supported": {"yes", "partly", "no", "n/a"},
    "abstain_appropriate": {"yes", "no", "n/a"},
}

CHECKPOINT_DIR = OUT_ROOT / "checkpoints"
GENERATION_PATH = CHECKPOINT_DIR / "generations.jsonl"
JUDGE_PATH = CHECKPOINT_DIR / "judges.jsonl"
SUBSET_PATH = OUT_ROOT / "groq_subset_100_ids.json"
PILOT_SUMMARY_PATH = OUT_ROOT / "pilot_summary.json"
FULL_SUMMARY_PATH = OUT_ROOT / "full_summary.json"
JUDGE_PROMPT_PATH = ROOT / "results" / "judge_validation" / "model_judge_v1" / "judge_prompt_FROZEN.md"
JUDGE_CONFIG_PATH = ROOT / "results" / "judge_validation" / "model_judge_v1" / "judge_config.json"
GENERATOR_CONFIG_PATH = ROOT / "bangla-rag" / "results" / "phase5_v3" / "config.json"
PROMPT_TEMPLATES_PATH = ROOT / "results" / "final_run" / "hash_checks" / "prompt_templates.json"
FINAL_RUN_CONFIG_PATH = ROOT / "results" / "final_plan" / "final_run_config.json"


def stratum_for(row: dict[str, Any]) -> str:
    return STRATUM_FOR_CATEGORY[row["category"]]


def allocate_strata(counts: dict[str, int], total_items: int) -> dict[str, int]:
    total = sum(counts.values())
    exact = {
        stratum: Fraction(counts[stratum] * total_items, total) for stratum in STRATA
    }
    quotas = {
        stratum: exact[stratum].numerator // exact[stratum].denominator
        for stratum in STRATA
    }
    remainder = total_items - sum(quotas.values())
    order = sorted(
        STRATA, key=lambda stratum: (-(exact[stratum] - quotas[stratum]), stratum)
    )
    for stratum in order[:remainder]:
        quotas[stratum] += 1
    return quotas


def build_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pools = {
        stratum: [row for row in rows if stratum_for(row) == stratum]
        for stratum in STRATA
    }
    quotas = allocate_strata(
        {stratum: len(pools[stratum]) for stratum in STRATA}, 100
    )
    rng = random.Random(SEED)
    selected: list[dict[str, Any]] = []
    for stratum in STRATA:
        if quotas[stratum] > len(pools[stratum]):
            raise SystemExit(
                f"[stop] stratum {stratum} quota {quotas[stratum]} exceeds "
                f"available {len(pools[stratum])}"
            )
        selected.extend(rng.sample(pools[stratum], quotas[stratum]))
    order = {row["item_id"]: index for index, row in enumerate(rows)}
    selected.sort(key=lambda row: order[row["item_id"]])
    payload = {
        "seed": SEED,
        "selection": "deterministic stratified sample of test.json",
        "n_items": len(selected),
        "source_test_items": len(rows),
        "strata": {
            stratum: {
                "available": len(pools[stratum]),
                "quota": quotas[stratum],
            }
            for stratum in STRATA
        },
        "category_counts": dict(Counter(row["category"] for row in selected)),
        "item_ids": [row["item_id"] for row in selected],
        "items": [
            {
                "item_id": row["item_id"],
                "category": row["category"],
                "stratum": stratum_for(row),
                "question": row["question"],
                "gold_answer": row["gold_answer"],
            }
            for row in selected
        ],
        "created_at_utc": utc_now(),
    }
    write_json(SUBSET_PATH, payload)
    return payload


def load_contexts() -> dict[tuple[str, str], dict[str, Any]]:
    rows = read_jsonl(CONTEXTS_PATH)
    item_ids = {str(row["item_id"]) for row in rows}
    arm_ids = {str(row["arm_id"]) for row in rows}
    expected = len(item_ids) * len(arm_ids)
    if len(item_ids) != 275 or len(rows) != expected:
        raise SystemExit(
            "[stop] expected a complete 275-item context matrix, found "
            f"{len(rows)} rows for {len(item_ids)} items and {len(arm_ids)} arms"
        )
    return {(row["arm_id"], row["item_id"]): row for row in rows}


def call_id_for(experiment: str, arm_id: str, item_id: str, kind: str) -> str:
    return f"{experiment}|{arm_id}|{item_id}|{kind}"


def latest_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        call_id = row.get("call_id")
        if call_id:
            latest[str(call_id)] = row
    return list(latest.values())


def build_run_plan(
    *,
    exp12_items: list[dict[str, Any]],
    exp3_ids: list[str],
    items_by_id: dict[str, dict[str, Any]],
    include_gemini_subset: bool,
    item_scope: str,
) -> dict[str, Any]:
    generation_calls: list[dict[str, Any]] = []
    judge_calls: list[dict[str, Any]] = []

    def add_call(
        experiment: str,
        provider: str,
        arm_id: str,
        item_id: str,
        category: str,
        stratum: str,
    ) -> None:
        generation_calls.append(
            {
                "call_id": call_id_for(experiment, arm_id, item_id, "generation"),
                "experiment": experiment,
                "provider": provider,
                "arm_id": arm_id,
                "item_id": item_id,
                "category": category,
                "stratum": stratum,
            }
        )
        judge_calls.append(
            {
                "call_id": call_id_for(experiment, arm_id, item_id, "judge"),
                "experiment": experiment,
                "provider": "gemini",
                "arm_id": arm_id,
                "item_id": item_id,
                "category": category,
                "stratum": stratum,
            }
        )

    for item in exp12_items:
        add_call(
            EXP1_NAME,
            "gemini",
            EXP1_ARM,
            item["item_id"],
            item["category"],
            stratum_for(item),
        )
    for arm_id in EXP2_ARMS:
        for item in exp12_items:
            add_call(
                EXP2_NAME,
                "gemini",
                arm_id,
                item["item_id"],
                item["category"],
                stratum_for(item),
            )
    for arm_id in EXP3_ARMS:
        for item_id in exp3_ids:
            item = items_by_id[item_id]
            add_call(
                EXP3_GROQ_NAME,
                "groq",
                arm_id,
                item_id,
                item["category"],
                stratum_for(item),
            )
            if include_gemini_subset:
                add_call(
                    EXP3_GEMINI_NAME,
                    "gemini",
                    arm_id,
                    item_id,
                    item["category"],
                    stratum_for(item),
                )

    def counts(calls: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
        summary: dict[str, dict[str, int]] = {}
        for call in calls:
            entry = summary.setdefault(
                str(call["experiment"]),
                {"generation": 0, "judge": 0, "gemini": 0, "groq": 0},
            )
            label = "generation" if call["call_id"].endswith("|generation") else "judge"
            entry[label] += 1
            entry[str(call["provider"])] += 1
        return summary

    return {
        "item_scope": item_scope,
        "exp12_items": len(exp12_items),
        "exp3_items": len(exp3_ids),
        "include_gemini_subset": include_gemini_subset,
        "arms": {
            "exp1": [EXP1_ARM],
            "exp2": list(EXP2_ARMS),
            "exp3": list(EXP3_ARMS),
        },
        "generation_total": len(generation_calls),
        "judge_total": len(judge_calls),
        "gemini_total": sum(
            1 for call in generation_calls + judge_calls if call["provider"] == "gemini"
        ),
        "groq_total": sum(
            1 for call in generation_calls + judge_calls if call["provider"] == "groq"
        ),
        "by_experiment": counts(generation_calls + judge_calls),
        "generation_calls": generation_calls,
        "judge_calls": judge_calls,
    }


def plan_progress(
    plan: dict[str, Any],
    generation_rows: list[dict[str, Any]],
    judge_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    latest_gen = {
        str(row["call_id"]): row
        for row in latest_rows(generation_rows)
        if row.get("call_id")
    }
    latest_judge = {
        str(row["call_id"]): row
        for row in latest_rows(judge_rows)
        if row.get("call_id")
    }
    gen_ok = 0
    gen_failed = 0
    gen_missing = 0
    eligible_judge = 0
    gemini_generation_remaining = 0
    groq_generation_remaining = 0
    for call in plan["generation_calls"]:
        row = latest_gen.get(str(call["call_id"]))
        completed = (
            row is not None
            and row.get("status") == "ok"
            and str(row.get("text") or "").strip()
        )
        if row is None:
            gen_missing += 1
        elif completed:
            gen_ok += 1
            eligible_judge += 1
        else:
            gen_failed += 1
        if not completed:
            if call["provider"] == "gemini":
                gemini_generation_remaining += 1
            else:
                groq_generation_remaining += 1
    judge_ok = 0
    judge_failed = 0
    judge_missing = 0
    gemini_judge_remaining = 0
    for call in plan["judge_calls"]:
        row = latest_judge.get(str(call["call_id"]))
        completed = row is not None and row.get("status") == "ok"
        if row is None:
            judge_missing += 1
        elif completed:
            judge_ok += 1
        else:
            judge_failed += 1
        if not completed:
            gemini_judge_remaining += 1

    generation_remaining = (
        int(plan["generation_total"]) - gen_ok
    )
    judge_remaining_total = int(plan["judge_total"]) - judge_ok
    judge_remaining_eligible = eligible_judge - judge_ok
    return {
        "generation_total": int(plan["generation_total"]),
        "generation_ok": gen_ok,
        "generation_failed": gen_failed,
        "generation_missing": gen_missing,
        "generation_remaining": generation_remaining,
        "judge_total": int(plan["judge_total"]),
        "judge_ok": judge_ok,
        "judge_failed": judge_failed,
        "judge_missing": judge_missing,
        "judge_remaining_total": judge_remaining_total,
        "judge_remaining_eligible": judge_remaining_eligible,
        "gemini_generation_remaining": gemini_generation_remaining,
        "groq_generation_remaining": groq_generation_remaining,
        "gemini_judge_remaining": gemini_judge_remaining,
        "gemini_remaining_total": (
            gemini_generation_remaining + gemini_judge_remaining
        ),
        "calls_remaining_now": generation_remaining + judge_remaining_eligible,
        "complete": generation_remaining == 0 and judge_remaining_total == 0,
    }


def print_plan(plan: dict[str, Any]) -> None:
    print("\n=== RUN PLAN ===")
    print(
        json.dumps(
            {
                "item_scope": plan["item_scope"],
                "exp12_items": plan["exp12_items"],
                "exp3_items": plan["exp3_items"],
                "include_gemini_subset": plan["include_gemini_subset"],
                "arms": plan["arms"],
                "generation_total": plan["generation_total"],
                "judge_total": plan["judge_total"],
                "gemini_total": plan["gemini_total"],
                "groq_total": plan["groq_total"],
                "by_experiment": plan["by_experiment"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def print_progress(progress: dict[str, Any], resume_command: str) -> None:
    print("\n=== PROGRESS ===")
    print(json.dumps(progress, ensure_ascii=False, indent=2))
    if not progress["complete"]:
        print(f"[resume] {resume_command}")
        print(
            "[resume] completed rows are checkpointed; rerun the command to "
            "continue after quota resets."
        )




def verify_prompt_hashes(judge_template: str) -> dict[str, str]:
    templates = read_json(PROMPT_TEMPLATES_PATH)
    final_config = read_json(FINAL_RUN_CONFIG_PATH)
    expected = {
        "c0_prompt": templates["c0_prompt_sha256"],
        "context_prompt": templates["context_prompt_sha256"],
        "judge_prompt": final_config["judge"]["prompt_sha256"],
    }
    actual = {
        "c0_prompt": sha256_text(C0_PROMPT),
        "context_prompt": sha256_text(CONTEXT_PROMPT),
        "judge_prompt": sha256_text(judge_template),
    }
    mismatches = {
        name: {"expected": expected[name], "actual": actual[name]}
        for name in expected
        if expected[name] != actual[name]
    }
    if mismatches:
        raise SystemExit(f"[stop] frozen prompt hash mismatch: {mismatches}")
    return actual


def parse_judge_labels(text: str) -> tuple[dict[str, str], str]:
    empty = {
        "correct": "",
        "supported": "",
        "abstain_appropriate": "",
        "reason": "",
    }
    try:
        parsed = parse_json_text(text)
        if not isinstance(parsed, dict):
            raise ValueError("judge output is not a JSON object")
        labels: dict[str, str] = {}
        for key, allowed in JUDGE_EXPECTED.items():
            value = parsed.get(key)
            if value not in allowed:
                raise ValueError(f"invalid {key}: {value!r}")
            labels[key] = str(value)
        reason = parsed.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("invalid reason")
        labels["reason"] = reason.strip().replace("\n", " ")[:500]
        return labels, ""
    except Exception as exc:
        return empty, sanitize(str(exc))[:500]


def gemini_usage(raw: Any) -> dict[str, int | None]:
    try:
        usage = parse_usage(raw or {})
    except Exception:
        return {}
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "thinking_tokens": usage.thinking_tokens,
        "total_tokens": usage.total_tokens,
    }


def groq_usage(raw: Any) -> dict[str, int | None]:
    usage = raw.get("usage") if isinstance(raw, dict) else None
    if not isinstance(usage, dict):
        return {}
    reasoning = usage.get("reasoning_tokens")
    details = usage.get("completion_tokens_details")
    if reasoning is None and isinstance(details, dict):
        reasoning = details.get("reasoning_tokens")
    return {
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": reasoning,
        "total_tokens": usage.get("total_tokens"),
    }


def row_status(
    text: Any,
    reasoning_tokens: Any,
    *,
    api_error: bool = False,
    parse_error: str = "",
) -> tuple[str, str]:
    reasons: list[str] = []
    if api_error:
        reasons.append("api_error")
    if not str(text or "").strip():
        reasons.append("empty_text")
    if reasoning_tokens is not None:
        try:
            if int(reasoning_tokens) > 0:
                reasons.append("reasoning_tokens_gt_0")
        except (TypeError, ValueError):
            pass
    if parse_error:
        reasons.append("judge_parse_error")
    return ("failed" if reasons else "ok"), "|".join(reasons)


def is_abstained(text: Any, arm_id: str) -> bool:
    value = str(text or "").strip()
    if not value:
        return False
    sentinel = "DONT_KNOW" if arm_id == "C0" else "INSUFFICIENT_EVIDENCE"
    return normalize_answer(value) == normalize_answer(sentinel)


def failure_row(
    base: dict[str, Any],
    failure_reason: str,
    error: Any,
    *,
    raw: Any = None,
    retryable: bool | None = None,
) -> dict[str, Any]:
    row = {
        **base,
        "text": "",
        "abstained": False,
        "had_think_block": False,
        "reasoning_tokens": None,
        "usage": {},
        "latency_ms": None,
        "status": "failed",
        "failure_reason": failure_reason,
        "error": sanitize(str(error))[:2000],
        "raw": raw,
        "created_at_utc": utc_now(),
    }
    if retryable is not None:
        row["retryable"] = bool(retryable)
    return row


class Pacer:
    def __init__(self, seconds: float) -> None:
        self.seconds = max(0.0, float(seconds))
        self.last = time.monotonic()

    def wait(self) -> None:
        if self.seconds <= 0:
            return
        delay = self.seconds - (time.monotonic() - self.last)
        if delay > 0:
            time.sleep(delay)
        self.last = time.monotonic()


def run_generation(
    *,
    experiment: str,
    arm_id: str,
    item: dict[str, Any],
    context_row: dict[str, Any] | None,
    caller: Any,
    provider: str,
    pacer: Pacer | None,
    existing: dict[str, dict[str, Any]],
    path: Path,
    seed: int,
    max_output_tokens: int,
    max_row_attempts: int = MAX_ROW_ATTEMPTS,
) -> dict[str, Any]:
    call_id = call_id_for(experiment, arm_id, item["item_id"], "generation")
    existing_row = existing.get(call_id)
    if existing_row is not None and existing_row.get("status") == "ok":
        print(f"[skip] {call_id}")
        return existing_row
    attempt = int((existing_row or {}).get("attempt") or 0) + 1
    if existing_row is not None and attempt > max_row_attempts:
        print(f"[skip] {call_id}: failed attempt limit reached")
        return existing_row
    if existing_row is not None:
        print(f"[retry] {call_id}: previous status={existing_row.get('status')}")

    context = str((context_row or {}).get("context_sent") or "")
    prompt = (
        C0_PROMPT.format(question=item["question"])
        if arm_id == "C0"
        else CONTEXT_PROMPT.format(context=context, question=item["question"])
    )
    base = {
        "call_id": call_id,
        "kind": "generation",
        "experiment": experiment,
        "provider": provider,
        "model": caller.model,
        "arm_id": arm_id,
        "item_id": item["item_id"],
        "category": item["category"],
        "unanswerable_type": item["unanswerable_type"],
        "stratum": stratum_for(item),
        "question": item["question"],
        "gold_answer": item["gold_answer"],
        "context_sent": context,
        "context_tokens": int((context_row or {}).get("context_tokens") or 0),
        "context_sha256": sha256_text(context),
        "prompt": prompt,
        "prompt_sha256": sha256_text(prompt),
        "seed": seed,
        "temperature": 0.0,
        "max_output_tokens": max_output_tokens,
        "thinking_budget": (
            getattr(caller, "thinking_budget", None)
            if provider == "gemini"
            else None
        ),
        "reasoning_effort": "none" if provider == "groq" else None,
        "attempt": attempt,
    }

    if context_row is None:
        row = failure_row(base, "missing_context", "context row not found")
    else:
        try:
            if pacer is not None:
                pacer.wait()
            if provider == "gemini":
                result = caller.call(prompt, max_output_tokens=max_output_tokens)
                usage = gemini_usage(result.raw)
            else:
                result = caller.call(prompt, max_tokens=max_output_tokens)
                usage = groq_usage(result.raw)
            status, failure_reason = row_status(
                result.text, result.reasoning_tokens
            )
            row = {
                **base,
                "text": result.text,
                "abstained": is_abstained(result.text, arm_id),
                "had_think_block": bool(result.had_think_block),
                "reasoning_tokens": result.reasoning_tokens,
                "usage": usage,
                "latency_ms": result.latency_ms,
                "model_returned": result.model,
                "status": status,
                "failure_reason": failure_reason,
                "raw": result.raw,
                "created_at_utc": utc_now(),
            }
        except DailyQuotaExceeded:
            raise
        except ConfigurationError as exc:
            row = failure_row(base, "configuration_error", exc)
        except CallFailure as exc:
            row = failure_row(
                base,
                "call_failure",
                exc.error,
                raw=exc.raw,
                retryable=exc.retryable,
            )
        except Exception as exc:
            row = failure_row(
                base,
                "exception",
                exc,
                raw={"error_type": type(exc).__name__},
            )

    append_jsonl(path, row)
    existing[call_id] = row
    print(f"[{experiment}] {provider} gen {item['item_id']} {arm_id}: {row['status']}")
    return row


def run_judge(
    *,
    experiment: str,
    arm_id: str,
    item: dict[str, Any],
    context_row: dict[str, Any] | None,
    generation_row: dict[str, Any],
    caller: Any,
    pacer: Pacer,
    existing: dict[str, dict[str, Any]],
    path: Path,
    template: str,
    template_hash: str,
    schema: dict[str, Any],
    seed: int,
    max_output_tokens: int,
    max_row_attempts: int = MAX_ROW_ATTEMPTS,
) -> dict[str, Any] | None:
    call_id = call_id_for(experiment, arm_id, item["item_id"], "judge")
    existing_row = existing.get(call_id)
    if existing_row is not None and existing_row.get("status") == "ok":
        print(f"[skip] {call_id}")
        return existing_row
    attempt = int((existing_row or {}).get("attempt") or 0) + 1
    if existing_row is not None and attempt > max_row_attempts:
        print(f"[skip] {call_id}: failed attempt limit reached")
        return existing_row
    if existing_row is not None:
        print(f"[retry] {call_id}: previous status={existing_row.get('status')}")

    answer = str(generation_row.get("text") or "")
    if not answer.strip():
        print(f"[skip] {call_id}: generation has no model answer")
        return None

    context = str((context_row or {}).get("context_sent") or "")
    prompt = template.format(
        question=item["question"],
        gold_answer=item["gold_answer"],
        context=context or "NO CONTEXT",
        model_answer=answer,
    )
    base = {
        "call_id": call_id,
        "kind": "judge",
        "experiment": experiment,
        "provider": "gemini",
        "model": caller.model,
        "arm_id": arm_id,
        "item_id": item["item_id"],
        "category": item["category"],
        "unanswerable_type": item["unanswerable_type"],
        "stratum": stratum_for(item),
        "question": item["question"],
        "gold_answer": item["gold_answer"],
        "context_sent": context,
        "context_tokens": int((context_row or {}).get("context_tokens") or 0),
        "context_sha256": sha256_text(context),
        "generation_call_id": generation_row["call_id"],
        "generation_status": generation_row.get("status"),
        "model_answer": answer,
        "model_answer_sha256": sha256_text(answer),
        "prompt": prompt,
        "prompt_sha256": sha256_text(prompt),
        "template_sha256": template_hash,
        "seed": seed,
        "temperature": 0.0,
        "max_output_tokens": max_output_tokens,
        "thinking_budget": getattr(caller, "thinking_budget", None),
        "response_schema": schema,
        "attempt": attempt,
    }

    try:
        pacer.wait()
        result = caller.call(
            prompt,
            max_output_tokens=max_output_tokens,
            response_schema=schema,
        )
        labels, parse_error = parse_judge_labels(result.text)
        status, failure_reason = row_status(
            result.text,
            result.reasoning_tokens,
            parse_error=parse_error,
        )
        row = {
            **base,
            "text": result.text,
            "labels": labels,
            **labels,
            "judge_parse_ok": not bool(parse_error),
            "parse_error": parse_error,
            "had_think_block": bool(result.had_think_block),
            "reasoning_tokens": result.reasoning_tokens,
            "usage": gemini_usage(result.raw),
            "latency_ms": result.latency_ms,
            "model_returned": result.model,
            "status": status,
            "failure_reason": failure_reason,
            "raw": result.raw,
            "created_at_utc": utc_now(),
        }
    except DailyQuotaExceeded:
        raise
    except ConfigurationError as exc:
        row = failure_row(base, "configuration_error", exc)
    except CallFailure as exc:
        row = failure_row(
            base,
            "call_failure",
            exc.error,
            raw=exc.raw,
            retryable=exc.retryable,
        )
    except Exception as exc:
        row = failure_row(
            base,
            "exception",
            exc,
            raw={"error_type": type(exc).__name__},
        )

    if "labels" not in row:
        row.update(
            {
                "labels": {},
                "judge_parse_ok": False,
                "parse_error": "",
                "correct": "",
                "supported": "",
                "abstain_appropriate": "",
                "reason": "",
            }
        )
    append_jsonl(path, row)
    existing[call_id] = row
    print(f"[{experiment}] gemini judge {item['item_id']} {arm_id}: {row['status']}")
    return row


def print_function_source(function: Any) -> None:
    source, start = inspect.getsourcelines(function)
    print(f"\n--- {function.__module__}.{function.__name__} (starts line {start}) ---")
    print("".join(source).rstrip())


def count_text_tokens(text: str) -> int:
    try:
        import tiktoken

        encoder = tiktoken.get_encoding("o200k_base")
        return len(encoder.encode(text))
    except Exception:
        return max(1, len(text) // 4)


def estimate_groq_full_tokens(
    subset_ids: list[str],
    items_by_id: dict[str, dict[str, Any]],
    contexts: dict[tuple[str, str], dict[str, Any]],
) -> int:
    total = 0
    for item_id in subset_ids:
        item = items_by_id[item_id]
        question_tokens = count_text_tokens(item["question"])
        for arm_id in EXP3_ARMS:
            context_row = contexts.get((arm_id, item_id)) or {}
            context_tokens = int(context_row.get("context_tokens") or 0)
            total += context_tokens + question_tokens + 64 + GEN_MAX_OUTPUT_TOKENS
    return total


def usage_totals(rows: list[dict[str, Any]]) -> dict[str, int]:
    totals = {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0}
    for row in rows:
        usage = row.get("usage") or {}
        for key in totals:
            value = usage.get(key)
            if isinstance(value, (int, float)):
                totals[key] += int(value)
    return totals


def build_summary(
    *,
    full: bool,
    gen_rows: list[dict[str, Any]],
    judge_rows: list[dict[str, Any]],
    plan: dict[str, Any],
    progress: dict[str, Any],
    quota_stop: dict[str, Any] | None,
    resume_command: str,
    contexts: dict[tuple[str, str], dict[str, Any]],
    subset: dict[str, Any],
    items_by_id: dict[str, dict[str, Any]],
    prompt_hashes: dict[str, str],
    secret_scan: dict[str, Any],
) -> dict[str, Any]:
    gen_rows = latest_rows(gen_rows)
    judge_rows = latest_rows(judge_rows)
    all_rows = gen_rows + judge_rows
    by_experiment: dict[str, dict[str, int]] = {}
    for row in all_rows:
        experiment = str(row.get("experiment"))
        entry = by_experiment.setdefault(
            experiment,
            {"generation": 0, "judge": 0, "ok": 0, "failed": 0},
        )
        entry[str(row.get("kind"))] = entry.get(str(row.get("kind")), 0) + 1
        status = str(row.get("status"))
        entry[status] = entry.get(status, 0) + 1

    row_table = []
    for row in all_rows:
        row_table.append(
            {
                "call_id": row.get("call_id"),
                "kind": row.get("kind"),
                "provider": row.get("provider"),
                "status": row.get("status"),
                "attempt": row.get("attempt"),
                "failure_reason": row.get("failure_reason"),
                "judge_parse_ok": row.get("judge_parse_ok"),
                "reasoning_tokens": row.get("reasoning_tokens"),
                "had_think_block": row.get("had_think_block"),
            }
        )

    gen_usage = usage_totals(gen_rows)
    judge_usage = usage_totals(judge_rows)

    full_gemini_gen = sum(
        1
        for call in plan["generation_calls"]
        if call["provider"] == "gemini"
    )
    full_gemini_judge = sum(
        1 for call in plan["judge_calls"] if call["provider"] == "gemini"
    )
    full_gemini_total = full_gemini_gen + full_gemini_judge
    full_groq_gen = sum(
        1 for call in plan["generation_calls"] if call["provider"] == "groq"
    )

    groq_ok_rows = [
        row
        for row in gen_rows
        if row.get("provider") == "groq" and row.get("status") == "ok"
    ]
    groq_observed_tokens = 0
    for row in groq_ok_rows:
        usage = row.get("usage") or {}
        for key in ("input_tokens", "output_tokens"):
            value = usage.get(key)
            if isinstance(value, (int, float)):
                groq_observed_tokens += int(value)
    if groq_ok_rows and groq_observed_tokens > 0:
        full_groq_tokens = int(
            round(full_groq_gen * (groq_observed_tokens / len(groq_ok_rows)))
        )
        groq_token_source = "observed groq rows"
    else:
        full_groq_tokens = estimate_groq_full_tokens(
            subset["item_ids"], items_by_id, contexts
        )
        groq_token_source = "context token estimate"

    remaining_gemini_gen = int(progress["gemini_generation_remaining"])
    remaining_gemini_judge = int(progress["gemini_judge_remaining"])
    remaining_gemini_total = int(progress["gemini_remaining_total"])
    remaining_groq_gen = int(progress["groq_generation_remaining"])

    plan_summary = {
        key: value
        for key, value in plan.items()
        if key not in {"generation_calls", "judge_calls"}
    }

    return {
        "generated_at_utc": utc_now(),
        "mode": "full" if full else "pilot",
        "counts": {
            "generation_rows": len(gen_rows),
            "generation_ok": sum(
                1 for row in gen_rows if row.get("status") == "ok"
            ),
            "generation_failed": sum(
                1 for row in gen_rows if row.get("status") == "failed"
            ),
            "generation_reasoning_tokens_zero": sum(
                1 for row in gen_rows if row.get("reasoning_tokens") == 0
            ),
            "generation_reasoning_tokens_positive": sum(
                1
                for row in gen_rows
                if isinstance(row.get("reasoning_tokens"), int)
                and row["reasoning_tokens"] > 0
            ),
            "generation_reasoning_tokens_missing": sum(
                1 for row in gen_rows if row.get("reasoning_tokens") is None
            ),
            "generation_had_think_block": sum(
                1 for row in gen_rows if row.get("had_think_block")
            ),
            "judge_rows": len(judge_rows),
            "judge_ok": sum(
                1 for row in judge_rows if row.get("status") == "ok"
            ),
            "judge_failed": sum(
                1 for row in judge_rows if row.get("status") == "failed"
            ),
            "judge_parse_valid": sum(
                1 for row in judge_rows if row.get("judge_parse_ok") is True
            ),
            "judge_parse_invalid": sum(
                1 for row in judge_rows if row.get("judge_parse_ok") is not True
            ),
            "judge_reasoning_tokens_zero": sum(
                1 for row in judge_rows if row.get("reasoning_tokens") == 0
            ),
            "judge_reasoning_tokens_positive": sum(
                1
                for row in judge_rows
                if isinstance(row.get("reasoning_tokens"), int)
                and row["reasoning_tokens"] > 0
            ),
            "judge_reasoning_tokens_missing": sum(
                1 for row in judge_rows if row.get("reasoning_tokens") is None
            ),
            "judge_had_think_block": sum(
                1 for row in judge_rows if row.get("had_think_block")
            ),
        },
        "by_experiment": by_experiment,
        "row_table": row_table,
        "run_plan": plan_summary,
        "progress": progress,
        "quota_stop": quota_stop,
        "resume_command": None if progress["complete"] else resume_command,
        "usage": {
            "generation": gen_usage,
            "judge": judge_usage,
            "total_input_tokens": gen_usage["input_tokens"] + judge_usage["input_tokens"],
            "total_output_tokens": gen_usage["output_tokens"] + judge_usage["output_tokens"],
            "total_thinking_tokens": gen_usage["thinking_tokens"] + judge_usage["thinking_tokens"],
        },
        "full_run_call_estimates": {
            "gemini_generation": full_gemini_gen,
            "gemini_judge": full_gemini_judge,
            "gemini_total": full_gemini_total,
            "groq_generation": full_groq_gen,
            "remaining_gemini_generation": remaining_gemini_gen,
            "remaining_gemini_judge": remaining_gemini_judge,
            "remaining_gemini_total": remaining_gemini_total,
            "remaining_groq_generation": remaining_groq_gen,
        },
        "daily_quota_estimates": {
            "gemini_guard_requests_per_day": 900,
            "gemini_generation_days_at_900": math.ceil(remaining_gemini_gen / 900),
            "gemini_judge_days_at_900": math.ceil(remaining_gemini_judge / 900),
            "gemini_serialized_days_at_900": math.ceil(remaining_gemini_total / 900),
            "frozen_model_cap_requests_per_day": 480,
            "gemini_generation_days_at_480": math.ceil(remaining_gemini_gen / 480),
            "gemini_judge_days_at_480": math.ceil(remaining_gemini_judge / 480),
            "groq_tpm_limit": 6500,
            "groq_tpd_limit": 185000,
            "groq_full_token_estimate": full_groq_tokens,
            "groq_full_token_estimate_source": groq_token_source,
            "groq_minutes_at_tpm": round(full_groq_tokens / 6500, 2),
            "groq_days_at_tpd": math.ceil(full_groq_tokens / 185000),
        },
        "subset": {
            "path": str(SUBSET_PATH.relative_to(ROOT)),
            "n_items": subset["n_items"],
            "strata": subset["strata"],
            "category_counts": subset["category_counts"],
        },
        "prompt_hashes": prompt_hashes,
        "secret_scan": secret_scan,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--confirm-full", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--gemini-interval", type=float, default=4.3)
    args = parser.parse_args()

    if args.full and not args.confirm_full:
        print("[stop] full run requires --confirm-full")
        return 1
    if args.full and args.pilot > 0:
        print("[stop] choose either --pilot N or --full, not both")
        return 1
    if not args.full and args.pilot <= 0:
        print("[stop] pass --pilot N or --full --confirm-full")
        return 1

    full = bool(args.full)
    pilot_n = args.pilot if not full else None
    rows = item_rows()
    subset = build_subset(rows)
    contexts = load_contexts()
    judge_template = JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
    judge_config = read_json(JUDGE_CONFIG_PATH)
    generator_config = read_json(GENERATOR_CONFIG_PATH)
    schema = judge_config["response_schema"]
    judge_seed = int(judge_config.get("api_seed") or JUDGE_SEED)
    judge_max_output_tokens = int(
        judge_config.get("max_output_tokens") or JUDGE_MAX_OUTPUT_TOKENS
    )
    prompt_hashes = verify_prompt_hashes(judge_template)

    print(
        "[config] generator="
        f"{generator_config.get('model_requested', GEN_MODEL)} "
        f"seed={generator_config.get('api_seed', GEN_SEED)} "
        f"max_output_tokens={generator_config.get('max_output_tokens', GEN_MAX_OUTPUT_TOKENS)}"
    )
    print(
        "[config] judge="
        f"{judge_config.get('model_accepted', JUDGE_MODEL)} "
        f"seed={judge_seed} max_output_tokens={judge_max_output_tokens}"
    )
    print(f"[config] prompt_hashes={json.dumps(prompt_hashes, sort_keys=True)}")
    print(
        "[subset] "
        f"n={subset['n_items']} strata={json.dumps(subset['strata'], sort_keys=True)} "
        f"first_ids={subset['item_ids'][:5]}"
    )

    answerable = [row for row in rows if row["category"] == "answerable"]
    items_by_id = {row["item_id"]: row for row in rows}
    if full:
        exp12_items = answerable[:EXP12_ANSWERABLE_LIMIT]
        exp3_ids = subset["item_ids"]
        item_scope = f"answerable_first_{EXP12_ANSWERABLE_LIMIT}"
        include_gemini_subset = True
    else:
        if pilot_n > len(answerable):
            print(f"[stop] --pilot {pilot_n} exceeds {len(answerable)} answerable items")
            return 1
        if pilot_n > len(subset["item_ids"]):
            print(f"[stop] --pilot {pilot_n} exceeds {len(subset['item_ids'])} subset items")
            return 1
        exp12_items = answerable[:pilot_n]
        exp3_ids = subset["item_ids"][:pilot_n]
        item_scope = f"pilot_first_{pilot_n}"
        include_gemini_subset = False

    print(
        f"[run] mode={'full' if full else f'pilot {pilot_n}'} "
        f"exp12_items={len(exp12_items)} exp3_items={len(exp3_ids)}"
    )
    print(f"[run] exp12_first_ids={[row['item_id'] for row in exp12_items[:5]]}")
    print(f"[run] exp3_first_ids={exp3_ids[:5]}")
    print(f"[run] item_scope={item_scope}")

    plan = build_run_plan(
        exp12_items=exp12_items,
        exp3_ids=exp3_ids,
        items_by_id=items_by_id,
        include_gemini_subset=include_gemini_subset,
        item_scope=item_scope,
    )
    print_plan(plan)

    print("\n=== M1/M2 SOURCE ===")
    print_function_source(m1_hard_budget)
    print_function_source(m2_e5)
    print_function_source(_select_by_scores)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    gen_rows = read_jsonl(GENERATION_PATH)
    judge_rows = read_jsonl(JUDGE_PATH)
    existing_gen = {
        row["call_id"]: row for row in gen_rows if row.get("call_id")
    }
    existing_judge = {
        row["call_id"]: row for row in judge_rows if row.get("call_id")
    }
    print(
        f"[checkpoint] existing_generations={len(existing_gen)} "
        f"existing_judges={len(existing_judge)}"
    )

    resume_command = (
        "bangla-rag/.venv/bin/python "
        "experiments/mdpi_revision/run_experiments.py --full --confirm-full"
        if full
        else "bangla-rag/.venv/bin/python "
        f"experiments/mdpi_revision/run_experiments.py --pilot {pilot_n}"
    )
    initial_progress = plan_progress(plan, gen_rows, judge_rows)
    print_progress(initial_progress, resume_command)
    if args.plan_only:
        print("[plan-only] no API calls made")
        return 0

    cache = RawCache()
    gen_caller = GeminiCaller(
        model=generator_config.get("model_requested", GEN_MODEL),
        raw_cache=cache,
        seed=int(generator_config.get("api_seed") or GEN_SEED),
    )
    judge_caller = GeminiCaller(
        model=judge_config.get("model_accepted", JUDGE_MODEL),
        raw_cache=cache,
        seed=judge_seed,
        thinking_budget=judge_config.get("thinking_budget"),
        max_attempts=6,
    )
    groq_caller = GroqCaller(raw_cache=cache)
    pacer = Pacer(args.gemini_interval)

    groq_ok = False
    try:
        verification = groq_caller.verify_model()
        groq_ok = True
        print(
            "[groq] verified "
            f"{verification['configured_model']} "
            f"available={verification['model_available']}"
        )
    except Exception as exc:
        print(f"[groq] verification failed: {sanitize(str(exc))}")

    quota_stop: dict[str, Any] | None = None
    try:
        for call in plan["generation_calls"]:
            provider = str(call["provider"])
            if provider == "groq" and not groq_ok:
                print(f"[skip] {call['call_id']}: Groq verification failed")
                continue

            item = items_by_id[str(call["item_id"])]
            arm_id = str(call["arm_id"])
            experiment = str(call["experiment"])
            context_row = contexts.get((arm_id, item["item_id"]))
            if provider == "groq":
                caller = groq_caller
                call_pacer = None
            else:
                caller = gen_caller
                call_pacer = pacer

            generation = run_generation(
                experiment=experiment,
                arm_id=arm_id,
                item=item,
                context_row=context_row,
                caller=caller,
                provider=provider,
                pacer=call_pacer,
                existing=existing_gen,
                path=GENERATION_PATH,
                seed=caller.seed,
                max_output_tokens=GEN_MAX_OUTPUT_TOKENS,
            )
            if generation.get("status") != "ok" or not str(
                generation.get("text") or ""
            ).strip():
                print(f"[skip] judge for {call['call_id']}: generation not ok")
                continue

            run_judge(
                experiment=experiment,
                arm_id=arm_id,
                item=item,
                context_row=context_row,
                generation_row=generation,
                caller=judge_caller,
                pacer=pacer,
                existing=existing_judge,
                path=JUDGE_PATH,
                template=judge_template,
                template_hash=prompt_hashes["judge_prompt"],
                schema=schema,
                seed=judge_caller.seed,
                max_output_tokens=judge_max_output_tokens,
            )
    except DailyQuotaExceeded as exc:
        quota_stop = {
            "at_utc": utc_now(),
            "message": sanitize(str(exc)),
        }
        print("\n[quota] daily quota reached; stopping cleanly")
        print(f"[quota] {quota_stop['message']}")

    try:
        secret_scan = assert_no_secrets_in_outputs()
    except SystemExit as exc:
        secret_scan = {"ok": False, "error": sanitize(str(exc))}

    gen_rows = read_jsonl(GENERATION_PATH)
    judge_rows = read_jsonl(JUDGE_PATH)
    progress = plan_progress(plan, gen_rows, judge_rows)
    summary = build_summary(
        full=full,
        gen_rows=gen_rows,
        judge_rows=judge_rows,
        plan=plan,
        progress=progress,
        quota_stop=quota_stop,
        resume_command=resume_command,
        contexts=contexts,
        subset=subset,
        items_by_id=items_by_id,
        prompt_hashes=prompt_hashes,
        secret_scan=secret_scan,
    )
    summary_path = FULL_SUMMARY_PATH if full else PILOT_SUMMARY_PATH
    write_json(summary_path, summary)

    print_progress(progress, resume_command)
    print(f"\n[summary] wrote {summary_path.relative_to(ROOT)}")
    if progress["complete"]:
        print("\n[done] all planned generation and judge rows are complete.")
    elif quota_stop is not None:
        print("\n[stop] quota exhausted; resume after reset.")
    else:
        print("\n[stop] incomplete rows remain; rerun to continue.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
