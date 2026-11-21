"""Phase 5 cost checkpoint: 3 pilot items x 4 configs, max 12 live calls."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
load_dotenv(PROJECT_ROOT / ".env")

from phase4_context_compression import E5Encoder, O200k  # noqa: E402

from src.batch2_gemini import (  # noqa: E402
    GeminiAPIError,
    GeminiCallSpec,
    GeminiClient,
    SQLiteGeminiCache,
    classify_gemini_error,
    compute_backoff,
    parse_json_text,
)
from src.batch2_text import (  # noqa: E402
    BATCH2_SEED,
    E5_PASSAGE_PREFIX,
    E5_QUERY_PREFIX,
)
from src.compression import (  # noqa: E402
    build_candidates,
    m0_top_k,
    m1_hard_budget,
    m2_e5,
)
from src.phase3_artifacts import (  # noqa: E402
    UNITS_EMB,
    build_dense_index,
    build_units_and_parent_index,
    dense_rankings,
    load_parent_texts,
)
from src.phase5_eval import (  # noqa: E402
    BUDGET_CAP_USD,
    BudgetCapRisk,
    BudgetGuard,
    build_prompt,
    normalize_answer,
    project_cost,
    score_generated,
)

MODEL = "gemini-3.1-flash-lite"
TEMPERATURE = 0.0
THINKING_BUDGET = 0
SEED = BATCH2_SEED
MAX_OUTPUT_TOKENS = 512
TOP_K = 5
COMPRESSION_BUDGET = 256
MAX_ATTEMPTS = 3
CACHE_PATH = PROJECT_ROOT / "data/cache/phase5_gemini.sqlite"
RESULTS = PROJECT_ROOT / "results"
CSV_PATH = RESULTS / "phase5_checkpoint_results.csv"
CONTEXT_PATH = RESULTS / "phase5_checkpoint_contexts.jsonl"
STATE_PATH = RESULTS / "phase5_checkpoint_state.json"
COST_PATH = RESULTS / "phase5_cost_checkpoint.json"
COST_MD_PATH = RESULTS / "phase5_cost_checkpoint.md"
DRY_RUN_PATH = RESULTS / "phase5_checkpoint_dry_run.json"
CONFIGS = ("C0", "C1", "C2", "C3")
CHECKPOINT_ITEMS = ("A:3082#1:5", "A:37956#1:132", "B:394252#1:56")
PRICING = {
    "source": "https://ai.google.dev/gemini-api/docs/pricing",
    "consulted": "2026-11-08",
    "note": (
        "Paid Standard tier, text input/output, November 2026; "
        "conservative upper bound for free-tier keys."
    ),
    "input_per_m_usd": 0.25,
    "output_per_m_usd": 1.50,
}
RESULT_FIELDS = [
    "timestamp_utc",
    "item_id",
    "config",
    "category",
    "question_type",
    "question",
    "gold_answer",
    "normalized_gold_answer",
    "retrieved_passage_ids",
    "context_tokens_o200k",
    "prompt_hash",
    "cache_key",
    "model",
    "temperature",
    "seed",
    "thinking_budget",
    "max_output_tokens",
    "prompt_tokens_api",
    "output_tokens_api",
    "thinking_tokens_api",
    "total_tokens_api",
    "cost_usd_est",
    "cached",
    "finish_reason",
    "response_text",
    "normalized_response",
    "abstained",
    "gold_substring",
    "answer_correct",
    "human_supported",
    "human_correct",
    "abstain_appropriate",
    "error",
]


class QuotaStop(RuntimeError):
    def __init__(self, info: dict) -> None:
        self.info = info
        super().__init__(f"quota/rate-limit stop: {info}")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_rows() -> dict[str, dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with (PROJECT_ROOT / "data/custom_final.csv").open(
        encoding="utf-8-sig", newline=""
    ) as fh:
        return {row["source_record_id"]: row for row in csv.DictReader(fh)}


def load_pilot() -> list[str]:
    return json.loads(
        (PROJECT_ROOT / "data/splits/pilot.json").read_text(encoding="utf-8")
    )


def select_items(
    rows: dict[str, dict[str, str]], pilot: list[str]
) -> list[dict[str, str]]:
    pilot_set = set(pilot)
    missing = [rid for rid in CHECKPOINT_ITEMS if rid not in rows]
    not_in_pilot = [rid for rid in CHECKPOINT_ITEMS if rid not in pilot_set]
    if missing or not_in_pilot:
        raise SystemExit(
            f"invalid checkpoint ids: missing={missing} not_in_pilot={not_in_pilot}"
        )
    return [rows[rid] for rid in CHECKPOINT_ITEMS]


def retrieve(
    items: list[dict[str, str]], e5: E5Encoder
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, np.ndarray]]:
    _, _, _, pidx = build_units_and_parent_index()
    unit_emb = np.load(UNITS_EMB).astype(np.float32)
    index, _ = build_dense_index()
    questions = [item["question"] for item in items]
    qvec = e5.embed([E5_QUERY_PREFIX + question for question in questions])
    query_rows = [
        {"question_id": item["source_record_id"], "question": item["question"]}
        for item in items
    ]
    rankings = dense_rankings(
        index,
        unit_emb,
        pidx,
        qvec,
        query_rows,
        top_k=TOP_K,
        full_search=True,
    )
    parent_texts = load_parent_texts()
    passages = {
        rid: [parent_texts[pid] for pid in ranking]
        for rid, ranking in rankings.items()
    }
    qvec_by_id = {
        item["source_record_id"]: qvec[i] for i, item in enumerate(items)
    }
    return rankings, passages, qvec_by_id


def build_contexts(
    passages: list[str],
    qvec: np.ndarray,
    e5: E5Encoder,
    o200k: O200k,
) -> dict[str, str]:
    contexts = {
        "C0": "",
        "C1": m0_top_k(passages, TOP_K),
        "C2": m1_hard_budget(
            passages, COMPRESSION_BUDGET, o200k.count, o200k.truncate
        ),
    }
    candidates = build_candidates(passages)
    if candidates:
        texts = [candidate.text for candidate in candidates]
        vectors = e5.embed([E5_PASSAGE_PREFIX + text for text in texts])
        scores = vectors @ qvec
        contexts["C3"] = m2_e5(
            candidates,
            scores,
            COMPRESSION_BUDGET,
            o200k.count,
            o200k.truncate,
        ).context
    else:
        contexts["C3"] = ""
    return contexts


def row_cost(
    input_tokens: int | None,
    output_tokens: int | None,
    thinking_tokens: int | None,
) -> float:
    return (
        int(input_tokens or 0) / 1e6 * PRICING["input_per_m_usd"]
        + (int(output_tokens or 0) + int(thinking_tokens or 0))
        / 1e6
        * PRICING["output_per_m_usd"]
    )


def safe_error(exc: BaseException) -> dict:
    key = os.environ.get("GEMINI_API_KEY") or ""
    body = getattr(exc, "body", "") or ""
    if key:
        body = body.replace(key, "<redacted>")
    return {
        "type": type(exc).__name__,
        "status": getattr(exc, "status", None),
        "kind": classify_gemini_error(exc),
        "body": body[:800],
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_contexts(
    items: list[dict[str, str]],
    rankings: dict[str, list[str]],
    contexts_by_item: dict[str, dict[str, str]],
    o200k: O200k,
) -> None:
    with CONTEXT_PATH.open("w", encoding="utf-8") as fh:
        for item in items:
            rid = item["source_record_id"]
            for config in CONFIGS:
                context = contexts_by_item[rid][config]
                prompt = build_prompt(config, item["question"], context)
                fh.write(
                    json.dumps(
                        {
                            "item_id": rid,
                            "config": config,
                            "question": item["question"],
                            "retrieved_passage_ids": (
                                rankings[rid] if config != "C0" else []
                            ),
                            "context": context,
                            "context_tokens_o200k": o200k.count(context),
                            "prompt": prompt,
                            "prompt_hash": hashlib.sha256(
                                prompt.encode("utf-8")
                            ).hexdigest(),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )


def verification_summary(result) -> dict | None:
    if result is None:
        return None
    usage = result.usage
    return {
        "model": MODEL,
        "verified": True,
        "cached": result.cached,
        "usage": {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "thinking_tokens": usage.thinking_tokens,
            "total_tokens": usage.total_tokens,
        },
        "cost_usd_est": round(
            row_cost(
                usage.input_tokens,
                usage.output_tokens,
                usage.thinking_tokens,
            ),
            10,
        ),
    }


def build_state(
    status: str,
    items: list[dict[str, str]],
    completed: list[dict],
    budget: BudgetGuard,
    verification: dict | None,
    error: dict | None = None,
) -> dict:
    return {
        "status": status,
        "generated_at": utc_now(),
        "model": MODEL,
        "settings": {
            "temperature": TEMPERATURE,
            "seed": SEED,
            "thinking_budget": THINKING_BUDGET,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "top_k": TOP_K,
            "compression_budget_o200k": COMPRESSION_BUDGET,
            "configs": list(CONFIGS),
            "items": [item["source_record_id"] for item in items],
        },
        "pricing": PRICING,
        "cap_usd": BUDGET_CAP_USD,
        "verification": verification,
        "completed": completed,
        "budget": budget.summary(),
        "error": error,
        "resume_instructions": (
            "Rerun `.venv/bin/python experiments/phase5_pilot_checkpoint.py`. "
            "Completed responses are reused from "
            "data/cache/phase5_gemini.sqlite; results already written to "
            "results/phase5_checkpoint_results.csv. Do not retry automatically "
            "while quota is exhausted."
        ),
    }


def run_call(
    client: GeminiClient,
    budget: BudgetGuard,
    o200k: O200k,
    item: dict[str, str],
    config: str,
    prompt: str,
    top_ids: list[str],
    context: str,
    *,
    retry_transient: bool = True,
) -> dict:
    prompt_tokens_est = int(o200k.count(prompt) * 1.5) + 100
    budget.check_before(prompt_tokens_est, MAX_OUTPUT_TOKENS)
    spec = GeminiCallSpec(
        model=MODEL,
        prompt=prompt,
        temperature=TEMPERATURE,
        seed=SEED,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        thinking_budget=THINKING_BUDGET,
    )
    result = None
    max_attempts = MAX_ATTEMPTS if retry_transient else 1
    for attempt in range(1, max_attempts + 1):
        try:
            result = client.generate(spec, use_cache=True)
            break
        except Exception as exc:
            kind = classify_gemini_error(exc)
            if kind in {"daily_quota_exhausted", "rate_limit"}:
                raise QuotaStop(
                    {
                        "item_id": item["source_record_id"],
                        "config": config,
                        "error": safe_error(exc),
                    }
                ) from exc
            if kind == "transient" and attempt < max_attempts:
                time.sleep(
                    compute_backoff(
                        attempt,
                        getattr(exc, "retry_after_seconds", None),
                    )
                )
                continue
            raise
    if result is None:
        raise RuntimeError("no Gemini result")
    budget.note(
        result.usage,
        result.cached,
        f"{item['source_record_id']}:{config}",
    )
    usage = result.usage
    cost = 0.0 if result.cached else row_cost(
        usage.input_tokens,
        usage.output_tokens,
        usage.thinking_tokens,
    )
    score = score_generated(
        item["category"], item["answer"], result.text, config
    )
    finish_reason = ""
    candidates = result.raw.get("candidates") or []
    if candidates and isinstance(candidates[0], dict):
        finish_reason = str(candidates[0].get("finishReason") or "")
    return {
        "timestamp_utc": utc_now(),
        "item_id": item["source_record_id"],
        "config": config,
        "category": item["category"],
        "question_type": item["question_type"],
        "question": item["question"],
        "gold_answer": item["answer"],
        "normalized_gold_answer": normalize_answer(item["answer"]),
        "retrieved_passage_ids": json.dumps(
            top_ids if config != "C0" else [], ensure_ascii=False
        ),
        "context_tokens_o200k": o200k.count(context),
        "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "cache_key": result.cache_key,
        "model": MODEL,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "thinking_budget": THINKING_BUDGET,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "prompt_tokens_api": usage.input_tokens,
        "output_tokens_api": usage.output_tokens,
        "thinking_tokens_api": usage.thinking_tokens,
        "total_tokens_api": usage.total_tokens,
        "cost_usd_est": round(cost, 10),
        "cached": result.cached,
        "finish_reason": finish_reason,
        "response_text": result.text,
        "normalized_response": score["normalized_response"],
        "abstained": score["abstained"],
        "gold_substring": score["gold_substring"],
        "answer_correct": score["answer_correct"],
        "human_supported": "",
        "human_correct": "",
        "abstain_appropriate": "",
        "error": "empty_response" if not result.text.strip() else "",
    }


def build_cost_payload(
    items: list[dict[str, str]],
    results: list[dict],
    budget: BudgetGuard,
    verification: dict | None,
) -> dict:
    fresh = [row for row in results if not row["cached"]]
    checkpoint_input = sum(int(row["prompt_tokens_api"] or 0) for row in fresh)
    checkpoint_output = sum(int(row["output_tokens_api"] or 0) for row in fresh)
    checkpoint_thinking = sum(
        int(row["thinking_tokens_api"] or 0) for row in fresh
    )
    checkpoint_cost = sum(float(row["cost_usd_est"] or 0) for row in fresh)
    by_config: dict[str, dict] = {}
    for config in CONFIGS:
        config_rows = [row for row in results if row["config"] == config]
        config_fresh = [row for row in config_rows if not row["cached"]]
        by_config[config] = {
            "calls": len(config_fresh),
            "cached": len(config_rows) - len(config_fresh),
            "input_tokens": sum(
                int(row["prompt_tokens_api"] or 0) for row in config_fresh
            ),
            "output_tokens": sum(
                int(row["output_tokens_api"] or 0) for row in config_fresh
            ),
            "thinking_tokens": sum(
                int(row["thinking_tokens_api"] or 0) for row in config_fresh
            ),
            "cost_usd_est": round(
                sum(float(row["cost_usd_est"] or 0) for row in config_fresh),
                10,
            ),
        }
    projection = project_cost(results)
    verification_cost = (
        float(verification["cost_usd_est"]) if verification else 0.0
    )
    return {
        "generated_at": utc_now(),
        "model": MODEL,
        "settings": {
            "temperature": TEMPERATURE,
            "seed": SEED,
            "thinking_budget": THINKING_BUDGET,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "top_k": TOP_K,
            "compression_budget_o200k": COMPRESSION_BUDGET,
            "configs": list(CONFIGS),
            "items": [item["source_record_id"] for item in items],
        },
        "pricing": PRICING,
        "cap_usd": BUDGET_CAP_USD,
        "verification": verification,
        "actual": {
            "results": len(results),
            "fresh_calls": len(fresh),
            "cached_calls": len(results) - len(fresh),
            "checkpoint_input_tokens": checkpoint_input,
            "checkpoint_output_tokens": checkpoint_output,
            "checkpoint_thinking_tokens": checkpoint_thinking,
            "checkpoint_cost_usd_est": round(checkpoint_cost, 10),
            "verification_cost_usd_est": round(verification_cost, 10),
            "total_cost_usd_est": round(checkpoint_cost + verification_cost, 10),
            "budget_guard_cost_usd_est": round(budget.cost, 10),
            "by_config": by_config,
        },
        "projection": projection,
        "paths": {
            "results_csv": str(CSV_PATH.relative_to(PROJECT_ROOT)),
            "contexts_jsonl": str(CONTEXT_PATH.relative_to(PROJECT_ROOT)),
            "state_json": str(STATE_PATH.relative_to(PROJECT_ROOT)),
            "cache_sqlite": str(CACHE_PATH.relative_to(PROJECT_ROOT)),
            "prompts_md": "results/phase5_prompts.md",
        },
        "stop": "Awaiting explicit approval before the 20-item run.",
    }


def render_cost_md(payload: dict) -> str:
    actual = payload["actual"]
    projection = payload["projection"]
    settings = payload["settings"]
    pricing = payload["pricing"]
    lines = [
        "# Phase 5 cost checkpoint",
        "",
        f"- Model: `{payload['model']}`",
        f"- Temperature: {settings['temperature']}; seed: {settings['seed']}; "
        f"thinkingBudget: {settings['thinking_budget']}",
        f"- Retrieval: Phase 3 dense e5-small, top-{settings['top_k']}",
        f"- Compression budget: {settings['compression_budget_o200k']} o200k tokens",
        f"- Items: {', '.join(f'`{rid}`' for rid in settings['items'])}",
        f"- Configs: {', '.join(settings['configs'])}",
        "",
        "## Actual usage",
        "",
        "| metric | value |",
        "|---|---|",
        f"| results | {actual['results']} |",
        f"| fresh calls | {actual['fresh_calls']} |",
        f"| cached calls | {actual['cached_calls']} |",
        f"| checkpoint input tokens | {actual['checkpoint_input_tokens']} |",
        f"| checkpoint output tokens | {actual['checkpoint_output_tokens']} |",
        f"| checkpoint thinking tokens | {actual['checkpoint_thinking_tokens']} |",
        f"| checkpoint cost | ${actual['checkpoint_cost_usd_est']:.8f} |",
        f"| verification cost | ${actual['verification_cost_usd_est']:.8f} |",
        f"| total cost | ${actual['total_cost_usd_est']:.8f} |",
        f"| cap | ${payload['cap_usd']:.2f} |",
        "",
        "## Projection to 80 results",
        "",
        f"- Overall average: ${projection['projected_80_overall_avg_usd']:.8f}",
        f"- Per-config projection: ${projection['projected_80_per_config_usd']:.8f}",
        f"- Conservative upper bound: ${projection['projected_80_upper_usd']:.8f}",
        "",
        f"- Pricing source: {pricing['source']}",
        f"- Pricing consulted: {pricing['consulted']}",
        f"- Pricing note: {pricing['note']}",
        f"- Input: ${pricing['input_per_m_usd']:.2f}/1M tokens; "
        f"output: ${pricing['output_per_m_usd']:.2f}/1M tokens",
        "",
        "## Paths",
        "",
    ]
    for name, path in payload["paths"].items():
        lines.append(f"- {name}: `{path}`")
    lines += [
        "",
        "## Status",
        "",
        "STOP: awaiting explicit approval before the 20-item run.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = load_rows()
    pilot = load_pilot()
    items = select_items(rows, pilot)
    o200k = O200k()
    e5 = E5Encoder()
    rankings, passages, qvec_by_id = retrieve(items, e5)
    contexts_by_item = {
        item["source_record_id"]: build_contexts(
            passages[item["source_record_id"]],
            qvec_by_id[item["source_record_id"]],
            e5,
            o200k,
        )
        for item in items
    }

    if args.dry_run:
        calls = []
        for item in items:
            rid = item["source_record_id"]
            for config in CONFIGS:
                context = contexts_by_item[rid][config]
                prompt = build_prompt(config, item["question"], context)
                calls.append(
                    {
                        "item_id": rid,
                        "config": config,
                        "retrieved_passage_ids": (
                            rankings[rid] if config != "C0" else []
                        ),
                        "context_tokens_o200k": o200k.count(context),
                        "prompt_tokens_o200k": o200k.count(prompt),
                        "prompt_hash": hashlib.sha256(
                            prompt.encode("utf-8")
                        ).hexdigest(),
                        "prompt": prompt,
                        "context": context,
                    }
                )
        write_json(
            DRY_RUN_PATH,
            {
                "generated_at": utc_now(),
                "model": MODEL,
                "settings": {
                    "temperature": TEMPERATURE,
                    "seed": SEED,
                    "thinking_budget": THINKING_BUDGET,
                    "top_k": TOP_K,
                    "compression_budget_o200k": COMPRESSION_BUDGET,
                    "configs": list(CONFIGS),
                    "items": [item["source_record_id"] for item in items],
                },
                "calls": calls,
            },
        )
        print(f"[dry-run] wrote {DRY_RUN_PATH}")
        for call in calls:
            print(
                f"{call['item_id']} {call['config']} "
                f"ctx={call['context_tokens_o200k']} "
                f"prompt={call['prompt_tokens_o200k']}"
            )
        return 0

    client = GeminiClient(cache=SQLiteGeminiCache(CACHE_PATH))
    budget = BudgetGuard(cap=BUDGET_CAP_USD)
    completed: list[dict] = []
    results: list[dict] = []
    verification = None

    write_contexts(items, rankings, contexts_by_item, o200k)
    write_json(STATE_PATH, build_state("running", items, completed, budget, None))

    try:
        verify_prompt = 'Return JSON {"ok":true}.'
        budget.check_before(int(o200k.count(verify_prompt) * 1.5) + 100, 32)
        verify_spec = GeminiCallSpec(
            model=MODEL,
            prompt=verify_prompt,
            temperature=0.0,
            seed=SEED,
            max_output_tokens=32,
            thinking_budget=THINKING_BUDGET,
            response_schema={
                "type": "OBJECT",
                "properties": {"ok": {"type": "BOOLEAN"}},
                "required": ["ok"],
            },
        )
        verify_result = client.generate(verify_spec, use_cache=False)
        verified_payload = parse_json_text(verify_result.text)
        if not isinstance(verified_payload, dict) or not verified_payload.get("ok"):
            raise RuntimeError(
                f"model verification returned unexpected payload: {verify_result.text!r}"
            )
        budget.note(verify_result.usage, verify_result.cached, "model_verification")
        verification = verification_summary(verify_result)
        write_json(
            STATE_PATH,
            build_state("running", items, completed, budget, verification),
        )
        print(
            f"[verify] model={MODEL} ok input={verify_result.usage.input_tokens} "
            f"output={verify_result.usage.output_tokens}",
            flush=True,
        )
    except GeminiAPIError as exc:
        error = safe_error(exc)
        status = (
            "model_error"
            if getattr(exc, "status", None) in {400, 403, 404}
            else "api_error"
        )
        write_json(
            STATE_PATH,
            build_state(status, items, completed, budget, None, error),
        )
        print(f"[stop] model verification failed: {error}")
        return 2
    except BudgetCapRisk as exc:
        write_json(
            STATE_PATH,
            build_state(
                "budget_cap_risk",
                items,
                completed,
                budget,
                None,
                {"message": str(exc)},
            ),
        )
        print(f"[stop] budget cap risk: {exc}")
        return 3
    except Exception as exc:
        error = safe_error(exc)
        write_json(
            STATE_PATH,
            build_state(
                "model_error", items, completed, budget, None, error
            ),
        )
        print(f"[stop] model verification failed: {error}")
        return 2

    try:
        for item in items:
            rid = item["source_record_id"]
            for config in CONFIGS:
                context = contexts_by_item[rid][config]
                prompt = build_prompt(config, item["question"], context)
                row = run_call(
                    client,
                    budget,
                    o200k,
                    item,
                    config,
                    prompt,
                    rankings[rid],
                    context,
                )
                results.append(row)
                completed.append({"item_id": rid, "config": config})
                write_csv(CSV_PATH, results)
                write_json(
                    STATE_PATH,
                    build_state(
                        "running", items, completed, budget, verification
                    ),
                )
                print(
                    f"[call {len(results)}/12] {rid} {config} "
                    f"cached={row['cached']} cost=${row['cost_usd_est']:.8f} "
                    f"total=${budget.cost:.8f}",
                    flush=True,
                )
    except QuotaStop as exc:
        write_json(
            STATE_PATH,
            build_state(
                "quota_exhausted",
                items,
                completed,
                budget,
                verification,
                exc.info,
            ),
        )
        print("[stop] quota/rate limit; state saved.")
        print(json.dumps(exc.info, ensure_ascii=False, indent=2))
        print(
            "Resume: wait for quota reset, then rerun "
            "`.venv/bin/python experiments/phase5_pilot_checkpoint.py`."
        )
        return 2
    except BudgetCapRisk as exc:
        write_json(
            STATE_PATH,
            build_state(
                "budget_cap_risk",
                items,
                completed,
                budget,
                verification,
                {"message": str(exc)},
            ),
        )
        print(f"[stop] budget cap risk: {exc}")
        return 3
    except Exception as exc:
        error = safe_error(exc)
        write_json(
            STATE_PATH,
            build_state(
                "api_error", items, completed, budget, verification, error
            ),
        )
        print(f"[stop] API error: {error}")
        return 4

    write_json(
        STATE_PATH,
        build_state("complete", items, completed, budget, verification),
    )
    cost_payload = build_cost_payload(items, results, budget, verification)
    write_json(COST_PATH, cost_payload)
    COST_MD_PATH.write_text(render_cost_md(cost_payload), encoding="utf-8")
    print(
        json.dumps(
            {
                "actual": cost_payload["actual"],
                "projection": cost_payload["projection"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(
        "[stop] cost checkpoint complete; awaiting explicit approval before "
        "the 20-item run."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
