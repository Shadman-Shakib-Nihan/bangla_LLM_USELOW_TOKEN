"""Phase 5 full pilot: 20 items x 4 configs = 80 results."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
load_dotenv(PROJECT_ROOT / ".env")

import phase5_pilot_checkpoint as cp  # noqa: E402

from src.phase5_eval import (  # noqa: E402
    BUDGET_CAP_USD,
    C0_PROMPT,
    CONTEXT_PROMPT,
    NEAR_MATCH_THRESHOLD,
    BudgetCapRisk,
    BudgetGuard,
    near_match_flag,
    near_match_score,
)

RESULTS = PROJECT_ROOT / "results"
CSV_PATH = RESULTS / "phase5_results.csv"
JSON_PATH = RESULTS / "phase5_results.json"
CONTEXT_PATH = RESULTS / "phase5_contexts.jsonl"
STATE_PATH = RESULTS / "phase5_state.json"
CONFIG_PATH = RESULTS / "phase5_config.json"
COST_PATH = RESULTS / "phase5_cost.json"
SUMMARY_CSV_PATH = RESULTS / "phase5_summary.csv"
REPORT_PATH = RESULTS / "phase5_report.md"
CHECKPOINT_COST_PATH = RESULTS / "phase5_cost_checkpoint.json"
ATTEMPTS_PATH = RESULTS / "phase5_attempts.json"
RESUME_COMMAND = ".venv/bin/python experiments/phase5_pilot_full.py"
CALL_DELAY_SECONDS = 5.0

RESULT_FIELDS = cp.RESULT_FIELDS.copy()
_INSERT_AT = RESULT_FIELDS.index("human_supported")
RESULT_FIELDS[_INSERT_AT:_INSERT_AT] = [
    "near_match_flag",
    "near_match_score",
]
SUMMARY_FIELDS = [
    "scope",
    "config",
    "n",
    "answerable_n",
    "unanswerable_n",
    "exact_correct_n",
    "exact_accuracy",
    "abstain_n",
    "abstain_rate",
    "near_match_review_n",
]


def select_items(
    rows: dict[str, dict[str, str]], pilot: list[str]
) -> list[dict[str, str]]:
    missing = [rid for rid in pilot if rid not in rows]
    if missing:
        raise SystemExit(f"pilot ids missing from custom_final.csv: {missing}")
    return [rows[rid] for rid in pilot]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_contexts(
    items: list[dict[str, str]],
    rankings: dict[str, list[str]],
    contexts_by_item: dict[str, dict[str, str]],
    o200k,
) -> None:
    with CONTEXT_PATH.open("w", encoding="utf-8") as fh:
        for item in items:
            rid = item["source_record_id"]
            for config in cp.CONFIGS:
                context = contexts_by_item[rid][config]
                prompt = cp.build_prompt(config, item["question"], context)
                fh.write(
                    json.dumps(
                        {
                            "item_id": rid,
                            "config": config,
                            "category": item["category"],
                            "question_type": item["question_type"],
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


def add_near_match(row: dict) -> dict:
    if row["category"] == "answerable":
        score = near_match_score(row["gold_answer"], row["response_text"])
        row["near_match_score"] = round(score, 4)
        row["near_match_flag"] = near_match_flag(
            row["gold_answer"],
            row["response_text"],
            bool(row["gold_substring"]),
        )
    else:
        row["near_match_score"] = ""
        row["near_match_flag"] = ""
    return row


def metrics_for(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["category"] == "answerable"]
    unanswerable = [r for r in rows if r["category"] != "answerable"]
    exact_correct = sum(1 for r in answerable if r["answer_correct"] is True)
    abstain = sum(1 for r in unanswerable if r["abstained"] is True)
    near = sum(1 for r in answerable if r["near_match_flag"] is True)
    return {
        "n": len(rows),
        "answerable_n": len(answerable),
        "unanswerable_n": len(unanswerable),
        "exact_correct_n": exact_correct if answerable else "",
        "exact_accuracy": (
            round(exact_correct / len(answerable), 4) if answerable else ""
        ),
        "abstain_n": abstain if unanswerable else "",
        "abstain_rate": (
            round(abstain / len(unanswerable), 4) if unanswerable else ""
        ),
        "near_match_review_n": near if answerable else "",
    }


def build_summary(rows: list[dict]) -> list[dict]:
    summary: list[dict] = []
    scopes = [
        ("overall", None),
        ("answerable", "answerable"),
        ("naturally_unanswerable", "naturally_unanswerable"),
        ("removed_evidence", "removed_evidence"),
        ("unanswerable", "unanswerable"),
    ]
    for config in cp.CONFIGS:
        config_rows = [r for r in rows if r["config"] == config]
        for scope, category in scopes:
            if category is None:
                scope_rows = config_rows
            elif category == "unanswerable":
                scope_rows = [
                    r for r in config_rows if r["category"] != "answerable"
                ]
            else:
                scope_rows = [
                    r for r in config_rows if r["category"] == category
                ]
            summary.append(
                {"scope": scope, "config": config, **metrics_for(scope_rows)}
            )
    return summary


def load_checkpoint_total() -> float:
    if not CHECKPOINT_COST_PATH.exists():
        return 0.0
    payload = json.loads(CHECKPOINT_COST_PATH.read_text(encoding="utf-8"))
    return float(payload.get("actual", {}).get("total_cost_usd_est") or 0.0)


def load_prior_attempts() -> list[dict]:
    if not ATTEMPTS_PATH.exists():
        return []
    payload = json.loads(ATTEMPTS_PATH.read_text(encoding="utf-8"))
    return list(payload.get("attempts", []))


def build_cost_payload(
    rows: list[dict],
    budget: BudgetGuard,
    verification: dict | None,
    cache_count: int,
) -> dict:
    fresh = [r for r in rows if not r["cached"]]
    cached = [r for r in rows if r["cached"]]
    checkpoint_items = set(cp.CHECKPOINT_ITEMS)
    checkpoint_cached = [
        r for r in cached if r["item_id"] in checkpoint_items
    ]
    resume_cached = [
        r for r in cached if r["item_id"] not in checkpoint_items
    ]
    run_rows = fresh

    def row_actual_cost(row: dict) -> float:
        if row["cached"]:
            return cp.row_cost(
                row["prompt_tokens_api"],
                row["output_tokens_api"],
                row["thinking_tokens_api"],
            )
        return float(row["cost_usd_est"] or 0)

    run_input = sum(int(r["prompt_tokens_api"] or 0) for r in run_rows)
    run_output = sum(int(r["output_tokens_api"] or 0) for r in run_rows)
    run_thinking = sum(int(r["thinking_tokens_api"] or 0) for r in run_rows)
    run_cost = sum(row_actual_cost(r) for r in run_rows)
    verification_cost = (
        float(verification["cost_usd_est"]) if verification else 0.0
    )
    current_attempt_total = run_cost + verification_cost
    prior_attempts = load_prior_attempts()
    prior_total = sum(
        float(a.get("total_cost_usd_est") or 0) for a in prior_attempts
    )
    run_total = prior_total + current_attempt_total
    checkpoint_total = load_checkpoint_total()
    cumulative = checkpoint_total + run_total

    def bucket(rows_in: list[dict]) -> dict:
        fresh_in = [r for r in rows_in if not r["cached"]]
        resume_in = [
            r
            for r in rows_in
            if r["cached"] and r["item_id"] not in checkpoint_items
        ]
        checkpoint_in = [
            r
            for r in rows_in
            if r["cached"] and r["item_id"] in checkpoint_items
        ]
        run_in = fresh_in
        return {
            "results": len(rows_in),
            "fresh_calls": len(fresh_in),
            "resume_cached_calls": len(resume_in),
            "checkpoint_cached_calls": len(checkpoint_in),
            "cached_calls": len(rows_in) - len(fresh_in),
            "input_tokens": sum(
                int(r["prompt_tokens_api"] or 0) for r in run_in
            ),
            "output_tokens": sum(
                int(r["output_tokens_api"] or 0) for r in run_in
            ),
            "thinking_tokens": sum(
                int(r["thinking_tokens_api"] or 0) for r in run_in
            ),
            "cost_usd_est": round(
                sum(row_actual_cost(r) for r in run_in), 10
            ),
        }

    by_config = {
        config: bucket([r for r in rows if r["config"] == config])
        for config in cp.CONFIGS
    }
    by_category: dict[str, dict] = {}
    for category in (
        "answerable",
        "naturally_unanswerable",
        "removed_evidence",
    ):
        by_category[category] = bucket(
            [r for r in rows if r["category"] == category]
        )
    return {
        "generated_at": cp.utc_now(),
        "model": cp.MODEL,
        "settings": {
            "temperature": cp.TEMPERATURE,
            "seed": cp.SEED,
            "thinking_budget": cp.THINKING_BUDGET,
            "max_output_tokens": cp.MAX_OUTPUT_TOKENS,
            "top_k": cp.TOP_K,
            "compression_budget_o200k": cp.COMPRESSION_BUDGET,
            "configs": list(cp.CONFIGS),
            "items": [r["item_id"] for r in rows if r["config"] == "C0"],
        },
        "pricing": cp.PRICING,
        "cap_usd": BUDGET_CAP_USD,
        "cache": {
            "path": str(cp.CACHE_PATH.relative_to(PROJECT_ROOT)),
            "responses_after_run": cache_count,
            "checkpoint_calls_reused": len(checkpoint_cached),
            "resume_calls_reused": len(resume_cached),
            "cached_calls_reused": len(cached),
        },
        "verification": verification,
        "prior_attempts": prior_attempts,
        "actual": {
            "results": len(rows),
            "fresh_calls": len(fresh),
            "cached_calls": len(cached),
            "checkpoint_calls_reused": len(checkpoint_cached),
            "resume_calls_reused": len(resume_cached),
            "run_input_tokens": run_input,
            "run_output_tokens": run_output,
            "run_thinking_tokens": run_thinking,
            "run_cost_usd_est": round(run_cost, 10),
            "verification_cost_usd_est": round(verification_cost, 10),
            "current_attempt_total_usd_est": round(
                current_attempt_total, 10
            ),
            "prior_attempts_total_usd_est": round(prior_total, 10),
            "run_total_usd_est": round(run_total, 10),
            "checkpoint_total_usd_est": round(checkpoint_total, 10),
            "cumulative_cost_usd_est": round(cumulative, 10),
            "remaining_cap_usd": round(BUDGET_CAP_USD - cumulative, 10),
            "budget_guard_cost_usd_est": round(budget.cost, 10),
            "by_config": by_config,
            "by_category": by_category,
        },
        "paths": {
            "results_csv": str(CSV_PATH.relative_to(PROJECT_ROOT)),
            "results_json": str(JSON_PATH.relative_to(PROJECT_ROOT)),
            "contexts_jsonl": str(CONTEXT_PATH.relative_to(PROJECT_ROOT)),
            "summary_csv": str(SUMMARY_CSV_PATH.relative_to(PROJECT_ROOT)),
            "config_json": str(CONFIG_PATH.relative_to(PROJECT_ROOT)),
            "cost_json": str(COST_PATH.relative_to(PROJECT_ROOT)),
            "report_md": str(REPORT_PATH.relative_to(PROJECT_ROOT)),
            "attempts_json": str(ATTEMPTS_PATH.relative_to(PROJECT_ROOT)),
            "cache_sqlite": str(cp.CACHE_PATH.relative_to(PROJECT_ROOT)),
        },
    }


def build_config(
    items: list[dict[str, str]],
    verification: dict | None,
    cost: dict,
) -> dict:
    return {
        "experiment": "Phase 5 pilot",
        "model": cp.MODEL,
        "settings": {
            "temperature": cp.TEMPERATURE,
            "seed": cp.SEED,
            "thinking_budget": cp.THINKING_BUDGET,
            "max_output_tokens": cp.MAX_OUTPUT_TOKENS,
            "top_k": cp.TOP_K,
            "compression_budget_o200k": cp.COMPRESSION_BUDGET,
            "configs": list(cp.CONFIGS),
            "items": [item["source_record_id"] for item in items],
        },
        "prompts": {
            "C0": C0_PROMPT,
            "C1_C3": CONTEXT_PROMPT,
        },
        "retrieval": {
            "source": "Phase 3 dense e5-small artifacts",
            "model": "intfloat/multilingual-e5-small",
            "query_prefix": "query: ",
            "passage_prefix": "passage: ",
            "index": "FAISS IndexFlatIP over corpus units",
            "units": 104045,
            "dim": 384,
            "top_k": cp.TOP_K,
            "gold_leakage": False,
        },
        "compression": {
            "C1": "M0 no compression, top-5 passages",
            "C2": "M1 hard o200k token budget 256",
            "C3": "M2 extractive e5 sentence selection, o200k budget 256",
        },
        "scoring": {
            "accuracy_metric": "exact normalized gold substring",
            "normalization": (
                "Unicode NFC, Bangla digits -> ASCII digits, lowercase, "
                "punctuation -> space, whitespace collapse"
            ),
            "answerable": "gold substring in response and not abstained",
            "unanswerable": "abstention only; answer_correct left blank",
            "human_columns": [
                "human_supported",
                "human_correct",
                "abstain_appropriate",
            ],
        },
        "near_match": {
            "column": "near_match_flag",
            "score_column": "near_match_score",
            "threshold": NEAR_MATCH_THRESHOLD,
            "method": (
                "best difflib.SequenceMatcher ratio between normalized gold "
                "and contiguous whitespace-token response windows sized "
                "gold_words-1..gold_words+2, plus the whole response"
            ),
            "counted_in_accuracy": False,
            "scope": "answerable near misses only; exact containment is false",
        },
        "pricing": cp.PRICING,
        "cap_usd": BUDGET_CAP_USD,
        "cache": cost["cache"],
        "verification": verification,
        "cost": cost,
        "data_integrity": {
            "custom_final_csv_modified": False,
            "datasets_modified": False,
            "embeddings_modified": False,
            "indexes_modified": False,
            "phase3_phase4_artifacts_modified": False,
            "configs_added": False,
            "items_added": False,
        },
    }


def md_table(header: list[str], rows: list[list]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def render_report(
    summary: list[dict],
    results: list[dict],
    cost: dict,
    config: dict,
) -> str:
    settings = config["settings"]
    actual = cost["actual"]
    overall = [r for r in summary if r["scope"] == "overall"]
    answerable = [r for r in summary if r["scope"] == "answerable"]
    naturally = [
        r for r in summary if r["scope"] == "naturally_unanswerable"
    ]
    removed = [r for r in summary if r["scope"] == "removed_evidence"]
    near = [r for r in results if r["near_match_flag"] is True]

    lines = [
        "# Phase 5 pilot report",
        "",
        f"- Model: `{config['model']}`",
        f"- Temperature: {settings['temperature']}; seed: {settings['seed']}; "
        f"thinkingBudget: {settings['thinking_budget']}",
        f"- Retrieval: Phase 3 dense e5-small, top-{settings['top_k']}",
        f"- Compression budget: {settings['compression_budget_o200k']} o200k tokens",
        f"- Configs: {', '.join(settings['configs'])}",
        f"- Items: {len(settings['items'])}",
        f"- Cap: ${config['cap_usd']:.2f}",
        "",
        "## Summary (exact containment only)",
        "",
        md_table(
            [
                "config",
                "n",
                "answerable",
                "exact correct",
                "exact accuracy",
                "unanswerable",
                "abstained",
                "abstain rate",
                "near-match review",
            ],
            [
                [
                    r["config"],
                    r["n"],
                    r["answerable_n"],
                    r["exact_correct_n"],
                    r["exact_accuracy"],
                    r["unanswerable_n"],
                    r["abstain_n"],
                    r["abstain_rate"],
                    r["near_match_review_n"],
                ]
                for r in overall
            ],
        ),
        "",
        "## Answerable exact accuracy",
        "",
        md_table(
            ["config", "n", "exact correct", "exact accuracy", "near-match review"],
            [
                [
                    r["config"],
                    r["n"],
                    r["exact_correct_n"],
                    r["exact_accuracy"],
                    r["near_match_review_n"],
                ]
                for r in answerable
            ],
        ),
        "",
        "## Unanswerable abstention",
        "",
        "### Naturally unanswerable",
        "",
        md_table(
            ["config", "n", "abstained", "abstain rate"],
            [
                [r["config"], r["n"], r["abstain_n"], r["abstain_rate"]]
                for r in naturally
            ],
        ),
        "",
        "### Removed evidence",
        "",
        md_table(
            ["config", "n", "abstained", "abstain rate"],
            [
                [r["config"], r["n"], r["abstain_n"], r["abstain_rate"]]
                for r in removed
            ],
        ),
        "",
        "## Near-match review flags (not counted in accuracy)",
        "",
        f"- Threshold: `{config['near_match']['threshold']}`",
        f"- Method: {config['near_match']['method']}",
        f"- Flagged rows: {len(near)}",
        "",
    ]
    if near:
        lines += [
            md_table(
                [
                    "item_id",
                    "config",
                    "category",
                    "gold",
                    "response",
                    "score",
                    "exact correct",
                ],
                [
                    [
                        r["item_id"],
                        r["config"],
                        r["category"],
                        r["gold_answer"],
                        r["response_text"],
                        r["near_match_score"],
                        r["answer_correct"],
                    ]
                    for r in near
                ],
            ),
            "",
        ]
    else:
        lines += ["No near-match flags.", ""]
    lines += [
        "## Cost",
        "",
        md_table(
            ["metric", "value"],
            [
                ["results", actual["results"]],
                ["fresh calls", actual["fresh_calls"]],
                [
                    "checkpoint calls reused",
                    actual["checkpoint_calls_reused"],
                ],
                ["resume calls reused", actual["resume_calls_reused"]],
                ["total cached calls reused", actual["cached_calls"]],
                ["current attempt input tokens", actual["run_input_tokens"]],
                ["current attempt output tokens", actual["run_output_tokens"]],
                [
                    "current attempt thinking tokens",
                    actual["run_thinking_tokens"],
                ],
                [
                    "current attempt call cost",
                    f"${actual['run_cost_usd_est']:.8f}",
                ],
                [
                    "current attempt verification",
                    f"${actual['verification_cost_usd_est']:.8f}",
                ],
                [
                    "current attempt total",
                    f"${actual['current_attempt_total_usd_est']:.8f}",
                ],
            ]
            + (
                [
                    [
                        "prior interrupted attempt total",
                        f"${actual['prior_attempts_total_usd_est']:.8f}",
                    ],
                    [
                        "all run attempts total",
                        f"${actual['run_total_usd_est']:.8f}",
                    ],
                ]
                if actual.get("prior_attempts_total_usd_est", 0) > 0
                else [
                    [
                        "run total",
                        f"${actual['run_total_usd_est']:.8f}",
                    ]
                ]
            )
            + [
                [
                    "checkpoint total (already spent)",
                    f"${actual['checkpoint_total_usd_est']:.8f}",
                ],
                [
                    "cumulative cost",
                    f"${actual['cumulative_cost_usd_est']:.8f}",
                ],
                ["remaining cap", f"${actual['remaining_cap_usd']:.8f}"],
            ],
        ),
        "",
        f"- Pricing source: {config['pricing']['source']}",
        f"- Pricing consulted: {config['pricing']['consulted']}",
        f"- Input: ${config['pricing']['input_per_m_usd']:.2f}/1M tokens; "
        f"output: ${config['pricing']['output_per_m_usd']:.2f}/1M tokens",
        "",
        "## Scoring notes",
        "",
        "- Accuracy is exact normalized gold-substring containment only; no fuzzy "
        "matching is used in the accuracy columns.",
        "- `near_match_flag` is a review aid and is not counted in accuracy.",
        "- For unanswerable items, only abstention is scored; `answer_correct` is "
        "left blank.",
        "- Human review columns are left empty.",
        "",
        "## Outputs",
        "",
    ]
    for name, path in cost["paths"].items():
        lines.append(f"- {name}: `{path}`")
    lines += [
        "",
        "## Reproduce",
        "",
        "```bash",
        f"cd {PROJECT_ROOT}",
        RESUME_COMMAND,
        "```",
        "",
        "## Environment",
        "",
        "- macOS Apple Silicon OpenMP fix: FAISS and scikit-learn bundled "
        "`libomp.dylib` are symlinked to PyTorch's single `libomp.dylib`.",
        "",
    ]
    return "\n".join(lines)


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
        "generated_at": cp.utc_now(),
        "model": cp.MODEL,
        "settings": {
            "temperature": cp.TEMPERATURE,
            "seed": cp.SEED,
            "thinking_budget": cp.THINKING_BUDGET,
            "max_output_tokens": cp.MAX_OUTPUT_TOKENS,
            "top_k": cp.TOP_K,
            "compression_budget_o200k": cp.COMPRESSION_BUDGET,
            "configs": list(cp.CONFIGS),
            "items": [item["source_record_id"] for item in items],
            "near_match_threshold": NEAR_MATCH_THRESHOLD,
        },
        "pricing": cp.PRICING,
        "cap_usd": BUDGET_CAP_USD,
        "verification": verification,
        "completed": completed,
        "completed_count": len(completed),
        "total_expected": len(items) * len(cp.CONFIGS),
        "budget": budget.summary(),
        "error": error,
        "resume_command": RESUME_COMMAND,
        "resume_instructions": (
            "Rerun the resume command. Completed calls are reused from "
            "data/cache/phase5_gemini.sqlite; results already written to "
            "results/phase5_results.csv. Do not retry automatically while "
            "quota is exhausted."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = cp.load_rows()
    pilot = cp.load_pilot()
    items = select_items(rows, pilot)
    o200k = cp.O200k()
    e5 = cp.E5Encoder()
    rankings, passages, qvec_by_id = cp.retrieve(items, e5)
    contexts_by_item = {
        item["source_record_id"]: cp.build_contexts(
            passages[item["source_record_id"]],
            qvec_by_id[item["source_record_id"]],
            e5,
            o200k,
        )
        for item in items
    }

    if args.dry_run:
        payload = {
            "generated_at": cp.utc_now(),
            "model": cp.MODEL,
            "items": [item["source_record_id"] for item in items],
            "calls": [],
        }
        for item in items:
            rid = item["source_record_id"]
            for config in cp.CONFIGS:
                context = contexts_by_item[rid][config]
                prompt = cp.build_prompt(config, item["question"], context)
                payload["calls"].append(
                    {
                        "item_id": rid,
                        "config": config,
                        "category": item["category"],
                        "retrieved_passage_ids": (
                            rankings[rid] if config != "C0" else []
                        ),
                        "context_tokens_o200k": o200k.count(context),
                        "prompt_tokens_o200k": o200k.count(prompt),
                        "prompt_hash": hashlib.sha256(
                            prompt.encode("utf-8")
                        ).hexdigest(),
                    }
                )
        dry_path = RESULTS / "phase5_dry_run.json"
        dry_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[dry-run] wrote {dry_path}")
        print(f"[dry-run] calls={len(payload['calls'])}")
        return 0

    client = cp.GeminiClient(cache=cp.SQLiteGeminiCache(cp.CACHE_PATH))
    budget = BudgetGuard(cap=BUDGET_CAP_USD)
    completed: list[dict] = []
    results: list[dict] = []
    verification = None

    write_contexts(items, rankings, contexts_by_item, o200k)
    cp.write_json(
        STATE_PATH,
        build_state("running", items, completed, budget, None),
    )

    try:
        verify_prompt = 'Return JSON {"ok":true}.'
        budget.check_before(int(o200k.count(verify_prompt) * 1.5) + 100, 32)
        verify_spec = cp.GeminiCallSpec(
            model=cp.MODEL,
            prompt=verify_prompt,
            temperature=0.0,
            seed=cp.SEED,
            max_output_tokens=32,
            thinking_budget=cp.THINKING_BUDGET,
            response_schema={
                "type": "OBJECT",
                "properties": {"ok": {"type": "BOOLEAN"}},
                "required": ["ok"],
            },
        )
        verify_result = client.generate(verify_spec, use_cache=False)
        verified_payload = cp.parse_json_text(verify_result.text)
        if not isinstance(verified_payload, dict) or not verified_payload.get("ok"):
            raise RuntimeError(
                f"model verification returned unexpected payload: "
                f"{verify_result.text!r}"
            )
        budget.note(verify_result.usage, verify_result.cached, "model_verification")
        verification = cp.verification_summary(verify_result)
        cp.write_json(
            STATE_PATH,
            build_state("running", items, completed, budget, verification),
        )
        print(
            f"[verify] model={cp.MODEL} ok input={verify_result.usage.input_tokens} "
            f"output={verify_result.usage.output_tokens}",
            flush=True,
        )
    except cp.GeminiAPIError as exc:
        error = cp.safe_error(exc)
        kind = cp.classify_gemini_error(exc)
        status = (
            "quota_exhausted"
            if kind in {"daily_quota_exhausted", "rate_limit"}
            else (
                "model_error"
                if getattr(exc, "status", None) in {400, 403, 404}
                else "api_error"
            )
        )
        cp.write_json(
            STATE_PATH,
            build_state(status, items, completed, budget, None, error),
        )
        print(f"[stop] model verification failed: {error}")
        print(f"Resume: {RESUME_COMMAND}")
        return 2
    except BudgetCapRisk as exc:
        cp.write_json(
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
        print(f"Resume: {RESUME_COMMAND}")
        return 3
    except Exception as exc:
        error = cp.safe_error(exc)
        cp.write_json(
            STATE_PATH,
            build_state(
                "model_error", items, completed, budget, None, error
            ),
        )
        print(f"[stop] model verification failed: {error}")
        print(f"Resume: {RESUME_COMMAND}")
        return 2

    total = len(items) * len(cp.CONFIGS)
    try:
        for item in items:
            rid = item["source_record_id"]
            for config in cp.CONFIGS:
                context = contexts_by_item[rid][config]
                prompt = cp.build_prompt(config, item["question"], context)
                row = cp.run_call(
                    client,
                    budget,
                    o200k,
                    item,
                    config,
                    prompt,
                    rankings[rid],
                    context,
                    retry_transient=False,
                )
                add_near_match(row)
                results.append(row)
                completed.append({"item_id": rid, "config": config})
                write_csv(CSV_PATH, results)
                cp.write_json(
                    STATE_PATH,
                    build_state(
                        "running", items, completed, budget, verification
                    ),
                )
                print(
                    f"[call {len(results)}/{total}] {rid} {config} "
                    f"cached={row['cached']} cost=${row['cost_usd_est']:.8f} "
                    f"near={row['near_match_flag']} total=${budget.cost:.8f}",
                    flush=True,
                )
                if not row["cached"]:
                    time.sleep(CALL_DELAY_SECONDS)
    except cp.QuotaStop as exc:
        cp.write_json(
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
        print(f"Resume: {RESUME_COMMAND}")
        return 2
    except BudgetCapRisk as exc:
        cp.write_json(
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
        print(f"Resume: {RESUME_COMMAND}")
        return 3
    except Exception as exc:
        error = cp.safe_error(exc)
        cp.write_json(
            STATE_PATH,
            build_state(
                "api_error",
                items,
                completed,
                budget,
                verification,
                error,
            ),
        )
        print(f"[stop] API error: {error}")
        print(f"Resume: {RESUME_COMMAND}")
        return 4

    cp.write_json(
        STATE_PATH,
        build_state("complete", items, completed, budget, verification),
    )
    summary = build_summary(results)
    write_summary_csv(SUMMARY_CSV_PATH, summary)
    cache_count = client.cache.count()
    cost = build_cost_payload(results, budget, verification, cache_count)
    config = build_config(items, verification, cost)
    cp.write_json(COST_PATH, cost)
    cp.write_json(CONFIG_PATH, config)
    cp.write_json(
        JSON_PATH,
        {
            "config": config,
            "summary": summary,
            "results": results,
        },
    )
    REPORT_PATH.write_text(
        render_report(summary, results, cost, config), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "results": len(results),
                "summary_rows": len(summary),
                "near_match_review": sum(
                    1 for r in results if r["near_match_flag"] is True
                ),
                "cost": cost["actual"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print("[done] Phase 5 pilot outputs written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
