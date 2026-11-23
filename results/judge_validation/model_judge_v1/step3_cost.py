from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROJECT_ROOT = ROOT / "bangla-rag"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(HERE / "data/tiktoken"))

from phase4_context_compression import O200k  # noqa: E402
from src.batch2_gemini import GeminiAPIError, GeminiClient, SQLiteGeminiCache  # noqa: E402

SEED = 20261112
TEMPERATURE = 0.0
THINKING_BUDGET = 0
SEED_API = SEED
MAX_OUTPUT_TOKENS = 256
MODEL_CANDIDATES = ("gemini-3.6-flash",)
ASSUMED_OUTPUT_TOKENS = 120
PRICING = {
    "source": "https://aistudio.google.com/docs/pricing#gemini-3.6-flash",
    "consulted": "2026-11-23",
    "tier": "Paid Standard",
    "input_per_m_usd": 0.75,
    "output_per_m_usd": 3.75,
    "note": "Prompts <=200k tokens; output price includes thinking tokens. Rates through 2026-12-31.",
}
SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "correct": {"type": "STRING", "enum": ["yes", "partly", "no", "abstained"]},
        "supported": {"type": "STRING", "enum": ["yes", "partly", "no", "n/a"]},
        "abstain_appropriate": {"type": "STRING", "enum": ["yes", "no", "n/a"]},
        "reason": {"type": "STRING"},
    },
    "required": ["correct", "supported", "abstain_appropriate", "reason"],
}


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def safe_error(exc: BaseException) -> dict[str, Any]:
    key = os.environ.get("GEMINI_API_KEY") or ""
    body = str(getattr(exc, "body", "") or "")
    if key:
        body = body.replace(key, "<redacted>")
    return {"type": type(exc).__name__, "status": getattr(exc, "status", None), "body": body[:600]}


def load_rows() -> list[dict[str, str]]:
    with (HERE / "joined_rows.csv").open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def render_prompt(template: str, row: dict[str, str]) -> str:
    return template.format(
        question=row["question"],
        gold_answer=row["gold_answer"],
        context=row["context_sent"] or "NO CONTEXT",
        model_answer=row["model_answer"],
    )


def verify_model(client: GeminiClient) -> dict[str, Any]:
    attempts: list[dict[str, Any]] = []
    for model in MODEL_CANDIDATES:
        try:
            result = client.one_token_verification(model)
            raw = result.raw or {}
            returned = str(raw.get("modelVersion") or "")
            for candidate in raw.get("candidates") or []:
                if isinstance(candidate, dict):
                    returned = str((candidate.get("modelVersion") or ""))
                    if returned:
                        break
            return {
                "status": "verified",
                "requested_candidates": list(MODEL_CANDIDATES),
                "accepted_model": model,
                "returned_model": returned or None,
                "text": result.text,
                "usage": {
                    "input_tokens": result.usage.input_tokens,
                    "output_tokens": result.usage.output_tokens,
                    "thinking_tokens": result.usage.thinking_tokens,
                    "total_tokens": result.usage.total_tokens,
                },
                "attempts": attempts,
            }
        except GeminiAPIError as exc:
            attempts.append({"model": model, **safe_error(exc)})
    return {
        "status": "failed",
        "requested_candidates": list(MODEL_CANDIDATES),
        "attempts": attempts,
    }


def main() -> int:
    if not os.environ.get("GEMINI_API_KEY"):
        print("[stop] GEMINI_API_KEY is not set; no call made")
        return 2

    template = (HERE / "judge_prompt_v1.md").read_text(encoding="utf-8")
    rows = load_rows()
    tune_rows = sorted(
        [r for r in rows if r["split"] == "tune"],
        key=lambda r: (r["source"], r["row_id"]),
    )
    sample_rows = tune_rows[:10]
    tokenizer = O200k()
    sample_prompts = [render_prompt(template, r) for r in sample_rows]
    sample_input_tokens = [tokenizer.count(p) for p in sample_prompts]
    mean_input = sum(sample_input_tokens) / len(sample_input_tokens)

    input_cost_10 = mean_input * 10 / 1e6 * PRICING["input_per_m_usd"]
    output_cost_10 = ASSUMED_OUTPUT_TOKENS * 10 / 1e6 * PRICING["output_per_m_usd"]
    cost_10 = input_cost_10 + output_cost_10
    base_calls = len(rows)
    tuning_worst_calls = 4 * len(tune_rows) + len([r for r in rows if r["split"] == "report"])

    cache = SQLiteGeminiCache(HERE / "judge_cache.sqlite")
    client = GeminiClient(cache=cache, timeout=90)
    verification = verify_model(client)
    write_json(HERE / "model_verification.json", verification)
    if verification["status"] != "verified":
        print("[stop] model verification failed; see model_verification.json")
        return 3

    config = {
        "seed": SEED,
        "api_seed": SEED_API,
        "temperature": TEMPERATURE,
        "thinking_budget": THINKING_BUDGET,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "model_requested": "gemini-3.5-flash (routed to gemini-3.6-flash)",
        "model_accepted": verification["accepted_model"],
        "model_returned": verification["returned_model"],
        "response_schema": SCHEMA,
        "cache_key": ["model", "thinking_budget", "prompt_hash"],
        "cache_path": str((HERE / "judge_cache.sqlite").relative_to(ROOT)),
        "pricing": PRICING,
    }
    write_json(HERE / "judge_config.json", config)

    estimate = {
        "status": "awaiting_go_ahead",
        "model_accepted": verification["accepted_model"],
        "sample_n": len(sample_rows),
        "sample_input_tokens": sample_input_tokens,
        "mean_input_tokens_per_row": round(mean_input, 2),
        "assumed_output_tokens_per_row": ASSUMED_OUTPUT_TOKENS,
        "cost_10_usd": round(cost_10, 8),
        "base_calls": base_calls,
        "projected_base_usd": round(cost_10 / 10 * base_calls, 8),
        "tuning_worst_calls": tuning_worst_calls,
        "projected_worst_usd": round(cost_10 / 10 * tuning_worst_calls, 8),
        "verification_cost_usd": None,
        "pricing": PRICING,
    }
    if verification.get("usage"):
        usage = verification["usage"]
        vcost = (
            int(usage.get("input_tokens") or 0) / 1e6 * PRICING["input_per_m_usd"]
            + int(usage.get("output_tokens") or 0) / 1e6 * PRICING["output_per_m_usd"]
        )
        estimate["verification_cost_usd"] = round(vcost, 8)
    write_json(HERE / "cost_estimate.json", estimate)

    lines = [
        "# Judge model verification and cost estimate", "",
        f"Requested: `gemini-3.5-flash` (routed by Google to `gemini-3.6-flash`); "
        f"accepted: `{verification['accepted_model']}`; "
        f"returned: `{verification.get('returned_model')}`",
        f"Temperature: `{TEMPERATURE}`; thinking budget: `{THINKING_BUDGET}`; "
        f"seed: `{SEED_API}`; max output tokens: `{MAX_OUTPUT_TOKENS}`.", "",
        "| item | value |", "|---|---:|",
        f"| mean input tokens / row (10 tune rows, o200k) | {mean_input:.2f} |",
        f"| assumed output tokens / row | {ASSUMED_OUTPUT_TOKENS} |",
        f"| estimated cost for 10 rows | ${cost_10:.8f} |",
        f"| projected cost, one call per 140 rows | ${estimate['projected_base_usd']:.8f} |",
        f"| projected cost, worst case 4 tune versions + report | ${estimate['projected_worst_usd']:.8f} |",
        f"| verification call cost | ${estimate['verification_cost_usd']:.8f} |", "",
        f"Pricing: {PRICING['source']} (consulted {PRICING['consulted']}); "
        f"${PRICING['input_per_m_usd']:.2f}/1M input, ${PRICING['output_per_m_usd']:.2f}/1M output "
        "including thinking, Paid Standard, prompts <=200k tokens.", "",
        "Only the one-token model verification call has been made. WAITING FOR GO-AHEAD.",
    ]
    (HERE / "cost_estimate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-8:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
