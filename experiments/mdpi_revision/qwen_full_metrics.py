"""Full-275 Qwen vs Gemini metrics for the MDPI revision."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from common import OUT_ROOT, ROOT, read_json, read_jsonl, utc_now, write_json  # noqa: E402
from finalize_revision import (  # noqa: E402
    ARMS,
    GEN_GEMINI,
    GEN_QWEN,
    JUDGE_GEMINI,
    RESAMPLES,
    paired_bootstrap_delta,
    rate,
)
from src.phase5_eval import normalize_answer  # noqa: E402

FINAL_RUN = ROOT / "results" / "final_run"
GEMINI_GENERATION_PATHS = (
    FINAL_RUN / "stage0_generations.jsonl",
    FINAL_RUN / "stage1_generations.jsonl",
)
GEMINI_JUDGMENT_PATHS = (
    FINAL_RUN / "stage0_judgments.jsonl",
    FINAL_RUN / "stage1_judgments.jsonl",
)
QWEN_GENERATION_PATH = OUT_ROOT / "checkpoints" / "generations.jsonl"
QWEN_JUDGMENT_PATH = OUT_ROOT / "checkpoints" / "judges.jsonl"
FINAL_RUN_CONFIG_PATH = ROOT / "results" / "final_plan" / "final_run_config.json"
QWEN_FULL_EXPERIMENT = "exp3_groq_full275"
QWEN_SUBSET_EXPERIMENT = "exp3_groq_subset"
DEFAULT_OUTPUT_PATH = OUT_ROOT / "qwen_full_275_metrics.json"

ANSWERABLE_METRICS = ("strict", "lenient", "exact_containment", "abstained")
UNANSWERABLE_METRICS = ("appropriate_abstention", "abstained")


def _key(item_id: str, arm_id: str) -> tuple[str, str]:
    return (item_id, arm_id)


def _key_label(key: tuple[str, str]) -> str:
    item_id, arm_id = key
    return f"{arm_id}|{item_id}"


def _latest_by_call_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        call_id = row.get("call_id")
        if call_id:
            latest[str(call_id)] = row
    return latest


def load_gemini() -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    generations: dict[tuple[str, str], dict[str, Any]] = {}
    for path in GEMINI_GENERATION_PATHS:
        for row in read_jsonl(path):
            if row.get("arm_id") in ARMS and row.get("item_id"):
                generations[_key(str(row["item_id"]), str(row["arm_id"]))] = row
    judgments: dict[tuple[str, str], dict[str, Any]] = {}
    for path in GEMINI_JUDGMENT_PATHS:
        for row in read_jsonl(path):
            if row.get("arm_id") in ARMS and row.get("item_id"):
                judgments[_key(str(row["item_id"]), str(row["arm_id"]))] = row
    return generations, judgments


def load_qwen() -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    latest_generations = _latest_by_call_id(read_jsonl(QWEN_GENERATION_PATH))
    generations: dict[tuple[str, str], dict[str, Any]] = {}
    for row in latest_generations.values():
        if row.get("provider") != "groq":
            continue
        if row.get("model") != GEN_QWEN:
            continue
        if row.get("status") != "ok":
            continue
        if not str(row.get("text") or "").strip():
            continue
        if row.get("arm_id") not in ARMS:
            continue
        key = _key(str(row["item_id"]), str(row["arm_id"]))
        previous = generations.get(key)
        if previous is None or row.get("experiment") == QWEN_FULL_EXPERIMENT:
            generations[key] = row

    latest_judgments = _latest_by_call_id(read_jsonl(QWEN_JUDGMENT_PATH))
    judgments: dict[tuple[str, str], dict[str, Any]] = {}
    for row in latest_judgments.values():
        if row.get("status") != "ok":
            continue
        if not row.get("judge_parse_ok"):
            continue
        generation_call_id = row.get("generation_call_id")
        if not generation_call_id:
            continue
        generation = latest_generations.get(str(generation_call_id))
        if generation is None:
            continue
        key = _key(str(generation["item_id"]), str(generation["arm_id"]))
        judgments[key] = row
    return generations, judgments


def _label(row: dict[str, Any] | None, field: str) -> str:
    if not row:
        return ""
    value = row.get(field)
    if value in (None, ""):
        labels = row.get("labels")
        if isinstance(labels, dict):
            value = labels.get(field)
    return str(value or "").strip().lower()


def _exact_containment(text: str, gold_answer: str, answerable: bool) -> bool:
    if not answerable:
        return False
    answer_norm = normalize_answer(text)
    gold_norm = normalize_answer(gold_answer)
    return bool(answer_norm and gold_norm and gold_norm in answer_norm)


def build_records(
    generations: dict[tuple[str, str], dict[str, Any]],
    judgments: dict[tuple[str, str], dict[str, Any]],
    *,
    generator: str,
    model: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for key, generation in generations.items():
        judgment = judgments.get(key)
        item_id, arm_id = key
        category = str(generation.get("category") or "")
        text = str(generation.get("text") or "")
        gold_answer = str(generation.get("gold_answer") or "")
        usage = generation.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        correct = _label(judgment, "correct")
        abstain_appropriate = _label(judgment, "abstain_appropriate")
        supported = _label(judgment, "supported")
        answerable = category == "answerable"
        record = {
            "generator": generator,
            "model": model,
            "item_id": item_id,
            "arm_id": arm_id,
            "category": category,
            "answerable": answerable,
            "text": text,
            "gold_answer": gold_answer,
            "judge_ok": judgment is not None,
            "correct": correct,
            "supported": supported,
            "abstain_appropriate": abstain_appropriate,
            "prompt_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "latency_ms": generation.get("latency_ms"),
            "context_tokens": generation.get("context_tokens"),
            "strict": int(correct == "yes") if answerable else None,
            "lenient": int(correct in {"yes", "partly"}) if answerable else None,
            "exact_containment": (
                int(_exact_containment(text, gold_answer, answerable))
                if answerable
                else None
            ),
            "abstained": int(correct == "abstained"),
            "appropriate_abstention": (
                int(correct == "abstained" or abstain_appropriate == "yes")
                if not answerable
                else None
            ),
        }
        records.append(record)
    return records


def _mean(values: list[Any]) -> float | None:
    numeric = [
        float(value)
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    if not numeric:
        return None
    return round(sum(numeric) / len(numeric), 3)


def summarize(
    records: list[dict[str, Any]],
    *,
    answerable: bool,
    metrics: tuple[str, ...],
) -> dict[str, Any]:
    groups = list(ARMS) + ["all_arms"]
    output: dict[str, Any] = {}
    for arm_id in groups:
        rows = [
            row
            for row in records
            if (arm_id == "all_arms" or row["arm_id"] == arm_id)
            and bool(row["answerable"]) == answerable
        ]
        entry: dict[str, Any] = {"n": len(rows)}
        for metric in metrics:
            values = [row[metric] for row in rows if row.get(metric) is not None]
            entry[metric] = rate(sum(int(value) for value in values), len(values))
        entry["mean_prompt_tokens"] = _mean([row["prompt_tokens"] for row in rows])
        entry["mean_output_tokens"] = _mean([row["output_tokens"] for row in rows])
        entry["mean_latency_ms"] = _mean([row["latency_ms"] for row in rows])
        entry["mean_context_tokens"] = _mean([row["context_tokens"] for row in rows])
        output[arm_id] = entry
    return output


def _index(
    records: list[dict[str, Any]], *, answerable: bool
) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (row["arm_id"], row["item_id"]): row
        for row in records
        if bool(row["answerable"]) == answerable
    }


def paired_deltas(
    qwen_records: list[dict[str, Any]],
    gemini_records: list[dict[str, Any]],
    *,
    answerable: bool,
    metrics: tuple[str, ...],
    resamples: int,
) -> dict[str, Any]:
    qwen_index = _index(qwen_records, answerable=answerable)
    gemini_index = _index(gemini_records, answerable=answerable)
    groups = list(ARMS) + ["all_arms"]
    output: dict[str, Any] = {}
    for arm_id in groups:
        entry: dict[str, Any] = {}
        for metric in metrics:
            pairs: list[tuple[int, int]] = []
            for key in sorted(qwen_index):
                if arm_id != "all_arms" and key[0] != arm_id:
                    continue
                if key not in gemini_index:
                    continue
                qwen_value = qwen_index[key].get(metric)
                gemini_value = gemini_index[key].get(metric)
                if qwen_value is None or gemini_value is None:
                    continue
                pairs.append((int(qwen_value), int(gemini_value)))
            entry[metric] = paired_bootstrap_delta(pairs, resamples=resamples)
        output[arm_id] = entry
    return output


def _missing_keys(
    expected: set[tuple[str, str]],
    present: set[tuple[str, str]],
) -> list[str]:
    return sorted(_key_label(key) for key in expected - present)


def build_metrics(*, resamples: int = RESAMPLES) -> dict[str, Any]:
    gemini_generations, gemini_judgments = load_gemini()
    qwen_generations, qwen_judgments = load_qwen()

    gemini_records = build_records(
        gemini_generations,
        gemini_judgments,
        generator="gemini",
        model=GEN_GEMINI,
    )
    qwen_records = build_records(
        qwen_generations,
        qwen_judgments,
        generator="qwen",
        model=GEN_QWEN,
    )

    expected = set(gemini_generations)
    gemini_judged = set(gemini_generations) & set(gemini_judgments)
    qwen_judged = set(qwen_generations) & set(qwen_judgments)

    item_categories = {
        key[0]: str(row.get("category") or "")
        for key, row in gemini_generations.items()
    }
    category_counts = Counter(item_categories.values())
    answerable_items = category_counts.get("answerable", 0)
    total_items = len(item_categories)

    final_run_config = read_json(FINAL_RUN_CONFIG_PATH)
    judge_config = final_run_config.get("judge", {})
    frozen_prompt_path = ROOT / str(
        judge_config.get(
            "prompt_file",
            "results/judge_validation/model_judge_v1/judge_prompt_FROZEN.md",
        )
    )
    frozen_prompt_sha = judge_config.get("prompt_sha256")
    if frozen_prompt_path.exists():
        from common import sha256_text

        frozen_prompt_sha = sha256_text(frozen_prompt_path.read_text(encoding="utf-8"))

    answerable_gemini = summarize(
        gemini_records, answerable=True, metrics=ANSWERABLE_METRICS
    )
    answerable_qwen = summarize(
        qwen_records, answerable=True, metrics=ANSWERABLE_METRICS
    )
    unanswerable_gemini = summarize(
        gemini_records, answerable=False, metrics=UNANSWERABLE_METRICS
    )
    unanswerable_qwen = summarize(
        qwen_records, answerable=False, metrics=UNANSWERABLE_METRICS
    )

    complete = not (
        expected - set(qwen_generations)
        or expected - qwen_judged
        or expected - set(gemini_generations)
        or expected - gemini_judged
    )

    return {
        "generated_at_utc": utc_now(),
        "resamples": resamples,
        "scope": {
            "split": "test",
            "split_path": "bangla-rag/data/splits_v3b/test.json",
            "n_items": total_items,
            "answerable_items": answerable_items,
            "unanswerable_items": total_items - answerable_items,
            "arms": list(ARMS),
            "expected_arm_item_pairs": len(expected),
        },
        "models": {
            "gemini_generator": GEN_GEMINI,
            "qwen_generator": GEN_QWEN,
            "judge": judge_config.get("model", JUDGE_GEMINI),
        },
        "judge": {
            "prompt_path": str(frozen_prompt_path.relative_to(ROOT)),
            "prompt_sha256": frozen_prompt_sha,
            "temperature": judge_config.get("temperature", 0.0),
            "api_seed": judge_config.get("api_seed"),
            "max_output_tokens": judge_config.get("max_output_tokens", 256),
            "note": (
                "Frozen judge prompt; judge_prompt_v2.md is an earlier prompt "
                "with different label rules and is not the prompt used for "
                "the existing Gemini or Qwen labels."
            ),
        },
        "counts": {
            "gemini": {
                "generations": len(gemini_generations),
                "judgments": len(gemini_judged),
                "missing_generations": _missing_keys(
                    expected, set(gemini_generations)
                ),
                "missing_judgments": _missing_keys(expected, gemini_judged),
            },
            "qwen": {
                "generations": len(qwen_generations),
                "judgments": len(qwen_judged),
                "missing_generations": _missing_keys(
                    expected, set(qwen_generations)
                ),
                "missing_judgments": _missing_keys(expected, qwen_judged),
            },
        },
        "complete": complete,
        "answerable": {
            "gemini": answerable_gemini,
            "qwen": answerable_qwen,
            "paired_delta_qwen_minus_gemini": paired_deltas(
                qwen_records,
                gemini_records,
                answerable=True,
                metrics=ANSWERABLE_METRICS,
                resamples=resamples,
            ),
        },
        "unanswerable": {
            "gemini": unanswerable_gemini,
            "qwen": unanswerable_qwen,
            "paired_delta_qwen_minus_gemini": paired_deltas(
                qwen_records,
                gemini_records,
                answerable=False,
                metrics=UNANSWERABLE_METRICS,
                resamples=resamples,
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    metrics = build_metrics(resamples=args.resamples)
    if args.plan_only:
        print(json.dumps(metrics["counts"], indent=2))
        print(f"[plan-only] complete={metrics['complete']}")
        return 0
    write_json(args.output, metrics)
    print(
        "[metrics] "
        f"complete={metrics['complete']} "
        f"qwen_generations={metrics['counts']['qwen']['generations']}/"
        f"{metrics['scope']['expected_arm_item_pairs']} "
        f"qwen_judgments={metrics['counts']['qwen']['judgments']}"
    )
    print(f"[metrics] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
