"""Answer-evidence recall and judged-answer metrics for M3/M4 baselines."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    CONTEXTS_PATH,
    OUT_ROOT,
    ROOT,
    answerable_rows,
    item_rows,
    read_jsonl,
    utc_now,
    write_json,
)
from finalize_revision import RESAMPLES, SEED, rate  # noqa: E402
from src.compression import contains_answer  # noqa: E402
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
CHECKPOINT_DIR = OUT_ROOT / "checkpoints"
GENERATION_PATH = CHECKPOINT_DIR / "generations.jsonl"
JUDGE_PATH = CHECKPOINT_DIR / "judges.jsonl"
CACHE_PATH = SCRIPT_DIR / "cache" / "baseline_contexts.jsonl"
PHASE4_SPLIT = ROOT / "bangla-rag" / "results" / "phase4_tydi_split.json"
PHASE4_PER_QUERY = ROOT / "bangla-rag" / "results" / "phase4_per_query_metrics.jsonl"
DEFAULT_OUTPUT_PATH = OUT_ROOT / "rerank_llmlingua_metrics.json"
EXPERIMENT = "exp4_gemini_baselines"
ARMS = ("M1_B512", "M3_BGERerank_B512", "M4_LLMLingua2_B512")
NEW_ARMS = ("M3_BGERerank_B512", "M4_LLMLingua2_B512")
ANSWERABLE_METRICS = ("strict", "lenient", "exact_containment")
UNANSWERABLE_METRICS = ("appropriate_abstention", "abstained")


def _latest(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        call_id = row.get("call_id")
        if call_id:
            latest[str(call_id)] = row
    return latest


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


def _record(
    generation: dict[str, Any],
    judgment: dict[str, Any] | None,
    *,
    arm_id: str,
) -> dict[str, Any]:
    item_id = str(generation.get("item_id"))
    category = str(generation.get("category") or "")
    text = str(generation.get("text") or "")
    gold_answer = str(generation.get("gold_answer") or "")
    answerable = category == "answerable"
    correct = _label(judgment, "correct")
    supported = _label(judgment, "supported")
    abstain_appropriate = _label(judgment, "abstain_appropriate")
    usage = generation.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    return {
        "item_id": item_id,
        "arm_id": arm_id,
        "category": category,
        "answerable": answerable,
        "text": text,
        "gold_answer": gold_answer,
        "correct": correct,
        "supported": supported,
        "abstain_appropriate": abstain_appropriate,
        "context_tokens": generation.get("context_tokens"),
        "prompt_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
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


def _generation_maps() -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    generations: dict[tuple[str, str], dict[str, Any]] = {}
    judgments: dict[tuple[str, str], dict[str, Any]] = {}
    for path in GEMINI_GENERATION_PATHS:
        for row in read_jsonl(path):
            if row.get("arm_id") != "M1_B512" or not row.get("item_id"):
                continue
            generations[(str(row["arm_id"]), str(row["item_id"]))] = row
    for path in GEMINI_JUDGMENT_PATHS:
        for row in read_jsonl(path):
            if row.get("arm_id") != "M1_B512" or not row.get("item_id"):
                continue
            judgments[(str(row["arm_id"]), str(row["item_id"]))] = row
    return generations, judgments


def _checkpoint_maps() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    latest_generations = _latest(read_jsonl(GENERATION_PATH))
    latest_judgments = _latest(read_jsonl(JUDGE_PATH))
    return latest_generations, latest_judgments


def _generation_records() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    generation_counts = {arm: 0 for arm in ARMS}
    judgment_counts = {arm: 0 for arm in ARMS}

    gemini_generations, gemini_judgments = _generation_maps()
    for (arm_id, item_id), generation in gemini_generations.items():
        if not str(generation.get("text") or "").strip():
            continue
        if generation.get("parse_ok") is False:
            continue
        generation_counts[arm_id] = generation_counts.get(arm_id, 0) + 1
        judge = gemini_judgments.get((arm_id, item_id))
        if judge is None or judge.get("parse_ok") is False:
            continue
        judgment_counts[arm_id] = judgment_counts.get(arm_id, 0) + 1
        records.append(_record(generation, judge, arm_id=arm_id))

    latest_generations, _ = _checkpoint_maps()
    judges_by_generation: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(JUDGE_PATH):
        if row.get("experiment") != EXPERIMENT:
            continue
        generation_call_id = row.get("generation_call_id")
        if generation_call_id:
            judges_by_generation[str(generation_call_id)] = row
    for generation in latest_generations.values():
        if generation.get("experiment") != EXPERIMENT:
            continue
        arm_id = str(generation.get("arm_id"))
        if arm_id not in NEW_ARMS:
            continue
        if generation.get("status") != "ok" or not str(generation.get("text") or "").strip():
            continue
        generation_counts[arm_id] = generation_counts.get(arm_id, 0) + 1
        judge = judges_by_generation.get(str(generation.get("call_id")))
        if (
            judge is None
            or judge.get("status") != "ok"
            or judge.get("judge_parse_ok") is False
        ):
            continue
        judgment_counts[arm_id] = judgment_counts.get(arm_id, 0) + 1
        records.append(_record(generation, judge, arm_id=arm_id))

    counts = {
        "generations": generation_counts,
        "judgments": judgment_counts,
    }
    return records, counts


def _summary(records: list[dict[str, Any]], *, answerable: bool) -> dict[str, Any]:
    metrics = ANSWERABLE_METRICS if answerable else UNANSWERABLE_METRICS
    output: dict[str, Any] = {}
    for arm_id in ARMS:
        rows = [
            row
            for row in records
            if row["arm_id"] == arm_id and bool(row["answerable"]) == answerable
        ]
        entry: dict[str, Any] = {"n": len(rows)}
        for metric in metrics:
            values = [row[metric] for row in rows if row.get(metric) is not None]
            entry[metric] = rate(sum(int(value) for value in values), len(values))
        output[arm_id] = entry
    return output


def _delta_with_p(
    pairs: list[tuple[int, int]],
    resamples: int = RESAMPLES,
) -> dict[str, Any]:
    if not pairs:
        return {
            "n": 0,
            "delta": 0.0,
            "delta_pp": 0.0,
            "bootstrap95": [0.0, 0.0],
            "p_value": 1.0,
        }
    n = len(pairs)
    observed = sum(a - b for a, b in pairs) / n
    rng = random.Random(SEED)
    values: list[float] = []
    for _ in range(resamples):
        total = 0
        for _ in range(n):
            a, b = pairs[rng.randrange(n)]
            total += a - b
        values.append(total / n)
    values.sort()
    low = values[int(0.025 * len(values))]
    high = values[int(0.975 * len(values)) - 1]
    p_low = (sum(1 for value in values if value <= 0) + 1) / (resamples + 1)
    p_high = (sum(1 for value in values if value >= 0) + 1) / (resamples + 1)
    return {
        "n": n,
        "delta": round(observed, 6),
        "delta_pp": round(100 * observed, 3),
        "bootstrap95": [round(low, 6), round(high, 6)],
        "p_value": round(min(1.0, 2 * min(p_low, p_high)), 6),
    }


def _holm(entries: dict[str, dict[str, Any]]) -> None:
    ordered = sorted(entries.items(), key=lambda item: item[1]["p_value"])
    m = len(ordered)
    previous = 0.0
    for rank, (_, entry) in enumerate(ordered, start=1):
        adjusted = min(1.0, (m - rank + 1) * entry["p_value"])
        adjusted = max(previous, adjusted)
        entry["holm_adjusted_p"] = round(adjusted, 6)
        previous = adjusted


def _paired(records: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for answerable, metrics in (
        (True, ANSWERABLE_METRICS),
        (False, UNANSWERABLE_METRICS),
    ):
        split = "answerable" if answerable else "unanswerable"
        index = {
            (row["arm_id"], row["item_id"]): row
            for row in records
            if bool(row["answerable"]) == answerable
        }
        output[split] = {}
        for metric in metrics:
            metric_entries: dict[str, dict[str, Any]] = {}
            for arm_id in NEW_ARMS:
                pairs: list[tuple[int, int]] = []
                for (candidate_arm, item_id), row in sorted(index.items()):
                    if candidate_arm != arm_id:
                        continue
                    baseline = index.get(("M1_B512", item_id))
                    if baseline is None:
                        continue
                    left = row.get(metric)
                    right = baseline.get(metric)
                    if left is None or right is None:
                        continue
                    pairs.append((int(left), int(right)))
                metric_entries[arm_id] = _delta_with_p(pairs)
            _holm(metric_entries)
            output[split][metric] = metric_entries
    return output


def _context_map() -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (str(row["arm_id"]), str(row["item_id"])): row
        for row in read_jsonl(CONTEXTS_PATH)
    }


def _test_recall(contexts: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    rows = answerable_rows()
    output: dict[str, Any] = {}
    for arm_id in ARMS:
        hits = 0
        total = 0
        tokens = 0
        missing = 0
        for row in rows:
            context_row = contexts.get((arm_id, row["item_id"]))
            if context_row is None:
                missing += 1
                continue
            context = str(context_row.get("context_sent") or "")
            hit, _ = contains_answer(context, [row["gold_answer"]])
            hits += int(hit)
            total += 1
            tokens += int(context_row.get("context_tokens") or 0)
        output[arm_id] = {
            **rate(hits, total),
            "missing_contexts": missing,
            "mean_context_tokens": round(tokens / total, 3) if total else 0.0,
        }
    return output


def _heldout_questions() -> list[dict[str, Any]]:
    split = json.loads(PHASE4_SPLIT.read_text(encoding="utf-8"))
    ids = list(split["heldout_question_ids"])
    if len(ids) != 1390:
        raise RuntimeError(f"unexpected heldout count: {len(ids)}")
    sys.path.insert(0, str(ROOT / "bangla-rag"))
    sys.path.insert(0, str(ROOT / "bangla-rag" / "experiments"))
    import phase4_context_compression as p4

    questions = p4.load_questions("tydi_train")
    by_id = {str(row["question_id"]): row for row in questions}
    return [by_id[item_id] for item_id in ids]


def _phase4_m1_recall() -> dict[str, tuple[bool, int]]:
    output: dict[str, tuple[bool, int]] = {}
    for row in read_jsonl(PHASE4_PER_QUERY):
        if row.get("dataset") != "tydi_heldout":
            continue
        if row.get("retriever") != "Dense (e5-small)":
            continue
        if row.get("method") != "M1" or int(row.get("budget_tokens") or 0) != 512:
            continue
        output[str(row["question_id"])] = (
            bool(row.get("answer_evidence_recall")),
            int(row.get("o200k_tokens") or 0),
        )
    return output


def _heldout_recall() -> tuple[dict[str, Any], dict[str, Any]]:
    rows = _heldout_questions()
    cache: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(CACHE_PATH):
        if row.get("split") != "heldout":
            continue
        cache[(str(row["arm_id"]), str(row["item_id"]))] = row
    m1_recall = _phase4_m1_recall()
    output: dict[str, Any] = {}
    for arm_id in ARMS:
        hits = 0
        total = 0
        tokens = 0
        missing = 0
        for row in rows:
            item_id = str(row["question_id"])
            answers = [str(answer) for answer in row.get("gold_answers", []) if answer]
            if arm_id == "M1_B512":
                if item_id not in m1_recall:
                    missing += 1
                    continue
                hit, token_count = m1_recall[item_id]
                hits += int(hit)
                tokens += token_count
                total += 1
                continue
            cache_row = cache.get((arm_id, item_id))
            if cache_row is None:
                missing += 1
                continue
            hit, _ = contains_answer(str(cache_row.get("context_sent") or ""), answers)
            hits += int(hit)
            total += 1
            tokens += int(cache_row.get("context_tokens") or 0)
        output[arm_id] = {
            **rate(hits, total),
            "missing_contexts": missing,
            "mean_context_tokens": round(tokens / total, 3) if total else 0.0,
        }
    counts = {
        "n_heldout": len(rows),
        "cache_rows": {
            arm: sum(1 for key in cache if key[0] == arm) for arm in NEW_ARMS
        },
        "m1_rows": len(m1_recall),
    }
    return output, counts


def build_metrics(*, resamples: int = RESAMPLES) -> dict[str, Any]:
    records, generation_counts = _generation_records()
    contexts = _context_map()
    test_recall = _test_recall(contexts)
    heldout_recall, heldout_counts = _heldout_recall()
    summary_answerable = _summary(records, answerable=True)
    summary_unanswerable = _summary(records, answerable=False)
    paired = _paired(records)
    expected_cells = len(item_rows()) * len(NEW_ARMS)
    generation_complete = all(
        summary_answerable[arm]["n"] + summary_unanswerable[arm]["n"]
        == len(item_rows())
        for arm in NEW_ARMS
    )
    heldout_complete = all(
        heldout_counts["cache_rows"][arm] >= 1390 for arm in NEW_ARMS
    )
    return {
        "generated_at_utc": utc_now(),
        "experiment": EXPERIMENT,
        "scope": {
            "test_items": len(item_rows()),
            "answerable_test_items": len(answerable_rows()),
            "heldout_items": heldout_counts["n_heldout"],
            "arms": list(ARMS),
            "new_arms": list(NEW_ARMS),
            "expected_arm_item_pairs": expected_cells,
        },
        "counts": {
            "records": len(records),
            "generation_counts": generation_counts,
            "heldout": heldout_counts,
        },
        "answer_evidence_recall": {
            "test_224_answerable": test_recall,
            "heldout_1390": heldout_recall,
        },
        "judged_answers": {
            "answerable": summary_answerable,
            "unanswerable": summary_unanswerable,
            "paired_vs_M1_B512": paired,
            "holm_family_size": len(NEW_ARMS),
            "resamples": resamples,
        },
        "complete": bool(generation_complete and heldout_complete),
        "notes": {
            "recall_definition": (
                "Normalized exact substring match of the gold answer in the "
                "final context; sources use src.compression.contains_answer."
            ),
            "holm": (
                "Holm adjustment is applied across M3/M4 separately for each "
                "metric and answerability split; family size is 2."
            ),
        },
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    metrics = build_metrics(resamples=args.resamples)
    write_json(args.output, metrics)
    print(
        f"[metrics] complete={metrics['complete']} "
        f"records={metrics['counts']['records']} wrote {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
