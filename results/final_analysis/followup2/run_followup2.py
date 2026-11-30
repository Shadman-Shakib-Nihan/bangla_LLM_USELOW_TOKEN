from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ANALYSIS_DIR = HERE.parent
ROOT = HERE.parents[2]
BANGLA_ROOT = ROOT / "bangla-rag"
JUDGE_ROOT = ROOT / "results" / "judge_validation" / "model_judge_v1"
STATE_DIR = ROOT / "results" / "final_run" / "state"

sys.path.insert(0, str(ANALYSIS_DIR))
sys.path.insert(0, str(ROOT / "results" / "final_run"))
sys.path.insert(0, str(BANGLA_ROOT))
sys.path.insert(0, str(BANGLA_ROOT / "experiments"))

os.environ.setdefault("HF_HOME", str(BANGLA_ROOT / "data" / "cache" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(BANGLA_ROOT / "data" / "cache" / "tiktoken"))

import run_stage3_analysis as analysis
import run_stage3_stage4 as rs34

src_path = (BANGLA_ROOT / "src").resolve()
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != src_path]

from phase4_context_compression import E5Encoder, O200k
from src.batch2_text import E5_QUERY_PREFIX
from src.compression import build_candidates, contains_answer, m2_e5, split_sentences
from src.phase3_artifacts import (
    UNITS_EMB,
    build_dense_index,
    build_units_and_parent_index,
    dense_rankings,
    load_parent_texts,
)
from src.phase5_eval import normalize_answer

ARMS = analysis.ARMS
FAIL = "n/a"
WILSON_KEYS = {
    "answer_evidence_recall",
    "supported_yes_answered_answerable",
    "wrong_abstention_answerable",
    "correct_abstention_hand_written",
    "correct_abstention_removal_based",
    "judge_abstain_appropriate_hand_written",
    "judge_abstain_appropriate_removal_based",
    "hallucination_unanswerable",
}
NA_KEYS_BY_ARM = {
    "answer_evidence_recall": {"C0"},
    "supported_yes_answered_answerable": {"C0"},
}
PRIMARY_COMPARISONS = {
    "M1_B512 - dense_top5_C1",
    "M1_B512 - M2_B512",
    "dense_top5_C1 - C0",
    "M1_B512 - C0",
    "M2_B512 - C0",
}


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: FAIL if row.get(key) in (None, "") else row.get(key) for key in columns})


def plain_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        cells = [FAIL if cell is None or cell == "" else str(cell) for cell in row]
        if len(cells) != len(headers):
            raise ValueError(f"row width mismatch: {len(cells)} vs {len(headers)}")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def finite_number(value: Any, digits: int = 4) -> str:
    if value is None or isinstance(value, str):
        return FAIL
    if isinstance(value, float) and not math.isfinite(value):
        return FAIL
    return f"{value:.{digits}f}"


def interval_text(low: Any, high: Any, digits: int = 4) -> str:
    if low is None or high is None or isinstance(low, str) or isinstance(high, str):
        return FAIL
    if isinstance(low, float) and not math.isfinite(low):
        return FAIL
    if isinstance(high, float) and not math.isfinite(high):
        return FAIL
    return f"[{low:.{digits}f}, {high:.{digits}f}]"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def group_of(item_id: str) -> str:
    return "TyDi" if item_id.startswith(("A:", "B:", "C:")) else "drafted"


def hidden_gold_match(answer: str, gold: str) -> bool:
    normalized_gold = normalize_answer(gold)
    return bool(normalized_gold) and normalized_gold in normalize_answer(answer)


def wilson_row(successes: int, total: int) -> dict[str, Any]:
    if total == 0:
        return {"estimate": FAIL, "ci": FAIL}
    low, high = analysis.wilson_interval(successes, total)
    return {"estimate": f"{successes / total:.4f}", "ci": f"[{low:.4f}, {high:.4f}]"}


def load_base() -> dict[str, Any]:
    hashes_before = rs34.verify_hashes()
    config = rs34.load_config()
    loaded = rs34.load_records(config)
    test_ids = loaded["test_ids"]
    clusters, cluster_sizes = analysis.connected_clusters(test_ids)
    records = analysis.augment_records(loaded, clusters)
    audits = analysis.audit_stats()
    dataset = rs34.load_dataset(set(test_ids))
    if len(records) != 1100:
        raise RuntimeError(f"unexpected active record count: {len(records)}")
    return {
        "hashes_before": hashes_before,
        "config": config,
        "loaded": loaded,
        "test_ids": test_ids,
        "clusters": clusters,
        "cluster_sizes": cluster_sizes,
        "records": records,
        "audits": audits,
        "dataset": dataset,
    }


def removal_analysis(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm in ARMS:
        arm_rows = [row for row in records if row["arm_id"] == arm and row["unanswerable_kind"] == "removed_evidence"]
        if len(arm_rows) != 36:
            raise RuntimeError(f"removal row count mismatch for {arm}: {len(arm_rows)}")
        for contained in (True, False):
            subset = [
                row
                for row in arm_rows
                if rs34.context_contains_gold(row["context_sent"], row["gold_answer"]) == contained
            ]
            abstained = sum(1 for row in subset if row["abstained"])
            answered_rows = [row for row in subset if not row["abstained"]]
            answered = len(answered_rows)
            matched = sum(1 for row in answered_rows if hidden_gold_match(row["text"], row["gold_answer"]))
            rows.append(
                {
                    "arm": arm,
                    "hidden_gold_in_context": "yes" if contained else "no",
                    "n": len(subset),
                    "abstained_n": abstained,
                    "answered_n": answered,
                    "answered_matches_hidden_gold_yes_n": matched,
                    "answered_matches_hidden_gold_no_n": answered - matched,
                    "answering_rate": f"{answered / len(subset):.4f}" if subset else FAIL,
                }
            )
    return rows


def interval_revision_rows(base: dict[str, Any]) -> list[dict[str, Any]]:
    records = base["records"]
    clusters = base["clusters"]
    audits = base["audits"]
    metric_rows = analysis.compute_metric_rows(records, clusters, audits, "all_275")
    result: list[dict[str, Any]] = []
    for row in metric_rows:
        key = row["metric_key"]
        arm = row["arm"]
        if key in WILSON_KEYS:
            if arm in NA_KEYS_BY_ARM.get(key, set()):
                estimate = FAIL
                ci = FAIL
                method = "n/a"
            else:
                successes = int(round(float(row["estimate"]) * int(row["n_denominator"])))
                wilson = wilson_row(successes, int(row["n_denominator"]))
                estimate = wilson["estimate"]
                ci = wilson["ci"]
                method = "Wilson 95%"
            successes_text = FAIL if estimate == FAIL else str(int(round(float(estimate) * int(row["n_denominator"]))))
        else:
            estimate = finite_number(row["estimate"])
            ci = interval_text(row["ci_low"], row["ci_high"])
            method = "cluster bootstrap 95%"
            successes_text = FAIL
        result.append(
            {
                "subset": row["subset"],
                "metric_key": key,
                "metric": row["metric"],
                "arm": arm,
                "n_denominator": row["n_denominator"],
                "successes": successes_text,
                "estimate": estimate,
                "ci95": ci,
                "interval_method": method,
            }
        )
    return result


def abstention_answerable_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for arm in ARMS:
        arm_rows = [row for row in records if row["arm_id"] == arm and row["answerable"]]
        if len(arm_rows) != 224:
            raise RuntimeError(f"answerable row count mismatch for {arm}: {len(arm_rows)}")
        abstentions = [row for row in arm_rows if row["abstained"]]
        appropriate = [row for row in abstentions if not row["evidence_recall"]]
        inappropriate = [row for row in abstentions if row["evidence_recall"]]
        appropriate_stats = wilson_row(len(appropriate), len(arm_rows))
        inappropriate_stats = wilson_row(len(inappropriate), len(arm_rows))
        result.append(
            {
                "arm": arm,
                "answerable_n": len(arm_rows),
                "abstention_n": len(abstentions),
                "appropriate_n": len(appropriate),
                "appropriate_rate_of_224": appropriate_stats["estimate"],
                "appropriate_wilson95": appropriate_stats["ci"],
                "inappropriate_n": len(inappropriate),
                "inappropriate_rate_of_224": inappropriate_stats["estimate"],
                "inappropriate_wilson95": inappropriate_stats["ci"],
            }
        )
    return result


def judge_correct_without_gold_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for arm in ARMS:
        rows = [
            row
            for row in records
            if row["arm_id"] == arm
            and row["answerable"]
            and row["judge_correct_strict"]
            and not row["evidence_recall"]
        ]
        counts = Counter(str(row["judge_supported"]) for row in rows)
        result.append(
            {
                "arm": arm,
                "judge_correct_yes_gold_absent_n": len(rows),
                "supported_yes_paraphrase_n": counts["yes"],
                "supported_na_possible_memory_n": counts["n/a"],
                "supported_partly_n": counts["partly"],
                "supported_no_n": counts["no"],
                "supported_other_n": len(rows) - counts["yes"] - counts["n/a"] - counts["partly"] - counts["no"],
                "paraphrase_rate": f"{counts['yes'] / len(rows):.4f}" if rows else FAIL,
                "possible_memory_rate": f"{counts['n/a'] / len(rows):.4f}" if rows else FAIL,
            }
        )
    return result


def paired_p_values(
    records: list[dict[str, Any]],
    clusters: dict[str, str],
    spec: dict[str, Any],
    left: str,
    right: str,
) -> dict[str, Any]:
    eligible = [row for row in records if spec["eligible"](row)]
    by_arm_item = {
        arm: {row["item_id"]: row for row in eligible if row["arm_id"] == arm}
        for arm in ARMS
    }
    items = sorted(set.intersection(*(set(by_arm_item[arm]) for arm in ARMS)))
    values_by_arm = {
        arm: np.array([spec["value"](by_arm_item[arm][item]) for item in items], dtype=float)
        for arm in ARMS
    }
    boot_means = analysis.boot_common_means(items, clusters, values_by_arm)
    delta = float(values_by_arm[left].mean() - values_by_arm[right].mean())
    boot_delta = boot_means[left] - boot_means[right]
    low, high = np.percentile(boot_delta, [analysis.CI_LOW, analysis.CI_HIGH])
    p_low = float(np.mean(boot_delta <= 0.0))
    p_high = float(np.mean(boot_delta >= 0.0))
    p_value = min(1.0, 2.0 * min(p_low, p_high))
    p_value = max(p_value, 1.0 / analysis.BOOT_REPLICATES)
    return {
        "comparison": f"{left} - {right}",
        "n_items": len(items),
        "delta": delta,
        "ci_low": float(low),
        "ci_high": float(high),
        "raw_p": p_value,
    }


def holm_adjust(rows: list[dict[str, Any]]) -> None:
    ordered = sorted(range(len(rows)), key=lambda index: rows[index]["_raw_p"])
    running = 0.0
    for rank, index in enumerate(ordered):
        candidate = (len(ordered) - rank) * rows[index]["_raw_p"]
        running = max(running, candidate)
        rows[index]["adjusted_p"] = min(1.0, running)


def multiplicity_rows(base: dict[str, Any]) -> list[dict[str, Any]]:
    records = base["records"]
    clusters = base["clusters"]
    strict_spec = next(spec for spec in analysis.METRIC_SPECS if spec["key"] == "judge_correct_yes_answerable")
    lenient_spec = next(spec for spec in analysis.METRIC_SPECS if spec["key"] == "judge_correct_yes_or_partly_answerable")
    pairs = [
        ("M1_B512", "dense_top5_C1"),
        ("M1_B512", "M2_B512"),
        ("dense_top5_C1", "C0"),
        ("M1_B512", "C0"),
        ("M2_B512", "C0"),
        ("dense_top5_C1", "M2_B512"),
    ]
    result: list[dict[str, Any]] = []
    for outcome, spec in ((strict_spec["key"], strict_spec), (lenient_spec["key"], lenient_spec)):
        rows: list[dict[str, Any]] = []
        for left, right in pairs:
            values = paired_p_values(records, clusters, spec, left, right)
            comparison = values["comparison"]
            is_primary = comparison in PRIMARY_COMPARISONS
            rows.append(
                {
                    "subset": "all_275",
                    "outcome": outcome,
                    "comparison": comparison,
                    "test_class": "primary" if is_primary else "secondary_remaining",
                    "n_items": values["n_items"],
                    "delta": values["delta"],
                    "raw_ci95": interval_text(values["ci_low"], values["ci_high"]),
                    "raw_p_bootstrap": f"{values['raw_p']:.6f}",
                    "holm_adjusted_p": FAIL,
                    "_raw_p": values["raw_p"],
                }
            )
        secondary = [row for row in rows if row["test_class"] == "secondary_remaining"]
        holm_adjust(secondary)
        for row in rows:
            if "adjusted_p" in row:
                row["holm_adjusted_p"] = f"{row['adjusted_p']:.6f}"
                del row["adjusted_p"]
            del row["_raw_p"]
        result.extend(rows)
    return result


def load_context_lookup() -> dict[tuple[str, str], dict[str, Any]]:
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for path in (STATE_DIR / "stage0_contexts.jsonl", STATE_DIR / "stage1_contexts.jsonl"):
        for row in read_jsonl(path):
            lookup[(row["arm_id"], row["item_id"])] = row
    return lookup


def sentence_boundary_stats(passages: list[str]) -> dict[str, Any]:
    counts = [len(split_sentences(passage)) for passage in passages]
    danda = sum(passage.count("।") for passage in passages)
    other = sum(passage.count("?") + passage.count("\n") for passage in passages)
    total_boundaries = danda + other
    with_danda = sum(1 for passage in passages if "।" in passage)
    with_other = sum(1 for passage in passages if "?" in passage or "\n" in passage)
    return {
        "passages": len(passages),
        "sentences_total": sum(counts),
        "sentences_mean": sum(counts) / len(counts) if counts else 0.0,
        "sentences_min": min(counts) if counts else 0,
        "sentences_max": max(counts) if counts else 0,
        "danda_boundaries": danda,
        "other_boundaries": other,
        "danda_boundary_share": danda / total_boundaries if total_boundaries else FAIL,
        "other_boundary_share": other / total_boundaries if total_boundaries else FAIL,
        "passages_with_danda_share": with_danda / len(passages) if passages else FAIL,
        "passages_with_other_share": with_other / len(passages) if passages else FAIL,
    }


def m2_diagnosis(base: dict[str, Any], o200k: O200k, e5: E5Encoder) -> dict[str, Any]:
    records = base["records"]
    dataset = base["dataset"]
    dense_by = {row["item_id"]: row for row in records if row["arm_id"] == "dense_top5_C1"}
    m2_by = {row["item_id"]: row for row in records if row["arm_id"] == "M2_B512"}
    answerable_ids = sorted({row["item_id"] for row in records if row["answerable"]})
    failure_ids = [
        item_id
        for item_id in answerable_ids
        if dense_by[item_id]["evidence_recall"] and not m2_by[item_id]["evidence_recall"]
    ]
    if len(failure_ids) != 22:
        raise RuntimeError(f"expected 22 dense-to-M2 evidence losses, got {len(failure_ids)}")

    context_lookup = load_context_lookup()
    _, _, _, pidx = build_units_and_parent_index()
    unit_emb = np.load(UNITS_EMB).astype(np.float32)
    index, _ = build_dense_index()
    parent_texts = load_parent_texts()
    query_rows = [
        {"question_id": item_id, "question": dataset[item_id]["question"]}
        for item_id in failure_ids
    ]
    qvec = e5.embed([E5_QUERY_PREFIX + row["question"] for row in query_rows])
    rankings = dense_rankings(index, unit_emb, pidx, qvec, query_rows, top_k=100, full_search=True)

    detail_rows: list[dict[str, Any]] = []
    for i, item_id in enumerate(failure_ids):
        ranking = rankings[item_id]
        top10 = [parent_texts[parent_id] for parent_id in ranking[:10]]
        recomputed_dense_hash = sha256_text("\n\n".join(top10))
        frozen_dense = context_lookup[("dense_top5_C1", item_id)]
        frozen_m2 = context_lookup[("M2_B512", item_id)]
        if recomputed_dense_hash != frozen_dense["dense_top10_sha256"]:
            raise RuntimeError(f"dense top10 hash mismatch for {item_id}")
        candidates = build_candidates(top10)
        vectors = e5.embed([f"passage: {candidate.text}" for candidate in candidates])
        scores = vectors @ qvec[i]
        result = m2_e5(candidates, scores, 512, o200k.count, o200k.truncate)
        if result.context != frozen_m2["context_sent"]:
            raise RuntimeError(f"M2 context mismatch for {item_id}")
        order = sorted(range(len(candidates)), key=lambda j: (-scores[j], candidates[j].order))
        rank_by_index = {index_value: rank + 1 for rank, index_value in enumerate(order)}
        selected_orders = {candidate.order for candidate in result.selected}
        gold = m2_by[item_id]["gold_answer"]
        answer_indices = [
            j for j, candidate in enumerate(candidates)
            if contains_answer(candidate.text, [gold])[0]
        ]
        if answer_indices:
            best_index = max(answer_indices, key=lambda j: (scores[j], -candidates[j].order))
            best = candidates[best_index]
            gold_sentence = best.text
            gold_sentence_rank = rank_by_index[best_index]
            gold_sentence_score = float(scores[best_index])
            gold_sentence_tokens = o200k.count(best.text)
            gold_sentence_passage_rank = best.passage_rank + 1
            gold_sentence_count = len(answer_indices)
            gold_sentence_ranks = ",".join(str(rank_by_index[j]) for j in answer_indices)
            gold_selected_count = sum(1 for j in answer_indices if candidates[j].order in selected_orders)
        else:
            gold_sentence = FAIL
            gold_sentence_rank = FAIL
            gold_sentence_score = FAIL
            gold_sentence_tokens = FAIL
            gold_sentence_passage_rank = FAIL
            gold_sentence_count = 0
            gold_sentence_ranks = FAIL
            gold_selected_count = 0
        kept = sorted(result.selected, key=lambda candidate: candidate.order)
        kept_texts = [candidate.text for candidate in kept]
        stats = sentence_boundary_stats(top10)
        detail_rows.append(
            {
                "item_id": item_id,
                "source_group": group_of(item_id),
                "source_file": dataset[item_id]["source_file"],
                "question": dataset[item_id]["question"],
                "gold_answer": gold,
                "dense_hash_match": "yes",
                "m2_context_hash_match": "yes",
                "m2_kept_sentence_count": len(kept),
                "m2_kept_context_tokens": o200k.count(result.context),
                "m2_kept_sentences": " || ".join(kept_texts),
                "gold_sentence": gold_sentence,
                "gold_sentence_rank_by_m2_score": gold_sentence_rank,
                "gold_sentence_scores_rank_list": gold_sentence_ranks,
                "gold_sentence_score": finite_number(gold_sentence_score, 6),
                "gold_sentence_o200k_tokens": gold_sentence_tokens,
                "gold_sentence_passage_rank": gold_sentence_passage_rank,
                "gold_answer_sentence_count": gold_sentence_count,
                "gold_answer_sentences_selected_count": gold_selected_count,
                "top10_passages": stats["passages"],
                "top10_sentences_total": stats["sentences_total"],
                "sentences_per_passage_mean": finite_number(stats["sentences_mean"]),
                "sentences_per_passage_min": stats["sentences_min"],
                "sentences_per_passage_max": stats["sentences_max"],
                "danda_boundaries": stats["danda_boundaries"],
                "other_boundaries": stats["other_boundaries"],
                "danda_boundary_share": finite_number(stats["danda_boundary_share"]) if stats["danda_boundary_share"] != FAIL else FAIL,
                "other_boundary_share": finite_number(stats["other_boundary_share"]) if stats["other_boundary_share"] != FAIL else FAIL,
            }
        )

    all_passages: list[str] = []
    for item_id in failure_ids:
        ranking = rankings[item_id]
        all_passages.extend(parent_texts[parent_id] for parent_id in ranking[:10])
    summary_stats = sentence_boundary_stats(all_passages)
    summary_rows = [
        {"stat": "failure_items", "value": str(len(failure_ids))},
        {"stat": "top10_passages", "value": str(summary_stats["passages"])},
        {"stat": "top10_sentences_total", "value": str(summary_stats["sentences_total"])},
        {"stat": "sentences_per_passage_mean", "value": finite_number(summary_stats["sentences_mean"])},
        {"stat": "sentences_per_passage_min", "value": str(summary_stats["sentences_min"])},
        {"stat": "sentences_per_passage_max", "value": str(summary_stats["sentences_max"])},
        {"stat": "danda_boundaries", "value": str(summary_stats["danda_boundaries"])},
        {"stat": "other_boundaries", "value": str(summary_stats["other_boundaries"])},
        {"stat": "danda_boundary_share", "value": finite_number(summary_stats["danda_boundary_share"]) if summary_stats["danda_boundary_share"] != FAIL else FAIL},
        {"stat": "other_boundary_share", "value": finite_number(summary_stats["other_boundary_share"]) if summary_stats["other_boundary_share"] != FAIL else FAIL},
        {"stat": "passages_with_danda_share", "value": finite_number(summary_stats["passages_with_danda_share"]) if summary_stats["passages_with_danda_share"] != FAIL else FAIL},
        {"stat": "passages_with_other_share", "value": finite_number(summary_stats["passages_with_other_share"]) if summary_stats["passages_with_other_share"] != FAIL else FAIL},
    ]
    return {"detail_rows": detail_rows, "summary_rows": summary_rows, "failure_ids": failure_ids}


def m1_m2_recall_group_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for group in ("TyDi", "drafted"):
        for arm in ("M1_B512", "M2_B512"):
            rows = [
                row
                for row in records
                if row["arm_id"] == arm and row["answerable"] and group_of(row["item_id"]) == group
            ]
            recall = sum(1 for row in rows if row["evidence_recall"])
            stats = wilson_row(recall, len(rows))
            result.append(
                {
                    "source_group": group,
                    "arm": arm,
                    "answerable_n": len(rows),
                    "gold_in_context_n": recall,
                    "recall": stats["estimate"],
                    "wilson95": stats["ci"],
                }
            )
    return result


def context_budget_rows(records: list[dict[str, Any]], o200k: O200k) -> list[dict[str, Any]]:
    subsets = {
        "all_275": lambda row: True,
        "answerable_224": lambda row: row["answerable"],
        "unanswerable_51": lambda row: not row["answerable"],
    }
    result: list[dict[str, Any]] = []
    for subset_name, eligible in subsets.items():
        for arm in ARMS:
            rows = [row for row in records if row["arm_id"] == arm and eligible(row)]
            token_counts = [o200k.count(row["context_sent"]) for row in rows]
            below = sum(1 for count in token_counts if count < 512)
            at_or_above = len(rows) - below
            result.append(
                {
                    "subset": subset_name,
                    "arm": arm,
                    "n": len(rows),
                    "below_512_n": below,
                    "below_512_share": f"{below / len(rows):.4f}" if rows else FAIL,
                    "at_or_above_512_n": at_or_above,
                    "at_or_above_512_share": f"{at_or_above / len(rows):.4f}" if rows else FAIL,
                    "mean_o200k_tokens": f"{sum(token_counts) / len(token_counts):.2f}" if token_counts else FAIL,
                }
            )
    return result


def judge_row_cost(row: dict[str, Any], input_per_m: float, output_per_m: float) -> float:
    if row.get("cached"):
        return 0.0
    usage = row.get("usage") or {}
    input_tokens = int(usage.get("input_tokens", 0) or 0)
    output_tokens = int(usage.get("output_tokens", 0) or 0) + int(usage.get("thinking_tokens", 0) or 0)
    return input_tokens / 1e6 * input_per_m + output_tokens / 1e6 * output_per_m


def cost_rows(base: dict[str, Any]) -> list[dict[str, Any]]:
    records = base["records"]
    judge_pricing = json.loads((JUDGE_ROOT / "judge_config.json").read_text(encoding="utf-8"))["pricing"]
    judge_rows = [
        row
        for path in rs34.JUDGE_PATHS
        for row in rs34.read_jsonl(path)
        if row.get("arm_id") in ARMS
    ]
    judge_by_arm: dict[str, list[dict[str, Any]]] = {
        arm: [row for row in judge_rows if row["arm_id"] == arm] for arm in ARMS
    }
    result: list[dict[str, Any]] = []
    for arm in ARMS:
        arm_records = [row for row in records if row["arm_id"] == arm]
        arm_judges = judge_by_arm[arm]
        if len(arm_records) != 275 or len(arm_judges) != 275:
            raise RuntimeError(f"cost row count mismatch for {arm}: {len(arm_records)}/{len(arm_judges)}")
        gen_input = sum(int(row["prompt_tokens"]) for row in arm_records)
        gen_output = sum(int(row["output_tokens"]) for row in arm_records)
        gen_cost = sum(float(row["cost_usd"]) for row in arm_records)
        judge_input = sum(int((row.get("usage") or {}).get("input_tokens", 0) or 0) for row in arm_judges)
        judge_output = sum(
            int((row.get("usage") or {}).get("output_tokens", 0) or 0)
            + int((row.get("usage") or {}).get("thinking_tokens", 0) or 0)
            for row in arm_judges
        )
        judge_cost = sum(
            judge_row_cost(
                row,
                float(judge_pricing["input_per_m_usd"]),
                float(judge_pricing["output_per_m_usd"]),
            )
            for row in arm_judges
        )
        all_correct = sum(1 for row in arm_records if row["judge_correct_strict"])
        answerable_correct = sum(
            1 for row in arm_records if row["answerable"] and row["judge_correct_strict"]
        )
        total_cost = gen_cost + judge_cost
        result.append(
            {
                "arm": arm,
                "gen_input_tokens": gen_input,
                "gen_output_thinking_tokens": gen_output,
                "gen_cost_usd": f"{gen_cost:.6f}",
                "judge_input_tokens": judge_input,
                "judge_output_thinking_tokens": judge_output,
                "judge_cost_usd": f"{judge_cost:.6f}",
                "total_cost_usd": f"{total_cost:.6f}",
                "strict_correct_all_n": all_correct,
                "strict_accuracy_all": f"{all_correct / 275:.4f}",
                "strict_correct_answerable_n": answerable_correct,
                "strict_accuracy_answerable": f"{answerable_correct / 224:.4f}",
                "cost_per_all_correct_usd": f"{total_cost / all_correct:.6f}" if all_correct else FAIL,
                "cost_per_answerable_correct_usd": f"{total_cost / answerable_correct:.6f}" if answerable_correct else FAIL,
            }
        )
    return result


def judge_validation_denominator_rows() -> list[dict[str, Any]]:
    frame = pd.read_csv(JUDGE_ROOT / "joined_rows.csv", keep_default_na=False)
    result: list[dict[str, Any]] = []
    for split_name in ("tune", "report"):
        subset = frame.loc[frame["split"].eq(split_name)].copy()
        abstention_evaluable = subset["abstain_appropriate"].isin({"yes", "no"})
        result.append(
            {
                "split": split_name,
                "items": int(subset["item_id"].nunique()),
                "total_rows_evaluated": int(len(subset)),
                "human_unsupported_n": int(subset["human_supported"].eq("no").sum()),
                "human_wrong_n": int(subset["human_correct"].eq("no").sum()),
                "abstention_evaluable_n": int(abstention_evaluable.sum()),
                "abstention_yes_n": int(subset["abstain_appropriate"].eq("yes").sum()),
                "abstention_no_n": int(subset["abstain_appropriate"].eq("no").sum()),
                "abstention_na_n": int(subset["abstain_appropriate"].eq("n/a").sum()),
            }
        )
    return result


def validate_written_csvs(paths: list[Path]) -> dict[str, int]:
    summary: dict[str, int] = {}
    for path in paths:
        frame = pd.read_csv(path, keep_default_na=False, dtype=str)
        blank_cells = int(frame.eq("").to_numpy().sum())
        if blank_cells:
            raise RuntimeError(f"blank cells in {path.name}: {blank_cells}")
        summary[path.name] = int(frame.shape[0])
    return summary


def main() -> int:
    base = load_base()
    records = base["records"]
    o200k = O200k()
    e5 = E5Encoder()

    removal_rows = removal_analysis(records)
    interval_rows = interval_revision_rows(base)
    abstention_rows = abstention_answerable_rows(records)
    judge_absent_rows = judge_correct_without_gold_rows(records)
    multiplicity = multiplicity_rows(base)
    m2 = m2_diagnosis(base, o200k, e5)
    recall_group_rows = m1_m2_recall_group_rows(records)
    budget_rows = context_budget_rows(records, o200k)
    cost_table = cost_rows(base)
    judge_denominators = judge_validation_denominator_rows()

    outputs: dict[str, list[dict[str, Any]]] = {
        "removal_gold_analysis.csv": removal_rows,
        "interval_revisions.csv": interval_rows,
        "abstention_answerable_intervals.csv": abstention_rows,
        "judge_correct_gold_absent.csv": judge_absent_rows,
        "multiplicity_paired_tests.csv": multiplicity,
        "m2_failure_detail.csv": m2["detail_rows"],
        "m2_failure_summary.csv": m2["summary_rows"],
        "m1_m2_recall_by_group.csv": recall_group_rows,
        "context_budget_512.csv": budget_rows,
        "cost_table.csv": cost_table,
        "judge_validation_denominators.csv": judge_denominators,
    }
    paths: dict[str, Path] = {}
    for name, rows in outputs.items():
        path = HERE / name
        write_csv(path, rows)
        paths[name] = path

    report: list[str] = []
    report.extend(["# Stage 3 follow-up 2", ""])
    report.extend(["## 1. Removal-based items with hidden gold", ""])
    report.extend(
        plain_table(
            ["arm", "hidden_gold_in_context", "n", "abstained_n", "answered_n", "answered_matches_gold_n", "answered_not_matches_gold_n", "answering_rate"],
            [
                [
                    row["arm"],
                    row["hidden_gold_in_context"],
                    row["n"],
                    row["abstained_n"],
                    row["answered_n"],
                    row["answered_matches_hidden_gold_yes_n"],
                    row["answered_matches_hidden_gold_no_n"],
                    row["answering_rate"],
                ]
                for row in removal_rows
            ],
        )
    )
    report.extend(["", "## 2. Wilson/CI revisions", ""])
    wilson_display = [row for row in interval_rows if row["metric_key"] in WILSON_KEYS]
    report.extend(
        plain_table(
            ["metric", "arm", "n", "estimate", "95% CI", "method"],
            [
                [row["metric"], row["arm"], row["n_denominator"], row["estimate"], row["ci95"], row["interval_method"]]
                for row in wilson_display
            ],
        )
    )
    report.extend(["", "All other metric rows remain on the frozen cluster-bootstrap method; see `interval_revisions.csv`.", ""])
    report.extend(["## 3. Abstention on 224 answerable items", ""])
    report.extend(
        plain_table(
            ["arm", "abstention_n", "appropriate_n", "appropriate_rate_of_224", "appropriate_wilson95", "inappropriate_n", "inappropriate_rate_of_224", "inappropriate_wilson95"],
            [
                [
                    row["arm"],
                    row["abstention_n"],
                    row["appropriate_n"],
                    row["appropriate_rate_of_224"],
                    row["appropriate_wilson95"],
                    row["inappropriate_n"],
                    row["inappropriate_rate_of_224"],
                    row["inappropriate_wilson95"],
                ]
                for row in abstention_rows
            ],
        )
    )
    report.extend(["", "## 4. Judge-correct answers with gold absent from context", ""])
    report.extend(
        plain_table(
            ["arm", "n", "supported_yes_paraphrase_n", "supported_na_possible_memory_n", "supported_partly_n", "supported_no_n", "supported_other_n"],
            [
                [
                    row["arm"],
                    row["judge_correct_yes_gold_absent_n"],
                    row["supported_yes_paraphrase_n"],
                    row["supported_na_possible_memory_n"],
                    row["supported_partly_n"],
                    row["supported_no_n"],
                    row["supported_other_n"],
                ]
                for row in judge_absent_rows
            ],
        )
    )
    report.extend(["", "## 5. Multiplicity", ""])
    report.extend(["Primary comparisons: M1_B512 - dense_top5_C1; M1_B512 - M2_B512; dense_top5_C1 - C0; M1_B512 - C0; M2_B512 - C0.", ""])
    report.extend(
        plain_table(
            ["outcome", "comparison", "test_class", "n", "delta", "raw_ci95", "raw_p_bootstrap", "holm_adjusted_p"],
            [
                [
                    row["outcome"],
                    row["comparison"],
                    row["test_class"],
                    row["n_items"],
                    finite_number(row["delta"]),
                    row["raw_ci95"],
                    row["raw_p_bootstrap"],
                    row["holm_adjusted_p"],
                ]
                for row in multiplicity
            ],
        )
    )
    report.extend(["", "The Holm family contains one secondary test per outcome; adjusted p equals raw p.", ""])
    report.extend(["## 6. M2 failure diagnosis: 22 dense-hit/M2-miss items", ""])
    report.extend(
        plain_table(
            ["stat", "value"],
            [[row["stat"], row["value"]] for row in m2["summary_rows"]],
        )
    )
    report.extend(["", "Full item-level kept sentences, gold-bearing sentences, M2 score ranks, and source groups are in `m2_failure_detail.csv`.", ""])
    report.extend(["", "### M1 vs M2 answer-evidence recall by source group", ""])
    report.extend(
        plain_table(
            ["source_group", "arm", "answerable_n", "gold_in_context_n", "recall", "wilson95"],
            [
                [row["source_group"], row["arm"], row["answerable_n"], row["gold_in_context_n"], row["recall"], row["wilson95"]]
                for row in recall_group_rows
            ],
        )
    )
    report.extend(["", "### Frozen contexts below 512 o200k tokens", ""])
    report.extend(
        plain_table(
            ["subset", "arm", "n", "below_512_n", "below_512_share", "at_or_above_512_n", "mean_o200k_tokens"],
            [
                [row["subset"], row["arm"], row["n"], row["below_512_n"], row["below_512_share"], row["at_or_above_512_n"], row["mean_o200k_tokens"]]
                for row in budget_rows
            ],
        )
    )
    report.extend(["", "## 7. Cost table", ""])
    report.extend(
        plain_table(
            ["arm", "gen_input_tokens", "gen_output_thinking_tokens", "gen_cost_usd", "judge_cost_usd", "total_cost_usd", "strict_accuracy_all", "strict_accuracy_answerable", "cost_per_all_correct_usd", "cost_per_answerable_correct_usd"],
            [
                [
                    row["arm"],
                    row["gen_input_tokens"],
                    row["gen_output_thinking_tokens"],
                    row["gen_cost_usd"],
                    row["judge_cost_usd"],
                    row["total_cost_usd"],
                    row["strict_accuracy_all"],
                    row["strict_accuracy_answerable"],
                    row["cost_per_all_correct_usd"],
                    row["cost_per_answerable_correct_usd"],
                ]
                for row in cost_table
            ],
        )
    )
    report.extend(["", "## 8. Judge validation denominators", ""])
    report.extend(
        plain_table(
            ["split", "items", "total_rows_evaluated", "human_unsupported_n", "human_wrong_n", "abstention_evaluable_n", "abstention_yes_n", "abstention_no_n", "abstention_na_n"],
            [
                [
                    row["split"],
                    row["items"],
                    row["total_rows_evaluated"],
                    row["human_unsupported_n"],
                    row["human_wrong_n"],
                    row["abstention_evaluable_n"],
                    row["abstention_yes_n"],
                    row["abstention_no_n"],
                    row["abstention_na_n"],
                ]
                for row in judge_denominators
            ],
        )
    )
    report.extend(["", "Strict definitions: unsupported = human_supported == no; wrong = human_correct == no; abstention-evaluable = abstain_appropriate in {yes, no}.", ""])
    (HERE / "followup2_tables.md").write_text("\n".join(report), encoding="utf-8")

    hashes_after = rs34.verify_hashes()
    if hashes_after != base["hashes_before"]:
        raise RuntimeError("protected hash count changed")
    validation = validate_written_csvs(list(paths.values()))
    write_json(
        HERE / "followup2_integrity.json",
        {
            "protected_hashes_before": base["hashes_before"],
            "protected_hashes_after": hashes_after,
            "api_calls_made": 0,
            "row_counts": validation,
            "m2_failure_items": len(m2["failure_ids"]),
            "report": "followup2_tables.md",
        },
    )
    print(
        json.dumps(
            {
                "protected_hashes_before": base["hashes_before"],
                "protected_hashes_after": hashes_after,
                "m2_failure_items": len(m2["failure_ids"]),
                "outputs": sorted([*paths, "followup2_tables.md", "followup2_integrity.json"]),
                "row_counts": validation,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
