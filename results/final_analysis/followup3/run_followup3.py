from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import random
import sys
from collections import Counter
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
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_FLOOR = 1.0 / BOOTSTRAP_REPLICATES
SHUFFLE_SEED = 20261130
RETRIEVAL_CONFIGS = {"C1", "C2", "C3"}

sys.path.insert(0, str(ANALYSIS_DIR))
sys.path.insert(0, str(ROOT / "results" / "final_run"))
sys.path.insert(0, str(BANGLA_ROOT))
sys.path.insert(0, str(BANGLA_ROOT / "experiments"))

import run_stage3_analysis as analysis
import run_stage3_stage4 as rs34

src_path = (BANGLA_ROOT / "src").resolve()
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != src_path]

from phase4_context_compression import E5Encoder, O200k, m1_with_spans
from src.batch2_text import E5_QUERY_PREFIX
from src.compression import build_candidates, contains_answer, m1_hard_budget, m2_e5, split_sentences
from src.phase3_artifacts import UNITS_EMB, build_dense_index, build_units_and_parent_index, dense_rankings, load_parent_texts

followup2_path = ANALYSIS_DIR / "followup2" / "run_followup2.py"
followup2_spec = importlib.util.spec_from_file_location("followup2_runner", followup2_path)
followup2 = importlib.util.module_from_spec(followup2_spec)
followup2_spec.loader.exec_module(followup2)

write_csv = followup2.write_csv
write_json = followup2.write_json
plain_table = followup2.plain_table
finite_number = followup2.finite_number
interval_text = followup2.interval_text
read_jsonl = followup2.read_jsonl
wilson_row = followup2.wilson_row
load_base = followup2.load_base
paired_p_values = followup2.paired_p_values
holm_adjust = followup2.holm_adjust

ARMS = analysis.ARMS
FAIL = "n/a"


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def p_value_text(value: float) -> str:
    if math.isclose(value, BOOTSTRAP_FLOOR, rel_tol=0.0, abs_tol=1e-15):
        return "<0.001"
    return f"{value:.6f}"


def holm_rows(base: dict[str, Any]) -> list[dict[str, Any]]:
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
    primary = {f"{left} - {right}" for left, right in pairs[:5]}
    raw_rows: list[dict[str, Any]] = []
    for outcome, spec in ((strict_spec["key"], strict_spec), (lenient_spec["key"], lenient_spec)):
        for left, right in pairs:
            values = paired_p_values(base["records"], base["clusters"], spec, left, right)
            comparison = values["comparison"]
            raw_rows.append(
                {
                    "outcome": outcome,
                    "comparison": comparison,
                    "test_class": "primary" if comparison in primary else "secondary_remaining",
                    "n_items": values["n_items"],
                    "delta": values["delta"],
                    "ci_low": values["ci_low"],
                    "ci_high": values["ci_high"],
                    "raw_p": values["raw_p"],
                    "bootstrap_resamples": BOOTSTRAP_REPLICATES,
                }
            )
    for outcome in dict.fromkeys(row["outcome"] for row in raw_rows):
        outcome_rows = [row for row in raw_rows if row["outcome"] == outcome]
        for family_name, selected in (
            ("holm5", [row for row in outcome_rows if row["test_class"] == "primary"]),
            ("holm6", outcome_rows),
        ):
            adjusted_rows = [dict(row, _raw_p=row["raw_p"]) for row in selected]
            holm_adjust(adjusted_rows)
            adjusted = {row["comparison"]: row["adjusted_p"] for row in adjusted_rows}
            for row in outcome_rows:
                row[f"{family_name}_p"] = adjusted.get(row["comparison"], FAIL)
    result: list[dict[str, Any]] = []
    for row in raw_rows:
        result.append(
            {
                "outcome": row["outcome"],
                "comparison": row["comparison"],
                "test_class": row["test_class"],
                "n_items": row["n_items"],
                "delta": f"{row['delta']:.6f}",
                "raw_ci95": interval_text(row["ci_low"], row["ci_high"], 6),
                "raw_p_bootstrap": p_value_text(row["raw_p"]),
                "holm5_adjusted_p": FAIL if row["holm5_p"] == FAIL else p_value_text(row["holm5_p"]),
                "holm6_adjusted_p": p_value_text(row["holm6_p"]),
                "bootstrap_resamples": row["bootstrap_resamples"],
                "_raw_p": row["raw_p"],
                "_holm5_p": row["holm5_p"],
                "_holm6_p": row["holm6_p"],
            }
        )
    return result


def parity_file_rows() -> list[dict[str, Any]]:
    paths = [
        (BANGLA_ROOT / "experiments" / "phase4_context_compression.py", "Phase 4 O200k/E5Encoder/m1_with_spans; final-run imports the same module", "same physical file"),
        (BANGLA_ROOT / "src" / "compression.py", "m2_e5, split_sentences, build_candidates, contains_answer, m1_hard_budget", "same physical module"),
        (BANGLA_ROOT / "src" / "batch2_text.py", "E5_QUERY_PREFIX", "same physical module"),
        (ROOT / "results" / "final_run" / "run_final.py", "final-run build_contexts caller", "final-run only"),
        (ROOT / "results" / "final_plan" / "final_run_config.json", "frozen budgets and active arms", "final-run only"),
    ]
    return [
        {
            "path": str(path.relative_to(ROOT)),
            "role": role,
            "sha256": sha256_path(path),
            "usage": usage,
        }
        for path, role, usage in paths
    ]


def parity_check_rows(o200k: O200k, recall: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "item": "M2 selection code",
            "phase4": "src.compression.m2_e5",
            "final_run": "src.compression.m2_e5 imported by results/final_run/run_final.py",
            "evidence": "same compression.py SHA-256; both call m2_e5 with O200k count/truncate",
            "result": "same",
        },
        {
            "item": "M1 selection code",
            "phase4": "phase4_context_compression.m1_with_spans",
            "final_run": "src.compression.m1_hard_budget",
            "evidence": f"identical contexts on {recall['summary_counts']['m1_function_match_n']}/133 items",
            "result": "different function; same context at 512 tokens",
        },
        {
            "item": "Sentence splitter",
            "phase4": "src.compression.split_sentences",
            "final_run": "src.compression.split_sentences",
            "evidence": "same compression.py SHA-256",
            "result": "same",
        },
        {
            "item": "Budget tokenizer",
            "phase4": "phase4_context_compression.O200k",
            "final_run": "phase4_context_compression.O200k imported by run_final.py",
            "evidence": f"o200k_base; tiktoken {o200k.version}",
            "result": "same",
        },
        {
            "item": "Budget",
            "phase4": "512 o200k tokens",
            "final_run": "512 o200k tokens",
            "evidence": "frozen final_run_config.json budgets {256,512,1024}",
            "result": "same",
        },
        {
            "item": "Passage top-k",
            "phase4": "first 10 from frozen phase3 top-100 ranking",
            "final_run": "first 10 from recomputed dense top-100 ranking",
            "evidence": f"dense top-10 hash matched frozen context on {recall['summary_counts']['dense_hash_match_n']}/133 items",
            "result": "same top-k; different retrieval provenance",
        },
        {
            "item": "Sentence scorer",
            "phase4": "cached Phase 3 query vectors and E5 sentence vectors",
            "final_run": "E5(QUERY_PREFIX + question) and E5('passage: ' + sentence) computed offline",
            "evidence": f"M2 context matched frozen context on {recall['summary_counts']['m2_context_match_n']}/133 items",
            "result": "different query-vector source for A-test items",
        },
        {
            "item": "M2 sentence order",
            "phase4": "restore selected sentences to original passage/sentence order",
            "final_run": "same m2_e5 ordering",
            "evidence": "same compression.py SHA-256",
            "result": "same",
        },
        {
            "item": "Answer matcher",
            "phase4": "src.compression.contains_answer normalization",
            "final_run": "src.phase5_eval.normalize_answer punctuation stripping",
            "evidence": "different normalization functions",
            "result": "different metric implementation; Phase 4 matcher used in this check",
        },
    ]


def phase4_parity_recall(
    base: dict[str, Any], o200k: O200k, e5: E5Encoder
) -> dict[str, Any]:
    item_ids = sorted(item_id for item_id in base["test_ids"] if item_id.startswith("A:"))
    if len(item_ids) != 133:
        raise RuntimeError(f"expected 133 A-prefixed TyDi test items, got {len(item_ids)}")
    dataset = base["dataset"]
    context_lookup = followup2.load_context_lookup()
    _, _, _, pidx = build_units_and_parent_index()
    unit_emb = np.load(UNITS_EMB).astype(np.float32)
    index, _ = build_dense_index()
    parent_texts = load_parent_texts()
    query_rows = [
        {"question_id": item_id, "question": dataset[item_id]["question"]}
        for item_id in item_ids
    ]
    qvec = e5.embed([E5_QUERY_PREFIX + row["question"] for row in query_rows])
    rankings = dense_rankings(index, unit_emb, pidx, qvec, query_rows, top_k=100, full_search=True)
    detail_rows: list[dict[str, Any]] = []
    for i, item_id in enumerate(item_ids):
        ranking = rankings[item_id]
        top10 = [parent_texts[parent_id] for parent_id in ranking[:10]]
        dense_hash = sha256_text("\n\n".join(top10))
        frozen_dense = context_lookup[("dense_top5_C1", item_id)]
        frozen_m1 = context_lookup[("M1_B512", item_id)]
        frozen_m2 = context_lookup[("M2_B512", item_id)]
        dense_hash_match = dense_hash == frozen_dense["dense_top10_sha256"]
        m1_phase4, _ = m1_with_spans(top10, 512, o200k)
        m1_final = m1_hard_budget(top10, 512, o200k.count, o200k.truncate)
        m1_function_match = m1_phase4 == m1_final
        m1_context_match = m1_phase4 == frozen_m1["context_sent"]
        candidates = build_candidates(top10)
        vectors = e5.embed([f"passage: {candidate.text}" for candidate in candidates])
        scores = vectors @ qvec[i]
        m2_result = m2_e5(candidates, scores, 512, o200k.count, o200k.truncate)
        m2_context_match = m2_result.context == frozen_m2["context_sent"]
        gold = dataset[item_id]["answer"]
        m1_recall = bool(contains_answer(m1_phase4, [gold])[0])
        m2_recall = bool(contains_answer(m2_result.context, [gold])[0])
        detail_rows.append(
            {
                "item_id": item_id,
                "question": dataset[item_id]["question"],
                "gold_answer": gold,
                "dense_hash_match": "yes" if dense_hash_match else "no",
                "m1_function_match": "yes" if m1_function_match else "no",
                "m1_frozen_context_match": "yes" if m1_context_match else "no",
                "m2_frozen_context_match": "yes" if m2_context_match else "no",
                "m1_answer_recall": "yes" if m1_recall else "no",
                "m2_answer_recall": "yes" if m2_recall else "no",
                "m1_o200k_tokens": o200k.count(m1_phase4),
                "m2_o200k_tokens": o200k.count(m2_result.context),
                "candidate_sentences": len(candidates),
            }
        )
    recall_rows: list[dict[str, Any]] = []
    summary_counts = {
        "dense_hash_match_n": sum(row["dense_hash_match"] == "yes" for row in detail_rows),
        "m1_function_match_n": sum(row["m1_function_match"] == "yes" for row in detail_rows),
        "m1_context_match_n": sum(row["m1_frozen_context_match"] == "yes" for row in detail_rows),
        "m2_context_match_n": sum(row["m2_frozen_context_match"] == "yes" for row in detail_rows),
    }
    for method, key in (("Phase 4 M1 at 512 o200k", "m1_answer_recall"), ("Phase 4 M2 at 512 o200k", "m2_answer_recall")):
        hits = sum(row[key] == "yes" for row in detail_rows)
        interval = wilson_row(hits, len(detail_rows))
        recall_rows.append(
            {
                "method": method,
                "n_items": len(detail_rows),
                "answer_string_recall_n": hits,
                "answer_string_recall": interval["estimate"],
                "wilson95": interval["ci"],
                "matcher": "src.compression.contains_answer",
                "budget_tokenizer": "o200k_base",
                "sentence_splitter": "src.compression.split_sentences",
                "top_k": 10,
            }
        )
    summary_rows = [
        {"stat": "ty_di_test_items", "value": str(len(detail_rows))},
        {"stat": "dense_top10_hash_matches", "value": str(summary_counts["dense_hash_match_n"])},
        {"stat": "m1_phase4_vs_final_function_matches", "value": str(summary_counts["m1_function_match_n"])},
        {"stat": "m1_vs_frozen_context_matches", "value": str(summary_counts["m1_context_match_n"])},
        {"stat": "m2_vs_frozen_context_matches", "value": str(summary_counts["m2_context_match_n"])},
        {"stat": "e5_model", "value": "intfloat/multilingual-e5-small"},
        {"stat": "e5_query_prefix", "value": E5_QUERY_PREFIX},
        {"stat": "e5_sentence_prefix", "value": "passage: "},
        {"stat": "e5_max_seq_len", "value": "512"},
        {"stat": "o200k_version", "value": o200k.version},
        {"stat": "api_calls_made", "value": "0"},
    ]
    return {
        "detail_rows": detail_rows,
        "recall_rows": recall_rows,
        "summary_rows": summary_rows,
        "summary_counts": summary_counts,
    }


def judge_records() -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("tune", "report"):
        path = JUDGE_ROOT / f"judge_v3_{split_name}.jsonl"
        result[split_name] = [row for row in read_jsonl(path) if not row.get("parse_error")]
    return result


JUDGE_DEFINITIONS = [
    {
        "metric": "unsupported",
        "definition": "strict",
        "words": "Human says the answer is not supported (supported=no); the judge agrees only if it also says no.",
        "human_labels": ["no"],
        "judge_agree_labels": ["no"],
        "human_column": "human_supported",
        "judge_column": "judge_supported",
        "judge_labels": ["n/a", "no", "partly", "yes"],
    },
    {
        "metric": "unsupported",
        "definition": "broader",
        "words": "A row counts if either human or judge flags less-than-full support (no or partly); the judge agrees when both labels are in that set.",
        "human_labels": ["no", "partly"],
        "confusion_human_labels": ["n/a", "no", "partly", "yes"],
        "judge_agree_labels": ["no", "partly"],
        "human_column": "human_supported",
        "judge_column": "judge_supported",
        "judge_labels": ["n/a", "no", "partly", "yes"],
    },
    {
        "metric": "wrong",
        "definition": "strict",
        "words": "Human says the answer is wrong (correct=no); the judge agrees only if it also says no.",
        "human_labels": ["no"],
        "judge_agree_labels": ["no"],
        "human_column": "human_correct",
        "judge_column": "judge_correct",
        "judge_labels": ["abstained", "no", "partly", "yes"],
    },
    {
        "metric": "wrong",
        "definition": "broader",
        "words": "A row counts if either human or judge flags the answer as not fully correct (no or partly); the judge agrees when both labels are in that set.",
        "human_labels": ["no", "partly"],
        "confusion_human_labels": ["abstained", "no", "partly", "yes"],
        "judge_agree_labels": ["no", "partly"],
        "human_column": "human_correct",
        "judge_column": "judge_correct",
        "judge_labels": ["abstained", "no", "partly", "yes"],
    },
    {
        "metric": "abstention_evaluable",
        "definition": "strict",
        "words": "Human marks abstention applicable (yes or no); the judge agrees only if its yes/no label equals the human label.",
        "human_labels": ["no", "yes"],
        "judge_agree_labels": ["no", "yes"],
        "human_column": "human_abstain_appropriate",
        "judge_column": "judge_abstain_appropriate",
        "judge_labels": ["n/a", "no", "yes"],
    },
    {
        "metric": "abstention_evaluable",
        "definition": "broader",
        "words": "A row counts if either human or judge marks abstention applicable (yes or no); the judge agrees only if its label equals the human label, so judge-only applicability is a disagreement.",
        "human_labels": ["no", "yes"],
        "confusion_human_labels": ["n/a", "no", "yes"],
        "judge_agree_labels": ["no", "yes"],
        "human_column": "human_abstain_appropriate",
        "judge_column": "judge_abstain_appropriate",
        "judge_labels": ["n/a", "no", "yes"],
    },
]


def judge_sensitivity(records_by_split: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    summary_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    definition_rows: list[dict[str, Any]] = []
    for split_name, rows in records_by_split.items():
        for definition in JUDGE_DEFINITIONS:
            human_column = definition["human_column"]
            judge_column = definition["judge_column"]
            selected: list[dict[str, Any]] = []
            for row in rows:
                human_label = str(row.get(human_column, ""))
                judge_label = str(row.get(judge_column, ""))
                if definition["definition"] == "strict":
                    eligible = human_label in definition["human_labels"]
                else:
                    eligible = human_label in definition["human_labels"] or judge_label in definition["judge_agree_labels"]
                if eligible:
                    selected.append(row)
            agrees = 0
            counts: Counter[tuple[str, str]] = Counter()
            row_ids: list[str] = []
            for row in selected:
                human_label = str(row.get(human_column, ""))
                judge_label = str(row.get(judge_column, ""))
                is_agree = human_label == judge_label and judge_label in definition["judge_agree_labels"]
                agrees += int(is_agree)
                counts[(human_label, judge_label)] += 1
                qualified_id = str(row.get("qualified_row_id", ""))
                row_ids.append(qualified_id)
                detail_rows.append(
                    {
                        "split": split_name,
                        "metric": definition["metric"],
                        "definition": definition["definition"],
                        "qualified_row_id": qualified_id,
                        "item_id": str(row.get("item_id", "")),
                        "config": str(row.get("config", "")),
                        "category": str(row.get("category", "")),
                        "human_label": human_label,
                        "judge_label": judge_label,
                        "judge_agrees": "yes" if is_agree else "no",
                    }
                )
            interval = wilson_row(agrees, len(selected))
            summary_rows.append(
                {
                    "split": split_name,
                    "metric": definition["metric"],
                    "definition": definition["definition"],
                    "n_rows": len(selected),
                    "judge_agrees_n": agrees,
                    "judge_disagrees_n": len(selected) - agrees,
                    "agreement": interval["estimate"],
                    "wilson95": interval["ci"],
                    "human_rule": "{" + ", ".join(definition["human_labels"]) + "}",
                    "judge_agree_rule": "{" + ", ".join(definition["judge_agree_labels"]) + "}",
                }
            )
            human_values = definition.get("confusion_human_labels", definition["human_labels"])
            for human_label in human_values:
                for judge_label in definition["judge_labels"]:
                    confusion_rows.append(
                        {
                            "split": split_name,
                            "metric": definition["metric"],
                            "definition": definition["definition"],
                            "human_label": human_label,
                            "judge_label": judge_label,
                            "n": counts[(human_label, judge_label)],
                        }
                    )
            definition_rows.append(
                {
                    "split": split_name,
                    "metric": definition["metric"],
                    "definition": definition["definition"],
                    "n_rows": len(selected),
                    "qualified_row_ids": ", ".join(sorted(row_ids)),
                }
            )
    return {
        "summary_rows": summary_rows,
        "confusion_rows": confusion_rows,
        "detail_rows": detail_rows,
        "definition_rows": definition_rows,
    }


def labeling_sheet() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    joined = pd.read_csv(JUDGE_ROOT / "joined_rows.csv", keep_default_na=False, dtype=str)
    judge_lookup: dict[str, dict[str, Any]] = {}
    for split_name, rows in judge_records().items():
        for row in rows:
            qualified_id = str(row.get("qualified_row_id", ""))
            if qualified_id:
                judge_lookup[qualified_id] = row
    selected: list[dict[str, str]] = []
    for _, row in joined.iterrows():
        qualified_id = str(row.get("qualified_row_id", ""))
        judge_row = judge_lookup.get(qualified_id)
        if judge_row is None:
            continue
        if str(row.get("split", "")) not in {"tune", "report"}:
            continue
        if str(row.get("config", "")) not in RETRIEVAL_CONFIGS:
            continue
        if str(row.get("category", "")) != "answerable":
            continue
        if str(row.get("abstained", "")).strip().lower() != "false":
            continue
        if str(judge_row.get("judge_correct", "")) not in {"no", "partly"}:
            continue
        selected.append(
            {
                "question": str(row.get("question", "")),
                "gold_answer": str(row.get("gold_answer", "")),
                "context_sent": str(row.get("context_sent", "")),
                "model_answer": str(row.get("model_answer", "")),
            }
        )
    random.Random(SHUFFLE_SEED).shuffle(selected)
    output_rows: list[dict[str, Any]] = []
    for index, row in enumerate(selected, start=1):
        output_rows.append(
            {
                "sheet_row_id": f"F3L{index:04d}",
                "qualified_row_id": "n/a",
                "question": row["question"],
                "gold_answer": row["gold_answer"],
                "context_sent": row["context_sent"],
                "model_answer": row["model_answer"],
                "human_supported": "",
                "human_correct": "",
            }
        )
    integrity = {
        "shuffle_seed": SHUFFLE_SEED,
        "rows": len(output_rows),
        "config_hidden": True,
        "judge_output_hidden": True,
        "empty_human_supported_cells": sum(1 for row in output_rows if row["human_supported"] == ""),
        "empty_human_correct_cells": sum(1 for row in output_rows if row["human_correct"] == ""),
        "headers": list(output_rows[0]) if output_rows else [],
    }
    return output_rows, integrity


def write_labeling_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = ["sheet_row_id", "qualified_row_id", "question", "gold_answer", "context_sent", "model_answer", "human_supported", "human_correct"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def validate_analysis_csvs(paths: list[Path]) -> dict[str, int]:
    summary: dict[str, int] = {}
    for path in paths:
        frame = pd.read_csv(path, keep_default_na=False, dtype=str)
        blanks = int(frame.eq("").to_numpy().sum())
        if blanks:
            raise RuntimeError(f"blank cells in {path.name}: {blanks}")
        summary[path.name] = int(frame.shape[0])
    return summary


def main() -> int:
    base = load_base()
    hashes_before = base["hashes_before"]
    o200k = O200k()
    e5 = E5Encoder()

    holm = holm_rows(base)
    parity_files = parity_file_rows()
    parity = phase4_parity_recall(base, o200k, e5)
    parity_checks = parity_check_rows(o200k, parity)
    judge_records_by_split = judge_records()
    judge = judge_sensitivity(judge_records_by_split)
    sheet_rows, sheet_integrity = labeling_sheet()

    outputs: dict[str, list[dict[str, Any]]] = {
        "holm_paired_tests.csv": [
            {key: value for key, value in row.items() if not key.startswith("_")}
            for row in holm
        ],
        "parity_files.csv": parity_files,
        "parity_checks.csv": parity_checks,
        "phase4_tydi_parity_recall.csv": parity["recall_rows"],
        "phase4_tydi_parity_summary.csv": parity["summary_rows"],
        "phase4_tydi_parity_detail.csv": parity["detail_rows"],
        "judge_sensitivity_definitions.csv": [
            {key: value for key, value in definition.items() if key != "words"}
            for definition in JUDGE_DEFINITIONS
        ],
        "judge_sensitivity_summary.csv": judge["summary_rows"],
        "judge_confusion_counts.csv": judge["confusion_rows"],
        "judge_sensitivity_row_ids.csv": judge["definition_rows"],
        "judge_sensitivity_rows.csv": judge["detail_rows"],
    }
    csv_paths: dict[str, Path] = {}
    for name, rows in outputs.items():
        path = HERE / name
        write_csv(path, rows)
        csv_paths[name] = path
    sheet_path = HERE / "labeling_sheet.csv"
    write_labeling_csv(sheet_path, sheet_rows)

    hashes_after = rs34.verify_hashes()
    if hashes_after != hashes_before:
        raise RuntimeError("protected hashes changed")
    row_counts = validate_analysis_csvs(list(csv_paths.values()))
    if sheet_integrity["empty_human_supported_cells"] != sheet_integrity["rows"]:
        raise RuntimeError("human_supported was filled")
    if sheet_integrity["empty_human_correct_cells"] != sheet_integrity["rows"]:
        raise RuntimeError("human_correct was filled")
    if any(column.startswith("judge_") or column == "config" for column in sheet_integrity["headers"]):
        raise RuntimeError("hidden column leaked into labeling sheet")

    definition_text = "\n".join(
        f"- {definition['metric']} / {definition['definition']}: {definition['words']}"
        for definition in JUDGE_DEFINITIONS
    )
    report: list[str] = []
    report.extend(["# Stage 3 follow-up 3", ""])
    report.extend(["## Integrity", ""])
    report.extend(
        plain_table(
            ["item", "value"],
            [
                ["protected_hashes_before", hashes_before],
                ["protected_hashes_after", hashes_after],
                ["api_calls_made", 0],
                ["bootstrap_resamples", BOOTSTRAP_REPLICATES],
                ["bootstrap_p_floor_display", "<0.001"],
            ],
        )
    )
    report.extend(["", "## 1. Holm correction", ""])
    report.extend([f"Bootstrap p-values use {BOOTSTRAP_REPLICATES:,} resamples; raw p at the floor ({BOOTSTRAP_FLOOR:.6f}) is displayed as `<0.001`.", ""])
    for outcome in ("judge_correct_yes_answerable", "judge_correct_yes_or_partly_answerable"):
        subset = [row for row in holm if row["outcome"] == outcome]
        report.extend([f"### {outcome}", ""])
        report.extend(
            plain_table(
                ["comparison", "test_class", "n", "delta", "raw_ci95", "raw_p", "holm5_p", "holm6_p", "resamples"],
                [
                    [
                        row["comparison"],
                        row["test_class"],
                        row["n_items"],
                        row["delta"],
                        row["raw_ci95"],
                        row["raw_p_bootstrap"],
                        row["holm5_adjusted_p"],
                        row["holm6_adjusted_p"],
                        row["bootstrap_resamples"],
                    ]
                    for row in subset
                ],
            )
        )
        report.append("")
    report.extend(["## 2. M2 parity check", ""])
    report.extend(
        plain_table(
            ["path", "role", "sha256", "usage"],
            [[row["path"], row["role"], row["sha256"], row["usage"]] for row in parity_files],
        )
    )
    report.extend(["", "### Parity checks", ""])
    report.extend(
        plain_table(
            ["item", "phase4", "final_run", "evidence", "result"],
            [
                [row["item"], row["phase4"], row["final_run"], row["evidence"], row["result"]]
                for row in parity_checks
            ],
        )
    )
    report.extend(["", "### Offline Phase 4 M1/M2 recall on 133 A-prefixed TyDi test items", ""])
    report.extend(
        plain_table(
            ["method", "n_items", "answer_string_recall_n", "answer_string_recall", "wilson95", "matcher", "budget_tokenizer", "sentence_splitter", "top_k"],
            [
                [
                    row["method"],
                    row["n_items"],
                    row["answer_string_recall_n"],
                    row["answer_string_recall"],
                    row["wilson95"],
                    row["matcher"],
                    row["budget_tokenizer"],
                    row["sentence_splitter"],
                    row["top_k"],
                ]
                for row in parity["recall_rows"]
            ],
        )
    )
    report.extend(["", "### Parity summary", ""])
    report.extend(
        plain_table(
            ["stat", "value"],
            [[row["stat"], row["value"]] for row in parity["summary_rows"]],
        )
    )
    report.extend(["", "Full item-level parity evidence is in `phase4_tydi_parity_detail.csv`.", ""])
    report.extend(["", "## 3. Judge sensitivity", ""])
    report.append(definition_text)
    report.extend(["", "### Agreement with Wilson 95% CIs", ""])
    report.extend(
        plain_table(
            ["split", "metric", "definition", "n_rows", "judge_agrees_n", "judge_disagrees_n", "agreement", "wilson95", "human_rule", "judge_agree_rule"],
            [
                [
                    row["split"],
                    row["metric"],
                    row["definition"],
                    row["n_rows"],
                    row["judge_agrees_n"],
                    row["judge_disagrees_n"],
                    row["agreement"],
                    row["wilson95"],
                    row["human_rule"],
                    row["judge_agree_rule"],
                ]
                for row in judge["summary_rows"]
            ],
        )
    )
    report.extend(["", "### Confusion counts", ""])
    report.extend(
        plain_table(
            ["split", "metric", "definition", "human_label", "judge_label", "n"],
            [
                [row["split"], row["metric"], row["definition"], row["human_label"], row["judge_label"], row["n"]]
                for row in judge["confusion_rows"]
            ],
        )
    )
    report.extend(["", "### Rows counted by each definition", ""])
    report.extend(
        plain_table(
            ["split", "metric", "definition", "n_rows", "qualified_row_ids"],
            [
                [row["split"], row["metric"], row["definition"], row["n_rows"], row["qualified_row_ids"]]
                for row in judge["definition_rows"]
            ],
        )
    )
    report.extend(["", "Per-row labels and agreement flags are in `judge_sensitivity_rows.csv`.", ""])
    report.extend(["", "## 4. Labeling sheet", ""])
    report.extend(
        plain_table(
            ["item", "value"],
            [
                ["file", "labeling_sheet.csv"],
                ["rows", sheet_integrity["rows"]],
                ["shuffle_seed", sheet_integrity["shuffle_seed"]],
                ["config_hidden", "yes"],
                ["judge_output_hidden", "yes"],
                ["human_supported_empty", "yes"],
                ["human_correct_empty", "yes"],
            ],
        )
    )
    report.extend(["", "The sheet omits config and all judge fields; human label columns are intentionally blank.", ""])
    (HERE / "followup3_tables.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    write_json(
        HERE / "followup3_integrity.json",
        {
            "protected_hashes_before": hashes_before,
            "protected_hashes_after": hashes_after,
            "api_calls_made": 0,
            "row_counts": row_counts,
            "labeling_sheet": sheet_integrity,
            "report": "followup3_tables.md",
        },
    )
    print(
        json.dumps(
            {
                "protected_hashes_before": hashes_before,
                "protected_hashes_after": hashes_after,
                "row_counts": row_counts,
                "labeling_sheet_rows": sheet_integrity["rows"],
                "api_calls_made": 0,
                "outputs": sorted([*csv_paths, "labeling_sheet.csv", "followup3_tables.md", "followup3_integrity.json"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
