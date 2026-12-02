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
STAGE4_REPORT = ROOT / "results" / "final_run" / "stage4_report.json"
PHASE4_DIR = BANGLA_ROOT / "results"
PHASE4_REPORT_CSV = PHASE4_DIR / "phase4_results_all.csv"
PHASE4_PER_QUERY = PHASE4_DIR / "phase4_per_query_metrics.jsonl"
PHASE4_SPLIT = PHASE4_DIR / "phase4_tydi_split.json"
FOLLOWUP3_SHEET = ANALYSIS_DIR / "followup3" / "labeling_sheet.csv"

sys.path.insert(0, str(ANALYSIS_DIR))
sys.path.insert(0, str(ROOT / "results" / "final_run"))
sys.path.insert(0, str(BANGLA_ROOT))
sys.path.insert(0, str(BANGLA_ROOT / "experiments"))

import run_stage3_analysis as analysis
import run_stage3_stage4 as rs34

src_path = (BANGLA_ROOT / "src").resolve()
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != src_path]

import phase4_context_compression as p4

from src.compression import build_candidates, contains_answer, m1_hard_budget, m2_e5

followup2_path = ANALYSIS_DIR / "followup2" / "run_followup2.py"
followup2_spec = importlib.util.spec_from_file_location("followup2_runner", followup2_path)
followup2 = importlib.util.module_from_spec(followup2_spec)
followup2_spec.loader.exec_module(followup2)

followup3_path = ANALYSIS_DIR / "followup3" / "run_followup3.py"
followup3_spec = importlib.util.spec_from_file_location("followup3_runner", followup3_path)
followup3 = importlib.util.module_from_spec(followup3_spec)
followup3_spec.loader.exec_module(followup3)

write_csv = followup2.write_csv
write_json = followup2.write_json
plain_table = followup2.plain_table
interval_text = followup2.interval_text
read_jsonl = followup2.read_jsonl
wilson_row = followup2.wilson_row
load_base = followup2.load_base
p_value_text = followup3.p_value_text

BOOTSTRAP_REPLICATES = followup2.analysis.BOOT_REPLICATES
BOOTSTRAP_SEED = followup2.analysis.BOOT_SEED
CI_LOW = followup2.analysis.CI_LOW
CI_HIGH = followup2.analysis.CI_HIGH
FAIL = followup2.FAIL

PHASE4_BUDGETS = (256, 512, 1024)
PHASE4_METHODS = ("M1", "M2")
PHASE4_DATASET = "tydi_heldout"
PHASE4_RETRIEVER = "Dense (e5-small)"
PHASE4_DENSE_SYSTEM = "Dense (e5-small)"
PHASE4_SYSTEMS = ("Dense (e5-small)", "Hybrid (RRF)")

RETRIEVAL_ARMS = ("dense_top5_C1", "M1_B512", "M2_B512")
LABEL_SHEET_SEED = 20261201
POSITIVE_SAMPLE_N = 30

UNSUPPORTED_DEFINITIONS = (
    {
        "definition": "strict",
        "words": "Human supported=no; judge agrees only when judge supported=no.",
        "family": "strict",
    },
    {
        "definition": "broader",
        "words": "Row counts if human or judge supported is no or partly; judge agrees only when the labels are equal and in {no, partly}.",
        "family": "broader",
    },
)

SUPPORTED_ORDER = ("n/a", "no", "partly", "yes")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def finite(value: Any, digits: int = 4) -> str:
    if value is None or isinstance(value, str):
        return FAIL
    if isinstance(value, float) and not math.isfinite(value):
        return FAIL
    return f"{value:.{digits}f}"


def interval(low: Any, high: Any, digits: int = 4) -> str:
    return interval_text(low, high, digits)


def unique_labels(values: list[str]) -> list[str]:
    return sorted(set(values))


def cohen_kappa(left: list[str], right: list[str]) -> float | None:
    if len(left) != len(right) or len(left) == 0:
        return None
    labels = unique_labels(left + right)
    n = len(left)
    observed = sum(a == b for a, b in zip(left, right)) / n
    expected = sum((left.count(label) / n) * (right.count(label) / n) for label in labels)
    if expected >= 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def bootstrap_kappa_ci(
    left: list[str],
    right: list[str],
    seed: int = BOOTSTRAP_SEED,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> tuple[float | None, float | None]:
    n = len(left)
    if n < 2:
        return None, None
    rng = np.random.default_rng(seed)
    values: list[float] = []
    left_arr = np.asarray(left, dtype=object)
    right_arr = np.asarray(right, dtype=object)
    for _ in range(replicates):
        idx = rng.integers(0, n, size=n)
        value = cohen_kappa(left_arr[idx].tolist(), right_arr[idx].tolist())
        if value is not None:
            values.append(value)
    if len(values) < replicates // 2:
        return None, None
    low, high = np.percentile(values, [CI_LOW, CI_HIGH])
    return float(low), float(high)


def kappa_text(left: list[str], right: list[str]) -> tuple[str, str]:
    kappa = cohen_kappa(left, right)
    low, high = bootstrap_kappa_ci(left, right)
    return finite(kappa), interval(low, high)


def context_state(context: str) -> str:
    text = str(context or "").strip()
    if text == "" or text.upper() == "NO CONTEXT":
        return "NO CONTEXT"
    return "WITH CONTEXT"


def normalize_supported(label: str, context: str) -> str:
    if context_state(context) == "NO CONTEXT":
        return "n/a"
    return str(label or "").strip().lower()


def normalize_correct(label: str) -> str:
    return str(label or "").strip().lower()


def selected_unsupported(human: str, judge: str, definition: str) -> bool:
    if definition == "strict":
        return human == "no"
    return human in {"no", "partly"} or judge in {"no", "partly"}


def agrees_unsupported(human: str, judge: str, definition: str) -> bool:
    labels = {"no"} if definition == "strict" else {"no", "partly"}
    return human == judge and judge in labels


def load_stage4_rows() -> list[dict[str, Any]]:
    report = json.loads(STAGE4_REPORT.read_text(encoding="utf-8"))
    rows = report["joined_rows"]
    if len(rows) != 60:
        raise RuntimeError(f"unexpected stage4 joined_rows: {len(rows)}")
    result: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["split"] = "audit"
        item["version"] = "audit"
        item["arm_id"] = str(row.get("arm_id") or row.get("config") or "")
        item["human_supported_raw"] = str(row.get("human_supported", "")).strip().lower()
        item["human_correct_raw"] = str(row.get("human_correct", "")).strip().lower()
        item["judge_supported"] = str(row.get("judge_supported", "")).strip().lower()
        item["judge_correct"] = str(row.get("judge_correct", "")).strip().lower()
        result.append(item)
    return result


def load_tune_report_rows() -> list[dict[str, Any]]:
    joined = pd.read_csv(JUDGE_ROOT / "joined_rows.csv", keep_default_na=False, dtype=str)
    joined_by_id = {str(row["qualified_row_id"]): row for _, row in joined.iterrows()}
    result: list[dict[str, Any]] = []
    for split_name in ("tune", "report"):
        path = JUDGE_ROOT / f"judge_v3_{split_name}.jsonl"
        for judge in read_jsonl(path):
            if judge.get("parse_error"):
                continue
            qualified_id = str(judge.get("qualified_row_id", ""))
            joined_row = joined_by_id.get(qualified_id)
            if joined_row is None:
                raise RuntimeError(f"missing joined context for {qualified_id}")
            result.append(
                {
                    "split": split_name,
                    "qualified_row_id": qualified_id,
                    "item_id": str(judge.get("item_id", "")),
                    "arm_id": str(joined_row.get("config", "")),
                    "context_sent": str(joined_row.get("context_sent", "")),
                    "human_supported_raw": str(judge.get("human_supported", "")).strip().lower(),
                    "human_correct_raw": str(judge.get("human_correct", "")).strip().lower(),
                    "judge_supported": str(judge.get("judge_supported", "")).strip().lower(),
                    "judge_correct": str(judge.get("judge_correct", "")).strip().lower(),
                }
            )
    return result


def rows_by_split() -> dict[str, list[dict[str, Any]]]:
    return {
        "tune": [row for row in load_tune_report_rows() if row["split"] == "tune"],
        "report": [row for row in load_tune_report_rows() if row["split"] == "report"],
        "audit": load_stage4_rows(),
    }


def normalization_rows(rows_by_split_value: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for split_name, rows in rows_by_split_value.items():
        no_context = [row for row in rows if context_state(row["context_sent"]) == "NO CONTEXT"]
        literal = sum(1 for row in rows if str(row["context_sent"]).strip().upper() == "NO CONTEXT")
        empty = sum(1 for row in rows if str(row["context_sent"]).strip() == "")
        changed = sum(
            1
            for row in rows
            if row["human_supported_raw"] != normalize_supported(row["human_supported_raw"], row["context_sent"])
        )
        no_context_na = sum(1 for row in no_context if row["human_supported_raw"] == "n/a")
        result.append(
            {
                "split": split_name,
                "rows": len(rows),
                "no_context_rows": len(no_context),
                "literal_NO_CONTEXT_rows": literal,
                "empty_context_rows": empty,
                "no_context_raw_human_supported_na": no_context_na,
                "normalized_label_changes": changed,
            }
        )
    return result


def unsupported_analysis(rows_by_split_value: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    for split_name, rows in rows_by_split_value.items():
        for version in ("raw", "normalized"):
            for definition_spec in UNSUPPORTED_DEFINITIONS:
                definition = definition_spec["definition"]
                selected: list[dict[str, Any]] = []
                for row in rows:
                    human = (
                        row["human_supported_raw"]
                        if version == "raw"
                        else normalize_supported(row["human_supported_raw"], row["context_sent"])
                    )
                    judge = row["judge_supported"]
                    if selected_unsupported(human, judge, definition):
                        selected.append(dict(row, _human=human))
                human_values = [row["_human"] for row in selected]
                judge_values = [row["judge_supported"] for row in selected]
                agrees = sum(1 for row in selected if agrees_unsupported(row["_human"], row["judge_supported"], definition))
                counts = Counter(zip(human_values, judge_values))
                interval_row = wilson_row(agrees, len(selected))
                kappa_value, kappa_ci = kappa_text(human_values, judge_values)
                summary_rows.append(
                    {
                        "split": split_name,
                        "metric": "unsupported",
                        "definition": definition,
                        "version": version,
                        "n_rows": len(selected),
                        "judge_agrees_n": agrees,
                        "judge_disagrees_n": len(selected) - agrees,
                        "agreement": interval_row["estimate"],
                        "wilson95": interval_row["ci"],
                        "kappa": kappa_value,
                        "kappa95": kappa_ci,
                        "human_rule": "{no}" if definition == "strict" else "{no, partly}",
                        "judge_agree_rule": "{no}" if definition == "strict" else "{no, partly}",
                    }
                )
                for row in selected:
                    detail_rows.append(
                        {
                            "split": split_name,
                            "metric": "unsupported",
                            "definition": definition,
                            "version": version,
                            "qualified_row_id": str(row.get("qualified_row_id", "")),
                            "item_id": str(row.get("item_id", "")),
                            "arm_id": str(row.get("arm_id", "")),
                            "context_state": context_state(row["context_sent"]),
                            "human_supported_raw": row["human_supported_raw"],
                            "human_supported_used": row["_human"],
                            "human_correct": row["human_correct_raw"],
                            "judge_supported": row["judge_supported"],
                            "judge_correct": row["judge_correct"],
                            "judge_agrees": "yes" if agrees_unsupported(row["_human"], row["judge_supported"], definition) else "no",
                            "cell_count": counts[(row["_human"], row["judge_supported"])],
                        }
                    )
    return {"summary_rows": summary_rows, "detail_rows": detail_rows}


def supported_agreement_rows(rows_by_split_value: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for split_name, rows in rows_by_split_value.items():
        for version in ("raw", "normalized"):
            human = [
                row["human_supported_raw"]
                if version == "raw"
                else normalize_supported(row["human_supported_raw"], row["context_sent"])
                for row in rows
            ]
            judge = [row["judge_supported"] for row in rows]
            agrees = sum(a == b for a, b in zip(human, judge))
            interval_row = wilson_row(agrees, len(rows))
            kappa_value, kappa_ci = kappa_text(human, judge)
            result.append(
                {
                    "split": split_name,
                    "version": version,
                    "n_rows": len(rows),
                    "agrees_n": agrees,
                    "agreement": interval_row["estimate"],
                    "wilson95": interval_row["ci"],
                    "kappa": kappa_value,
                    "kappa95": kappa_ci,
                    "confusion": " | ".join(
                        f"{human_label}->{judge_label}:{count}"
                        for (human_label, judge_label), count in sorted(Counter(zip(human, judge)).items())
                    ),
                }
            )
    return result


def cell_text(count: int, total: int) -> str:
    if total == 0:
        return "0; n/a"
    low, high = analysis.wilson_interval(count, total)
    return f"{count}; {count / total:.4f} [{low:.4f}, {high:.4f}]"


def with_context_confusion_rows(rows_by_split_value: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for split_name, rows in rows_by_split_value.items():
        for version in ("raw", "normalized"):
            context_rows = [row for row in rows if context_state(row["context_sent"]) == "WITH CONTEXT"]
            human = [
                row["human_supported_raw"]
                if version == "raw"
                else normalize_supported(row["human_supported_raw"], row["context_sent"])
                for row in context_rows
            ]
            judge = [row["judge_supported"] for row in context_rows]
            for human_label in ("no", "partly", "yes"):
                row_total = sum(1 for value in human if value == human_label)
                cells = {label: sum(1 for h, j in zip(human, judge) if h == human_label and j == label) for label in SUPPORTED_ORDER}
                result.append(
                    {
                        "split": split_name,
                        "version": version,
                        "human_supported": human_label,
                        "judge_na": cell_text(cells["n/a"], row_total),
                        "judge_no": cell_text(cells["no"], row_total),
                        "judge_partly": cell_text(cells["partly"], row_total),
                        "judge_yes": cell_text(cells["yes"], row_total),
                        "row_n": row_total,
                    }
                )
    return result


def phase4_rows() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    split = json.loads(PHASE4_SPLIT.read_text(encoding="utf-8"))
    heldout_ids = list(split["heldout_question_ids"])
    if len(heldout_ids) != 1390:
        raise RuntimeError(f"unexpected heldout count: {len(heldout_ids)}")
    questions = p4.load_questions("tydi_train")
    question_by_id = {row["question_id"]: row for row in questions}
    if set(heldout_ids) - set(question_by_id):
        raise RuntimeError("heldout ids missing from tydi_train questions")
    heldout_rows = [question_by_id[item_id] for item_id in heldout_ids]
    rankings = p4.load_rankings()
    needed_parents: set[str] = set()
    for item_id in heldout_ids:
        for system in PHASE4_SYSTEMS:
            needed_parents.update(rankings["tydi_train"][system][item_id][:10])
    parent_texts = p4.load_parent_texts(needed_parents)
    query_vectors = p4.load_query_vectors("tydi_train", questions)
    return heldout_rows, rankings, parent_texts, query_vectors


def load_phase4_frozen() -> dict[tuple[str, int, str], dict[str, Any]]:
    lookup: dict[tuple[str, int, str], dict[str, Any]] = {}
    with PHASE4_PER_QUERY.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("dataset") != PHASE4_DATASET or row.get("retriever") != PHASE4_RETRIEVER:
                continue
            if row.get("method") not in PHASE4_METHODS:
                continue
            budget = int(row.get("budget_tokens") or 0)
            if budget not in PHASE4_BUDGETS:
                continue
            lookup[(str(row["method"]), budget, str(row["question_id"]))] = row
    return lookup


def phase4_aggregate_table() -> dict[tuple[str, int], dict[str, Any]]:
    frame = pd.read_csv(PHASE4_REPORT_CSV, keep_default_na=False)
    subset = frame.loc[
        frame["dataset"].eq(PHASE4_DATASET)
        & frame["retriever"].eq(PHASE4_RETRIEVER)
        & frame["method"].isin(PHASE4_METHODS)
    ].copy()
    subset["budget_tokens"] = subset["budget_tokens"].astype(int)
    subset = subset.loc[subset["budget_tokens"].isin(PHASE4_BUDGETS)]
    result: dict[tuple[str, int], dict[str, Any]] = {}
    for _, row in subset.iterrows():
        result[(str(row["method"]), int(row["budget_tokens"]))] = row.to_dict()
    return result


def reproduce_phase4() -> dict[str, Any]:
    heldout_rows, rankings, parent_texts, query_vectors = phase4_rows()
    frozen = load_phase4_frozen()
    reported = phase4_aggregate_table()
    o200k = p4.O200k()
    e5 = p4.E5Encoder()
    detail_rows: list[dict[str, Any]] = []
    m1_function_matches = 0
    m1_function_checks = 0
    total = len(heldout_rows)
    for start in range(0, total, p4.CHUNK_QUERIES):
        chunk = heldout_rows[start:start + p4.CHUNK_QUERIES]
        chunk_items: list[dict[str, Any]] = []
        unique_sentences: set[str] = set()
        for row in chunk:
            item_id = row["question_id"]
            top10_ids = rankings["tydi_train"][PHASE4_DENSE_SYSTEM][item_id][:10]
            top10 = [parent_texts[parent_id] for parent_id in top10_ids]
            candidates = build_candidates(top10)
            for system in PHASE4_SYSTEMS:
                system_ids = rankings["tydi_train"][system][item_id][:10]
                system_passages = [parent_texts[parent_id] for parent_id in system_ids]
                for candidate in build_candidates(system_passages):
                    unique_sentences.add(candidate.text)
            chunk_items.append(
                {
                    "row": row,
                    "item_id": item_id,
                    "top10": top10,
                    "candidates": candidates,
                    "answers": [answer for answer in row.get("gold_answers", []) if answer],
                    "qvec": query_vectors[item_id],
                }
            )
        if unique_sentences:
            unique_texts = sorted(unique_sentences)
            vectors = e5.embed([f"passage: {text}" for text in unique_texts])
            vector_by_text = {text: vectors[i] for i, text in enumerate(unique_texts)}
        else:
            vector_by_text = {}
        for item in chunk_items:
            item_id = item["item_id"]
            row = item["row"]
            top10 = item["top10"]
            candidates = item["candidates"]
            answers = item["answers"]
            qvec = item["qvec"]
            if candidates:
                score_matrix = np.stack([vector_by_text[candidate.text] for candidate in candidates])
                scores = score_matrix @ qvec
            else:
                scores = np.zeros(0, dtype=np.float32)
            for budget in PHASE4_BUDGETS:
                phase4_m1_context, _ = p4.m1_with_spans(top10, budget, o200k)
                current_m1_context = m1_hard_budget(top10, budget, o200k.count, o200k.truncate)
                m1_function_checks += 1
                m1_function_matches += int(phase4_m1_context == current_m1_context)
                m2_result = m2_e5(candidates, scores, budget, o200k.count, o200k.truncate)
                contexts = {
                    "M1": current_m1_context,
                    "M2": m2_result.context,
                }
                for method, context in contexts.items():
                    tokens = o200k.count(context)
                    recall = bool(contains_answer(context, answers)[0]) if answers else False
                    phase4_row = frozen[(method, budget, item_id)]
                    phase4_tokens = int(phase4_row["o200k_tokens"])
                    phase4_recall = bool(phase4_row["answer_evidence_recall"])
                    detail_rows.append(
                        {
                            "method": method,
                            "budget_tokens": budget,
                            "question_id": item_id,
                            "source": row.get("source", ""),
                            "answerable": bool(row.get("answerable", False)),
                            "o200k_tokens": tokens,
                            "phase4_o200k_tokens": phase4_tokens,
                            "token_difference": tokens - phase4_tokens,
                            "answer_evidence_recall": "yes" if recall else "no",
                            "phase4_answer_evidence_recall": "yes" if phase4_recall else "no",
                            "recall_difference": int(recall) - int(phase4_recall),
                            "context_sha256": sha256_text(context),
                            "m1_function_match": "yes" if method != "M1" or phase4_m1_context == current_m1_context else "no",
                        }
                    )
        processed = start + len(chunk)
        if processed % 100 == 0 or processed == total:
            print(f"phase4_reproduction {processed}/{total}", file=sys.stderr)

    summary_rows: list[dict[str, Any]] = []
    for method in PHASE4_METHODS:
        for budget in PHASE4_BUDGETS:
            subset = [
                row
                for row in detail_rows
                if row["method"] == method and int(row["budget_tokens"]) == budget
            ]
            tokens = [int(row["o200k_tokens"]) for row in subset]
            recalls = [1.0 if row["answer_evidence_recall"] == "yes" else 0.0 for row in subset]
            token_boot = p4.bootstrap_mean([float(value) for value in tokens])
            recall_boot = p4.bootstrap_mean(recalls)
            report_row = reported[(method, budget)]
            report_tokens = float(report_row["mean_o200k_tokens"])
            report_recall = float(report_row["answer_evidence_recall"])
            summary_rows.append(
                {
                    "method": method,
                    "budget_tokens": budget,
                    "n_questions": len(subset),
                    "reproduced_mean_o200k_tokens": f"{token_boot['mean']:.6f}",
                    "reproduced_o200k_ci95": interval(token_boot["ci_low"], token_boot["ci_high"], 6),
                    "reported_mean_o200k_tokens": f"{report_tokens:.6f}",
                    "reported_o200k_ci95": interval(float(report_row["o200k_ci_low"]), float(report_row["o200k_ci_high"]), 6),
                    "token_difference": f"{token_boot['mean'] - report_tokens:.9f}",
                    "reproduced_answer_evidence_recall": f"{recall_boot['mean']:.6f}",
                    "reproduced_recall_ci95": interval(recall_boot["ci_low"], recall_boot["ci_high"], 6),
                    "reported_answer_evidence_recall": f"{report_recall:.6f}",
                    "reported_recall_ci95": interval(float(report_row["recall_ci_low"]), float(report_row["recall_ci_high"]), 6),
                    "recall_difference": f"{recall_boot['mean'] - report_recall:.9f}",
                    "token_mismatch_n": sum(1 for row in subset if int(row["token_difference"]) != 0),
                    "recall_mismatch_n": sum(1 for row in subset if int(row["recall_difference"]) != 0),
                }
            )
    differences = [
        row
        for row in detail_rows
        if int(row["token_difference"]) != 0 or int(row["recall_difference"]) != 0
    ]
    return {
        "detail_rows": detail_rows,
        "summary_rows": summary_rows,
        "difference_rows": differences,
        "m1_function_matches": m1_function_matches,
        "m1_function_checks": m1_function_checks,
        "o200k_version": o200k.version,
        "heldout_n": total,
    }

def cluster_bootstrap_delta(
    values_left: list[float],
    values_right: list[float],
    cluster_ids: list[str],
    seed: int = BOOTSTRAP_SEED,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    if not values_left or len(values_left) != len(values_right) or len(values_left) != len(cluster_ids):
        raise RuntimeError("paired delta inputs are invalid")
    roots = sorted(set(cluster_ids))
    root_index = {root: index for index, root in enumerate(roots)}
    counts = np.zeros(len(roots), dtype=float)
    sums_left = np.zeros(len(roots), dtype=float)
    sums_right = np.zeros(len(roots), dtype=float)
    for left, right, root in zip(values_left, values_right, cluster_ids):
        index = root_index[root]
        counts[index] += 1.0
        sums_left[index] += float(left)
        sums_right[index] += float(right)
    rng = np.random.default_rng(seed)
    deltas = np.empty(replicates, dtype=float)
    for replicate in range(replicates):
        sample = rng.integers(0, len(roots), size=len(roots))
        denominator = counts[sample].sum()
        deltas[replicate] = sums_left[sample].sum() / denominator - sums_right[sample].sum() / denominator
    low, high = np.percentile(deltas, [CI_LOW, CI_HIGH])
    point = float(np.mean(values_left) - np.mean(values_right))
    return {
        "n_items": len(values_left),
        "n_clusters": len(roots),
        "m1_recall": f"{float(np.mean(values_left)):.6f}",
        "m2_recall": f"{float(np.mean(values_right)):.6f}",
        "delta_m1_minus_m2": f"{point:.6f}",
        "ci_low": f"{float(low):.6f}",
        "ci_high": f"{float(high):.6f}",
        "ci95": interval(low, high, 6),
        "seed": seed,
        "bootstrap_resamples": replicates,
    }


def phase4_paired(phase4: dict[str, Any]) -> dict[str, Any]:
    subset = [
        row
        for row in phase4["detail_rows"]
        if int(row["budget_tokens"]) == 512 and row["method"] in ("M1", "M2")
    ]
    by_method_item = {
        method: {row["question_id"]: row for row in subset if row["method"] == method}
        for method in ("M1", "M2")
    }
    items = sorted(set(by_method_item["M1"]) & set(by_method_item["M2"]))
    left = [1.0 if by_method_item["M1"][item_id]["answer_evidence_recall"] == "yes" else 0.0 for item_id in items]
    right = [1.0 if by_method_item["M2"][item_id]["answer_evidence_recall"] == "yes" else 0.0 for item_id in items]
    return cluster_bootstrap_delta(left, right, items)


def test_group_paired(base: dict[str, Any], group: str) -> dict[str, Any]:
    records = base["records"]
    by_arm = {
        arm: {
            row["item_id"]: row
            for row in records
            if row["arm_id"] == arm and row["answerable"] and followup2.group_of(row["item_id"]) == group
        }
        for arm in ("M1_B512", "M2_B512")
    }
    items = sorted(set(by_arm["M1_B512"]) & set(by_arm["M2_B512"]))
    left = [1.0 if by_arm["M1_B512"][item_id]["evidence_recall"] else 0.0 for item_id in items]
    right = [1.0 if by_arm["M2_B512"][item_id]["evidence_recall"] else 0.0 for item_id in items]
    clusters = [base["clusters"].get(item_id, item_id) for item_id in items]
    result = cluster_bootstrap_delta(left, right, clusters)
    result["subset"] = group
    return result


def paired_recall_rows(base: dict[str, Any], phase4: dict[str, Any]) -> list[dict[str, Any]]:
    phase4_row = phase4_paired(phase4)
    phase4_row["subset"] = "Phase 4 held-out 1390"
    tydi = test_group_paired(base, "TyDi")
    tydi["subset"] = "Stage 3 test TyDi 133"
    drafted = test_group_paired(base, "drafted")
    drafted["subset"] = "Stage 3 test drafted 91"
    if tydi["n_items"] != 133:
        raise RuntimeError(f"expected 133 TyDi test items, got {tydi['n_items']}")
    if drafted["n_items"] != 91:
        raise RuntimeError(f"expected 91 drafted test items, got {drafted['n_items']}")
    return [phase4_row, tydi, drafted]


def labeling_sheet(base: dict[str, Any]) -> dict[str, Any]:
    records = base["records"]
    eligible = [
        row
        for row in records
        if row["arm_id"] in RETRIEVAL_ARMS and row["answerable"] and not row["abstained"]
    ]
    failed = [row for row in eligible if row["judge_correct"] != "yes"]
    positives = [row for row in eligible if row["judge_correct"] == "yes" and row["judge_supported"] == "yes"]
    rng = random.Random(LABEL_SHEET_SEED)
    if len(positives) < POSITIVE_SAMPLE_N:
        raise RuntimeError(f"not enough positive rows: {len(positives)}")
    sampled_positives = rng.sample(positives, POSITIVE_SAMPLE_N)
    combined = [("failed", row) for row in failed] + [("positive_sample", row) for row in sampled_positives]
    rng.shuffle(combined)
    sheet_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for index, (stratum, row) in enumerate(combined, start=1):
        sheet_row_id = f"F4L{index:04d}"
        sheet_rows.append(
            {
                "sheet_row_id": sheet_row_id,
                "question": row["question"],
                "gold_answer": row["gold_answer"],
                "context_sent": row["context_sent"],
                "model_answer": row["text"],
                "human_supported": "",
                "human_correct": "",
            }
        )
        key_rows.append(
            {
                "sheet_row_id": sheet_row_id,
                "stratum": stratum,
                "qualified_row_id": row["qualified_row_id"],
                "item_id": row["item_id"],
                "arm_id": row["arm_id"],
                "category": row["category"],
                "source_group": followup2.group_of(row["item_id"]),
                "context_state": context_state(row["context_sent"]),
                "judge_correct": row["judge_correct"],
                "judge_supported": row["judge_supported"],
                "judge_abstain_appropriate": row["judge_abstain_appropriate"],
                "gold_answer": row["gold_answer"],
                "model_answer": row["text"],
            }
        )
    by_arm = Counter(row["arm_id"] for _, row in combined)
    failed_by_arm = Counter(row["arm_id"] for row in failed)
    positive_by_arm = Counter(row["arm_id"] for row in sampled_positives)
    selection_rows = [
        {
            "stratum": "failed",
            "criterion": "retrieval arm answered answerable judge correct != yes",
            "rows": len(failed),
            "dense_top5_C1": failed_by_arm["dense_top5_C1"],
            "M1_B512": failed_by_arm["M1_B512"],
            "M2_B512": failed_by_arm["M2_B512"],
        },
        {
            "stratum": "positive_sample",
            "criterion": "retrieval arm answered answerable judge correct=yes supported=yes; seeded sample",
            "rows": len(sampled_positives),
            "dense_top5_C1": positive_by_arm["dense_top5_C1"],
            "M1_B512": positive_by_arm["M1_B512"],
            "M2_B512": positive_by_arm["M2_B512"],
        },
        {
            "stratum": "total",
            "criterion": "failed plus positive sample",
            "rows": len(combined),
            "dense_top5_C1": by_arm["dense_top5_C1"],
            "M1_B512": by_arm["M1_B512"],
            "M2_B512": by_arm["M2_B512"],
        },
    ]
    if len(sheet_rows) != len(key_rows):
        raise RuntimeError("sheet/key row count mismatch")
    hidden_columns = [column for column in sheet_rows[0] if column == "arm_id" or column.startswith("judge_")]
    if hidden_columns:
        raise RuntimeError(f"hidden columns leaked: {hidden_columns}")
    return {
        "sheet_rows": sheet_rows,
        "key_rows": key_rows,
        "selection_rows": selection_rows,
        "failed_rows": len(failed),
        "positive_pool_rows": len(positives),
        "positive_sample_rows": len(sampled_positives),
        "total_rows": len(combined),
        "seed": LABEL_SHEET_SEED,
        "eligible_rows": len(eligible),
    }


def write_sheet(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = ["sheet_row_id", "question", "gold_answer", "context_sent", "model_answer", "human_supported", "human_correct"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def write_empty_or_rows(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    if rows:
        write_csv(path, rows)
    else:
        pd.DataFrame(columns=columns).to_csv(path, index=False)


def validate_analysis_csvs(paths: list[Path]) -> dict[str, int]:
    result: dict[str, int] = {}
    for path in paths:
        frame = pd.read_csv(path, keep_default_na=False, dtype=str)
        blanks = int(frame.eq("").to_numpy().sum())
        if blanks:
            raise RuntimeError(f"blank cells in {path.name}: {blanks}")
        result[path.name] = int(frame.shape[0])
    return result


def phase4_difference_columns() -> list[str]:
    return [
        "method",
        "budget_tokens",
        "question_id",
        "source",
        "answerable",
        "o200k_tokens",
        "phase4_o200k_tokens",
        "token_difference",
        "answer_evidence_recall",
        "phase4_answer_evidence_recall",
        "recall_difference",
        "context_sha256",
        "m1_function_match",
    ]


def main() -> int:
    ensure_dir(HERE)
    base = load_base()
    split_rows = rows_by_split()
    normalization = normalization_rows(split_rows)
    unsupported = unsupported_analysis(split_rows)
    supported = supported_agreement_rows(split_rows)
    confusion = with_context_confusion_rows(split_rows)
    holm = followup3.holm_rows(base)
    phase4 = reproduce_phase4()
    paired = paired_recall_rows(base, phase4)
    sheet = labeling_sheet(base)

    outputs: dict[str, tuple[list[dict[str, Any]], list[str] | None]] = {
        "holm_paired_tests.csv": (
            [{key: value for key, value in row.items() if not key.startswith("_")} for row in holm],
            None,
        ),
        "normalization_audit.csv": (normalization, None),
        "unsupported_summary.csv": (unsupported["summary_rows"], None),
        "unsupported_rows.csv": (unsupported["detail_rows"], None),
        "supported_agreement.csv": (supported, None),
        "supported_with_context_confusion.csv": (confusion, None),
        "phase4_reproduction_summary.csv": (phase4["summary_rows"], None),
        "phase4_reproduction_detail.csv": (phase4["detail_rows"], None),
        "phase4_reproduction_item_differences.csv": (phase4["difference_rows"], phase4_difference_columns()),
        "paired_m1_m2_recall.csv": (paired, None),
        "labeling_sheet_selection.csv": (sheet["selection_rows"], None),
        "labeling_sheet_key.csv": (sheet["key_rows"], None),
    }
    paths: dict[str, Path] = {}
    for name, (rows, columns) in outputs.items():
        path = HERE / name
        if columns is None:
            write_csv(path, rows)
        else:
            write_empty_or_rows(path, rows, columns)
        paths[name] = path
    sheet_path = HERE / "labeling_sheet.csv"
    write_sheet(sheet_path, sheet["sheet_rows"])

    hashes_after = rs34.verify_hashes()
    if hashes_after != base["hashes_before"]:
        raise RuntimeError("protected hashes changed")
    row_counts = validate_analysis_csvs(list(paths.values()))
    sheet_frame = pd.read_csv(sheet_path, keep_default_na=False, dtype=str)
    if int(sheet_frame["human_supported"].ne("").sum()) != 0:
        raise RuntimeError("human_supported was filled")
    if int(sheet_frame["human_correct"].ne("").sum()) != 0:
        raise RuntimeError("human_correct was filled")
    if any(column == "arm_id" or column.startswith("judge_") or column == "config" for column in sheet_frame.columns):
        raise RuntimeError("hidden column leaked into labeling sheet")
    old_sheet = pd.read_csv(FOLLOWUP3_SHEET, keep_default_na=False, dtype=str)
    if len(old_sheet) != 3:
        raise RuntimeError(f"old 3-row sheet has {len(old_sheet)} rows")

    definition_text = "\n".join(
        f"- unsupported / {spec['definition']}: {spec['words']}" for spec in UNSUPPORTED_DEFINITIONS
    )
    report: list[str] = []
    report.extend(["# Stage 3 follow-up 4", ""])
    report.extend(["## Integrity", ""])
    report.extend(
        plain_table(
            ["item", "value"],
            [
                ["protected_hashes_before", base["hashes_before"]],
                ["protected_hashes_after", hashes_after],
                ["api_calls_made", 0],
                ["bootstrap_resamples", BOOTSTRAP_REPLICATES],
                ["bootstrap_seed", BOOTSTRAP_SEED],
                ["bootstrap_p_floor_display", "<0.001"],
                ["phase4_split_seed", 42],
                ["phase4_heldout_n", phase4["heldout_n"]],
                ["o200k_tiktoken_version", phase4["o200k_version"]],
            ],
        )
    )
    report.extend(["", "## 1. Primary Holm-corrected comparisons", ""])
    report.append(f"Bootstrap p-values use {BOOTSTRAP_REPLICATES:,} resamples; raw p at the floor ({1 / BOOTSTRAP_REPLICATES:.6f}) is displayed as `<0.001`.")
    report.append("")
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
    report.extend(["## 2. Supported-label normalization", ""])
    report.extend(
        plain_table(
            ["split", "rows", "no_context_rows", "literal_NO_CONTEXT_rows", "empty_context_rows", "no_context_raw_human_supported_na", "normalized_label_changes"],
            [
                [row["split"], row["rows"], row["no_context_rows"], row["literal_NO_CONTEXT_rows"], row["empty_context_rows"], row["no_context_raw_human_supported_na"], row["normalized_label_changes"]]
                for row in normalization
            ],
        )
    )
    report.extend(["", "## 3. Unsupported judge sensitivity", ""])
    report.append(definition_text)
    report.extend(["", "### Agreement with Wilson and kappa intervals", ""])
    report.extend(
        plain_table(
            ["split", "metric", "definition", "version", "n_rows", "judge_agrees_n", "judge_disagrees_n", "agreement", "wilson95", "kappa", "kappa95", "human_rule", "judge_agree_rule"],
            [
                [
                    row["split"],
                    row["metric"],
                    row["definition"],
                    row["version"],
                    row["n_rows"],
                    row["judge_agrees_n"],
                    row["judge_disagrees_n"],
                    row["agreement"],
                    row["wilson95"],
                    row["kappa"],
                    row["kappa95"],
                    row["human_rule"],
                    row["judge_agree_rule"],
                ]
                for row in unsupported["summary_rows"]
            ],
        )
    )
    report.extend(["", "### Every unsupported row under each definition", ""])
    report.extend(
        plain_table(
            ["split", "definition", "version", "qualified_row_id", "item_id", "arm", "context_state", "human_raw", "human_used", "human_correct", "judge_supported", "judge_correct", "judge_agrees", "cell_count"],
            [
                [
                    row["split"],
                    row["definition"],
                    row["version"],
                    row["qualified_row_id"],
                    row["item_id"],
                    row["arm_id"],
                    row["context_state"],
                    row["human_supported_raw"],
                    row["human_supported_used"],
                    row["human_correct"],
                    row["judge_supported"],
                    row["judge_correct"],
                    row["judge_agrees"],
                    row["cell_count"],
                ]
                for row in unsupported["detail_rows"]
            ],
        )
    )
    report.extend(["", "## 4. Supported agreement and with-context confusion", ""])
    report.extend(
        plain_table(
            ["split", "version", "n_rows", "agrees_n", "agreement", "wilson95", "kappa", "kappa95", "confusion"],
            [
                [
                    row["split"],
                    row["version"],
                    row["n_rows"],
                    row["agrees_n"],
                    row["agreement"],
                    row["wilson95"],
                    row["kappa"],
                    row["kappa95"],
                    row["confusion"],
                ]
                for row in supported
            ],
        )
    )
    report.extend(["", "### With-context confusion matrices with numbers and Wilson 95% CIs", ""])
    report.extend(
        plain_table(
            ["split", "version", "human_supported", "judge=n/a", "judge=no", "judge=partly", "judge=yes", "row_n"],
            [
                [
                    row["split"],
                    row["version"],
                    row["human_supported"],
                    row["judge_na"],
                    row["judge_no"],
                    row["judge_partly"],
                    row["judge_yes"],
                    row["row_n"],
                ]
                for row in confusion
            ],
        )
    )
    report.extend(["", "## 5. Phase 4 M1/M2 reproduction", ""])
    report.append("Phase 4 reproduction uses the frozen Phase 4 held-out split, frozen Dense top-10 rankings, cached Phase 4 query vectors, current `src.compression.m1_hard_budget` and `src.compression.m2_e5`, and the source matcher `src.compression.contains_answer`.")
    report.extend(["", f"M1 function context match: {phase4['m1_function_matches']}/{phase4['m1_function_checks']} item-budget checks.", ""])
    report.extend(
        plain_table(
            ["method", "budget", "n", "reported_recall", "reproduced_recall", "recall_diff", "reported_recall_ci95", "reproduced_recall_ci95", "reported_tokens", "reproduced_tokens", "token_diff", "reported_token_ci95", "reproduced_token_ci95", "item_token_mismatch_n", "item_recall_mismatch_n"],
            [
                [
                    row["method"],
                    row["budget_tokens"],
                    row["n_questions"],
                    row["reported_answer_evidence_recall"],
                    row["reproduced_answer_evidence_recall"],
                    row["recall_difference"],
                    row["reported_recall_ci95"],
                    row["reproduced_recall_ci95"],
                    row["reported_mean_o200k_tokens"],
                    row["reproduced_mean_o200k_tokens"],
                    row["token_difference"],
                    row["reported_o200k_ci95"],
                    row["reproduced_o200k_ci95"],
                    row["token_mismatch_n"],
                    row["recall_mismatch_n"],
                ]
                for row in phase4["summary_rows"]
            ],
        )
    )
    report.extend(["", f"Item-level differences versus `phase4_per_query_metrics.jsonl`: {len(phase4['difference_rows'])}.", ""])
    if phase4["difference_rows"]:
        report.extend(
            plain_table(
                phase4_difference_columns(),
                [[row[column] for column in phase4_difference_columns()] for row in phase4["difference_rows"]],
            )
        )
        report.append("")
    report.extend(["## 6. Paired M1-minus-M2 recall", ""])
    report.extend(
        plain_table(
            ["subset", "n_items", "n_clusters", "M1_recall", "M2_recall", "delta_M1_minus_M2", "ci95", "seed", "resamples"],
            [
                [
                    row["subset"],
                    row["n_items"],
                    row["n_clusters"],
                    row["m1_recall"],
                    row["m2_recall"],
                    row["delta_m1_minus_m2"],
                    row["ci95"],
                    row["seed"],
                    row["bootstrap_resamples"],
                ]
                for row in paired
            ],
        )
    )
    report.extend(["", "## 7. Labeling sheet", ""])
    report.append("The prior follow-up 3 sheet used retrieval configs `C1`, `C2`, and `C3`; answerable rows only; answered rows only; and judge correct in `{no, partly}`. It produced 3 rows with shuffle seed 20261130.")
    report.extend(["", "The new sheet uses the frozen final-run records instead of the old pilot rows.", ""])
    report.extend(
        plain_table(
            ["item", "value"],
            [
                ["file", "labeling_sheet.csv"],
                ["key_file", "labeling_sheet_key.csv"],
                ["rows", sheet["total_rows"]],
                ["failed_rows", sheet["failed_rows"]],
                ["positive_pool_rows", sheet["positive_pool_rows"]],
                ["positive_sample_rows", sheet["positive_sample_rows"]],
                ["eligible_rows", sheet["eligible_rows"]],
                ["shuffle_seed", sheet["seed"]],
                ["config_hidden", "yes"],
                ["judge_output_hidden", "yes"],
                ["human_supported_empty", "yes"],
                ["human_correct_empty", "yes"],
            ],
        )
    )
    report.extend(["", "### Selection counts by arm", ""])
    report.extend(
        plain_table(
            ["stratum", "criterion", "rows", "dense_top5_C1", "M1_B512", "M2_B512"],
            [
                [row["stratum"], row["criterion"], row["rows"], row["dense_top5_C1"], row["M1_B512"], row["M2_B512"]]
                for row in sheet["selection_rows"]
            ],
        )
    )
    report.append("")
    (HERE / "followup4_tables.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    integrity = {
        "protected_hashes_before": base["hashes_before"],
        "protected_hashes_after": hashes_after,
        "api_calls_made": 0,
        "bootstrap_resamples": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "row_counts": row_counts,
        "normalization": normalization,
        "unsupported_counts": {
            f"{row['split']}:{row['definition']}:{row['version']}": row["n_rows"]
            for row in unsupported["summary_rows"]
        },
        "supported_agreement": supported,
        "phase4_reproduction": {
            "heldout_n": phase4["heldout_n"],
            "m1_function_matches": phase4["m1_function_matches"],
            "m1_function_checks": phase4["m1_function_checks"],
            "item_differences": len(phase4["difference_rows"]),
            "summary": phase4["summary_rows"],
        },
        "paired_m1_m2_recall": paired,
        "labeling_sheet": {
            "seed": sheet["seed"],
            "rows": sheet["total_rows"],
            "failed_rows": sheet["failed_rows"],
            "positive_pool_rows": sheet["positive_pool_rows"],
            "positive_sample_rows": sheet["positive_sample_rows"],
            "config_hidden": True,
            "judge_output_hidden": True,
            "human_supported_empty": True,
            "human_correct_empty": True,
        },
        "report": "followup4_tables.md",
    }
    write_json(HERE / "followup4_integrity.json", integrity)
    print(
        json.dumps(
            {
                "protected_hashes_before": base["hashes_before"],
                "protected_hashes_after": hashes_after,
                "api_calls_made": 0,
                "row_counts": row_counts,
                "phase4_item_differences": len(phase4["difference_rows"]),
                "paired_m1_m2_recall": paired,
                "labeling_sheet": integrity["labeling_sheet"],
                "outputs": sorted([*paths, "labeling_sheet.csv", "followup4_tables.md", "followup4_integrity.json"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
