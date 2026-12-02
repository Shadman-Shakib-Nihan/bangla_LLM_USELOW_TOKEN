from __future__ import annotations

import csv
import importlib.util
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ANALYSIS_DIR = HERE.parent
ROOT = HERE.parents[2]
BANGLA_ROOT = ROOT / "bangla-rag"
FOLLOWUP4_DIR = ANALYSIS_DIR / "followup4"
SECOND_READER = BANGLA_ROOT / "results" / "human_review" / "second_reader_sample.csv"

sys.path.insert(0, str(ANALYSIS_DIR))
sys.path.insert(0, str(ROOT / "results" / "final_run"))
sys.path.insert(0, str(BANGLA_ROOT))
sys.path.insert(0, str(BANGLA_ROOT / "experiments"))

followup4_path = FOLLOWUP4_DIR / "run_followup4.py"
followup4_spec = importlib.util.spec_from_file_location("followup4_runner", followup4_path)
f4 = importlib.util.module_from_spec(followup4_spec)
followup4_spec.loader.exec_module(f4)

BOOTSTRAP_REPLICATES = f4.BOOTSTRAP_REPLICATES
BOOTSTRAP_SEED = f4.BOOTSTRAP_SEED
CI_LOW = f4.CI_LOW
CI_HIGH = f4.CI_HIGH
FAIL = f4.FAIL
SENTINELS = {"INSUFFICIENT_EVIDENCE", "DONT_KNOW"}
SHEET_SEED = 20261202
SHEET_TARGET_DISAGREEMENTS = 15
SHEET_TARGET_STRATIFIED = 55
SOURCE_ORDER = {"tune": 0, "report": 1, "audit": 2, "sheet": 3}
SOURCES = ("tune", "report", "audit", "sheet")
SUPPORT_ORDER = ("n/a", "no", "partly", "yes")


def write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def write_json_file(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fmt(value: Any, digits: int = 4) -> str:
    return f4.finite(value, digits)


def interval(low: Any, high: Any, digits: int = 4) -> str:
    return f4.interval(low, high, digits)


def label(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text if text else "n/a"


def boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"true", "1", "yes"}


def is_sentinel(text: Any) -> bool:
    return str(text or "").strip() in SENTINELS


def context_detail(context: Any) -> str:
    text = str(context or "").strip()
    if text == "":
        return "empty"
    if text.upper() == "NO CONTEXT":
        return "NO CONTEXT"
    return "with_context"


def derived_supported(raw: Any, context: Any, abstained: bool) -> str:
    if f4.context_state(context) == "NO CONTEXT" or abstained:
        return "n/a"
    return label(raw)


def row_abstained(row: dict[str, Any]) -> bool:
    if boolish(row.get("abstained")):
        return True
    if is_sentinel(row.get("model_answer")):
        return True
    if is_sentinel(row.get("text")):
        return True
    return False


def agreement_stats(left: list[str], right: list[str]) -> dict[str, Any]:
    if len(left) != len(right):
        raise RuntimeError("agreement label length mismatch")
    n = len(left)
    agrees = sum(a == b for a, b in zip(left, right))
    interval_row = f4.wilson_row(agrees, n)
    kappa = f4.cohen_kappa(left, right)
    kappa_low, kappa_high = f4.bootstrap_kappa_ci(left, right)
    return {
        "n": n,
        "agrees_n": agrees,
        "disagrees_n": n - agrees,
        "raw_agreement": interval_row["estimate"],
        "raw_agreement_95": interval_row["ci"],
        "kappa": fmt(kappa),
        "kappa_95": interval(kappa_low, kappa_high),
    }


def cp_interval(successes: int, total: int, alpha: float = 0.05) -> tuple[float | None, float | None]:
    if total <= 0:
        return None, None
    if successes < 0 or successes > total:
        raise ValueError("successes outside total")
    low = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, total - successes + 1))
    high = 1.0 if successes == total else float(beta.ppf(1 - alpha / 2, successes + 1, total - successes))
    return low, high


def cp_text(successes: int, total: int) -> str:
    low, high = cp_interval(successes, total)
    return interval(low, high)


def load_labeled_rows() -> list[dict[str, Any]]:
    rows_by_split = f4.rows_by_split()
    joined = pd.read_csv(
        ROOT / "results" / "judge_validation" / "model_judge_v1" / "joined_rows.csv",
        keep_default_na=False,
        dtype=str,
    )
    joined_by_id = {str(row["qualified_row_id"]): row for _, row in joined.iterrows()}
    judge_meta: dict[str, dict[str, Any]] = {}
    for split_name in ("tune", "report"):
        for judge_row in f4.read_jsonl(ROOT / "results" / "judge_validation" / "model_judge_v1" / f"judge_v3_{split_name}.jsonl"):
            judge_meta[str(judge_row.get("qualified_row_id", ""))] = judge_row
    result: list[dict[str, Any]] = []
    for source in ("tune", "report"):
        for row in rows_by_split[source]:
            item = dict(row)
            item["source"] = source
            item["row_id"] = str(item["qualified_row_id"])
            joined_row = joined_by_id.get(str(item["qualified_row_id"]), {})
            item["model_answer"] = str(joined_row.get("model_answer", ""))
            item["abstained"] = boolish(joined_row.get("abstained")) or is_sentinel(item["model_answer"])
            item["context_state"] = f4.context_state(item["context_sent"])
            item["context_detail"] = context_detail(item["context_sent"])
            item["category"] = str(joined_row.get("category", ""))
            item["answerable"] = item["category"] == "answerable"
            item["human_supported_raw"] = label(item.get("human_supported_raw"))
            item["human_correct_raw"] = label(item.get("human_correct_raw"))
            item["judge_supported"] = label(item.get("judge_supported"))
            item["judge_correct"] = label(item.get("judge_correct"))
            judge_row = judge_meta.get(str(item["qualified_row_id"]), {})
            item["judge_abstain_appropriate"] = label(judge_row.get("judge_abstain_appropriate")) if judge_row else "n/a"
            item["derived_supported"] = derived_supported(
                item["human_supported_raw"], item["context_sent"], item["abstained"]
            )
            result.append(item)

    for row in rows_by_split["audit"]:
        item = dict(row)
        item["source"] = "audit"
        item["row_id"] = str(item.get("sample_id", item["qualified_row_id"]))
        item["model_answer"] = str(item.get("model_answer", ""))
        item["abstained"] = row_abstained(item)
        item["context_state"] = f4.context_state(item["context_sent"])
        item["context_detail"] = context_detail(item["context_sent"])
        item["category"] = str(item.get("category", ""))
        item["answerable"] = item["category"] == "answerable"
        item["human_supported_raw"] = label(item.get("human_supported_raw"))
        item["human_correct_raw"] = label(item.get("human_correct_raw"))
        item["judge_supported"] = label(item.get("judge_supported"))
        item["judge_correct"] = label(item.get("judge_correct"))
        item["derived_supported"] = derived_supported(
            item["human_supported_raw"], item["context_sent"], item["abstained"]
        )
        result.append(item)

    sheet = pd.read_csv(
        FOLLOWUP4_DIR / "labeling_sheet.csv",
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype=str,
    )
    key = pd.read_csv(
        FOLLOWUP4_DIR / "labeling_sheet_key.csv",
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype=str,
    )
    merged = sheet.merge(key, on="sheet_row_id", suffixes=("", "_key"))
    if len(merged) != len(sheet):
        raise RuntimeError("sheet/key merge changed row count")
    for _, row in merged.iterrows():
        item = {
            "source": "sheet",
            "row_id": str(row["sheet_row_id"]),
            "qualified_row_id": str(row["qualified_row_id"]),
            "item_id": str(row["item_id"]),
            "arm_id": str(row["arm_id"]),
            "question": str(row["question"]),
            "gold_answer": str(row["gold_answer"]),
            "context_sent": str(row["context_sent"]),
            "model_answer": str(row["model_answer"]),
            "category": str(row.get("category", "")),
            "answerable": str(row.get("category", "")) == "answerable",
            "human_supported_raw": label(row["human_supported"]),
            "human_correct_raw": label(row["human_correct"]),
            "judge_supported": label(row["judge_supported"]),
            "judge_correct": label(row["judge_correct"]),
            "judge_abstain_appropriate": label(row.get("judge_abstain_appropriate")),
            "stratum": str(row.get("stratum", "")),
        }
        item["abstained"] = row_abstained(item)
        item["context_state"] = f4.context_state(item["context_sent"])
        item["context_detail"] = context_detail(item["context_sent"])
        item["derived_supported"] = derived_supported(
            item["human_supported_raw"], item["context_sent"], item["abstained"]
        )
        result.append(item)

    if len(result) != 51 + 89 + 60 + 64:
        raise RuntimeError(f"unexpected labeled row count: {len(result)}")
    return result


def item1_support_agreement(rows: list[dict[str, Any]]) -> dict[str, Any]:
    changes: list[dict[str, Any]] = []
    for row in rows:
        if row["human_supported_raw"] != row["derived_supported"]:
            changes.append(
                {
                    "source": row["source"],
                    "row_id": row["row_id"],
                    "qualified_row_id": row["qualified_row_id"],
                    "item_id": row["item_id"],
                    "arm_id": row["arm_id"],
                    "context_state": row["context_state"],
                    "context_detail": row["context_detail"],
                    "abstained": str(row["abstained"]),
                    "model_answer": row.get("model_answer", ""),
                    "human_supported_raw": row["human_supported_raw"],
                    "human_supported_derived": row["derived_supported"],
                    "human_correct_raw": row["human_correct_raw"],
                    "judge_supported": row["judge_supported"],
                    "judge_correct": row["judge_correct"],
                }
            )
    write_rows_csv(HERE / "derived_supported_changes.csv", changes)

    agreement_rows: list[dict[str, Any]] = []
    for source in (*SOURCES, "pooled"):
        source_rows = rows if source == "pooled" else [row for row in rows if row["source"] == source]
        for version in ("raw", "derived"):
            for subset in ("all_rows", "with_context"):
                if subset == "with_context":
                    subset_rows = [row for row in source_rows if row["context_state"] == "WITH CONTEXT"]
                else:
                    subset_rows = source_rows
                human = [
                    row["human_supported_raw"] if version == "raw" else row["derived_supported"]
                    for row in subset_rows
                ]
                judge = [row["judge_supported"] for row in subset_rows]
                stats = agreement_stats(human, judge)
                agreement_rows.append(
                    {
                        "source": source,
                        "version": version,
                        "subset": subset,
                        "n_rows": stats["n"],
                        "agrees_n": stats["agrees_n"],
                        "disagrees_n": stats["disagrees_n"],
                        "raw_agreement": stats["raw_agreement"],
                        "raw_agreement_95": stats["raw_agreement_95"],
                        "kappa": stats["kappa"],
                        "kappa_95": stats["kappa_95"],
                        "confusion": " | ".join(
                            f"{human_label}->{judge_label}:{count}"
                            for (human_label, judge_label), count in sorted(Counter(zip(human, judge)).items())
                        ),
                    }
                )
    write_rows_csv(HERE / "supported_agreement.csv", agreement_rows)

    confusion_rows: list[dict[str, Any]] = []
    confusion_by_source: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for source in (*SOURCES, "pooled"):
        source_rows = rows if source == "pooled" else [row for row in rows if row["source"] == source]
        for version in ("raw", "derived"):
            context_rows = [row for row in source_rows if row["context_state"] == "WITH CONTEXT"]
            human = [
                row["human_supported_raw"] if version == "raw" else row["derived_supported"]
                for row in context_rows
            ]
            judge = [row["judge_supported"] for row in context_rows]
            for human_label in SUPPORT_ORDER:
                row_total = sum(1 for value in human if value == human_label)
                cells = {
                    judge_label: sum(1 for h, j in zip(human, judge) if h == human_label and j == judge_label)
                    for judge_label in SUPPORT_ORDER
                }
                result_row = {
                    "source": source,
                    "version": version,
                    "human_supported": human_label,
                    "judge_n_a": f4.cell_text(cells["n/a"], row_total),
                    "judge_no": f4.cell_text(cells["no"], row_total),
                    "judge_partly": f4.cell_text(cells["partly"], row_total),
                    "judge_yes": f4.cell_text(cells["yes"], row_total),
                    "row_n": row_total,
                }
                confusion_rows.append(result_row)
                confusion_by_source[(source, version)].append(result_row)
    write_rows_csv(HERE / "with_context_confusion.csv", confusion_rows)
    return {
        "changes": changes,
        "agreement_rows": agreement_rows,
        "confusion_rows": confusion_rows,
        "confusion_by_source": confusion_by_source,
    }


def item2_judge_sensitivity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [
        row for row in rows if row["context_state"] == "WITH CONTEXT" and not row["abstained"]
    ]
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        by_key[(row["item_id"], row["arm_id"])].append(row)

    duplicate_groups = {key: group for key, group in by_key.items() if len(group) > 1}
    duplicate_rows: list[dict[str, Any]] = []
    for (item_id, arm_id), group in sorted(duplicate_groups.items()):
        labels = {(row["human_supported_raw"], row["judge_supported"]) for row in group}
        for row in group:
            duplicate_rows.append(
                {
                    "item_id": item_id,
                    "arm_id": arm_id,
                    "source": row["source"],
                    "row_id": row["row_id"],
                    "qualified_row_id": row["qualified_row_id"],
                    "human_supported_raw": row["human_supported_raw"],
                    "human_correct_raw": row["human_correct_raw"],
                    "judge_supported": row["judge_supported"],
                    "judge_correct": row["judge_correct"],
                    "context_state": row["context_state"],
                    "duplicate_group_has_conflicting_labels": str(len(labels) > 1),
                }
            )
    write_rows_csv(HERE / "duplicate_pooled_rows.csv", duplicate_rows)

    deduped: dict[tuple[str, str], dict[str, Any]] = {}
    for row in eligible:
        key = (row["item_id"], row["arm_id"])
        if key not in deduped or SOURCE_ORDER[row["source"]] < SOURCE_ORDER[deduped[key]["source"]]:
            deduped[key] = row
    selected = [row for row in deduped.values() if row["human_supported_raw"] in {"no", "partly"}]
    selected.sort(key=lambda row: (SOURCE_ORDER[row["source"]], row["row_id"]))
    flagged = [row for row in selected if row["judge_supported"] in {"no", "partly"}]

    summary = [
        {
            "metric": "human_supported_no_or_partly",
            "n_pooled_eligible_unique": len(deduped),
            "n_selected": len(selected),
            "human_no_n": sum(1 for row in selected if row["human_supported_raw"] == "no"),
            "human_partly_n": sum(1 for row in selected if row["human_supported_raw"] == "partly"),
            "judge_flagged_n": len(flagged),
            "judge_not_flagged_n": len(selected) - len(flagged),
            "judge_flag_rate": fmt(len(flagged) / len(selected)) if selected else FAIL,
            "judge_flag_rate_cp95": cp_text(len(flagged), len(selected)) if selected else FAIL,
            "duplicate_groups_n": len(duplicate_groups),
            "duplicate_rows_n": sum(len(group) for group in duplicate_groups.values()),
            "dedupe_rule": "first source in tune, report, audit, sheet order per (item_id, arm_id)",
        }
    ]
    write_rows_csv(HERE / "judge_sensitivity_pooled.csv", summary)

    detail_rows: list[dict[str, Any]] = []
    for row in selected:
        detail_rows.append(
            {
                "source": row["source"],
                "row_id": row["row_id"],
                "qualified_row_id": row["qualified_row_id"],
                "item_id": row["item_id"],
                "arm_id": row["arm_id"],
                "context_state": row["context_state"],
                "human_supported_raw": row["human_supported_raw"],
                "human_correct_raw": row["human_correct_raw"],
                "judge_supported": row["judge_supported"],
                "judge_correct": row["judge_correct"],
                "judge_flagged_no_or_partly": str(row["judge_supported"] in {"no", "partly"}),
            }
        )
    write_rows_csv(HERE / "judge_sensitivity_rows.csv", detail_rows)

    return {
        "eligible_rows": len(eligible),
        "deduped_rows": len(deduped),
        "duplicate_groups": duplicate_groups,
        "duplicate_rows": duplicate_rows,
        "selected": selected,
        "flagged": flagged,
        "summary": summary,
        "detail_rows": detail_rows,
    }


def item3_audit_sheet_overlap(rows: list[dict[str, Any]]) -> dict[str, Any]:
    audit_rows = [row for row in rows if row["source"] == "audit"]
    sheet_rows = [row for row in rows if row["source"] == "sheet"]
    audit_by_key = {(row["item_id"], row["arm_id"]): row for row in audit_rows}
    sheet_by_key = {(row["item_id"], row["arm_id"]): row for row in sheet_rows}
    common_keys = sorted(set(audit_by_key) & set(sheet_by_key))
    overlap_rows: list[dict[str, Any]] = []
    for item_id, arm_id in common_keys:
        audit_row = audit_by_key[(item_id, arm_id)]
        sheet_row = sheet_by_key[(item_id, arm_id)]
        overlap_rows.append(
            {
                "item_id": item_id,
                "arm_id": arm_id,
                "audit_row_id": audit_row["row_id"],
                "sheet_row_id": sheet_row["row_id"],
                "qualified_row_id": audit_row["qualified_row_id"],
                "audit_human_supported": audit_row["human_supported_raw"],
                "sheet_human_supported": sheet_row["human_supported_raw"],
                "audit_human_correct": audit_row["human_correct_raw"],
                "sheet_human_correct": sheet_row["human_correct_raw"],
                "audit_judge_supported": audit_row["judge_supported"],
                "sheet_judge_supported": sheet_row["judge_supported"],
                "audit_judge_correct": audit_row["judge_correct"],
                "sheet_judge_correct": sheet_row["judge_correct"],
                "agrees_supported": str(audit_row["human_supported_raw"] == sheet_row["human_supported_raw"]),
                "agrees_correct": str(audit_row["human_correct_raw"] == sheet_row["human_correct_raw"]),
            }
        )
    write_rows_csv(HERE / "audit_sheet_overlap.csv", overlap_rows)

    agreement_rows: list[dict[str, Any]] = []
    for field in ("supported", "correct"):
        left = [row[f"audit_human_{field}"] for row in overlap_rows]
        right = [row[f"sheet_human_{field}"] for row in overlap_rows]
        stats = agreement_stats(left, right)
        agreement_rows.append(
            {
                "field": f"human_{field}",
                "n_overlap": stats["n"],
                "agrees_n": stats["agrees_n"],
                "disagrees_n": stats["disagrees_n"],
                "raw_agreement": stats["raw_agreement"],
                "raw_agreement_95": stats["raw_agreement_95"],
                "kappa": stats["kappa"],
                "kappa_95": stats["kappa_95"],
            }
        )
    write_rows_csv(HERE / "audit_sheet_agreement.csv", agreement_rows)
    return {"overlap_rows": overlap_rows, "agreement_rows": agreement_rows}


def load_sheet_keys() -> tuple[dict[str, str], set[str], set[str], int, int, float]:
    sheet = pd.read_csv(
        FOLLOWUP4_DIR / "labeling_sheet.csv",
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype=str,
    )
    key = pd.read_csv(
        FOLLOWUP4_DIR / "labeling_sheet_key.csv",
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype=str,
    )
    merged = sheet.merge(key, on="sheet_row_id", suffixes=("", "_key"))
    failed = merged.loc[merged["stratum"] == "failed"]
    positives = merged.loc[merged["stratum"] == "positive_sample"]
    failed_map = dict(zip(failed["qualified_row_id"], failed["human_correct"]))
    positive_ids = set(positives["qualified_row_id"])
    false_positive_n = int((positives["human_correct"] != "yes").sum())
    return failed_map, set(failed_map), positive_ids, false_positive_n, len(positives), 0.0


def item4_accuracy_sensitivity(base: dict[str, Any]) -> dict[str, Any]:
    failed_map, failed_ids, positive_ids, false_positive_n, positive_n, _ = load_sheet_keys()
    _, false_positive_upper = cp_interval(false_positive_n, positive_n)
    if false_positive_upper is None:
        raise RuntimeError("positive sample is empty")
    records = pd.DataFrame(base["records"])
    answerable = records.loc[records["answerable"]].copy()
    items = sorted(answerable["item_id"].unique())
    if len(items) != 224:
        raise RuntimeError(f"unexpected answerable item count: {len(items)}")
    by_arm_item: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in ("C0", "dense_top5_C1", "M1_B512", "M2_B512"):
        arm_rows = answerable.loc[answerable["arm_id"] == arm]
        by_arm_item[arm] = {str(row["item_id"]): row for _, row in arm_rows.iterrows()}
        if len(by_arm_item[arm]) != 224:
            raise RuntimeError(f"answerable item count mismatch for {arm}")

    arrays: dict[str, dict[str, np.ndarray]] = {}
    point_rows: list[dict[str, Any]] = []
    for arm in ("C0", "dense_top5_C1", "M1_B512", "M2_B512"):
        a_values = np.zeros(len(items), dtype=float)
        b_values = np.zeros(len(items), dtype=float)
        remaining = np.zeros(len(items), dtype=float)
        substituted_success = 0
        substituted_rows = 0
        for index, item_id in enumerate(items):
            row = by_arm_item[arm][item_id]
            judged_yes = row["judge_correct"] == "yes"
            a_values[index] = float(judged_yes)
            qid = str(row["qualified_row_id"])
            if qid in failed_map:
                human_yes = failed_map[qid] == "yes"
                b_values[index] = float(human_yes)
                substituted_success += int(human_yes)
                substituted_rows += 1
            else:
                b_values[index] = float(judged_yes)
            remaining[index] = float(judged_yes and qid not in positive_ids)
        arrays[arm] = {"a": a_values, "b": b_values, "remaining": remaining}
        for scenario, values, discounted_success in (
            ("a_as_judged", a_values, float(a_values.sum())),
            ("b_human_on_34_failed", b_values, float(b_values.sum())),
            (
                "c_upper_fp_on_remaining_judge_yes",
                b_values,
                float(b_values.sum() - false_positive_upper * remaining.sum()),
            ),
        ):
            estimate = discounted_success / len(items)
            point_rows.append(
                {
                    "arm": arm,
                    "scenario": scenario,
                    "n_answerable_items": len(items),
                    "successes": fmt(discounted_success),
                    "estimate": fmt(estimate),
                    "false_positive_n": false_positive_n,
                    "positive_sample_n": positive_n,
                    "false_positive_upper_95": fmt(false_positive_upper),
                    "substituted_failed_rows": substituted_rows,
                    "substituted_human_yes": substituted_success,
                    "remaining_judge_yes_rows": int(remaining.sum()),
                }
            )

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indexes = rng.integers(0, len(items), size=(BOOTSTRAP_REPLICATES, len(items)))
    boot: dict[str, dict[str, np.ndarray]] = {}
    for arm, values in arrays.items():
        a_values = values["a"]
        b_values = values["b"]
        remaining = values["remaining"]
        boot[arm] = {
            "a": a_values[indexes].mean(axis=1),
            "b": b_values[indexes].mean(axis=1),
            "c": (
                b_values[indexes].sum(axis=1)
                - false_positive_upper * remaining[indexes].sum(axis=1)
            )
            / len(items),
        }

    for row in point_rows:
        arm = row["arm"]
        scenario = row["scenario"]
        boot_values = boot[arm][scenario[0]]
        low, high = np.percentile(boot_values, [CI_LOW, CI_HIGH])
        row["ci_low"] = fmt(float(low))
        row["ci_high"] = fmt(float(high))
        row["ci95"] = interval(float(low), float(high))
        row["interval_method"] = "item-cluster bootstrap 95%; false-positive limit fixed"
    write_rows_csv(HERE / "accuracy_sensitivity.csv", point_rows)

    pair_rows: list[dict[str, Any]] = []
    point_lookup = {(row["arm"], row["scenario"]): row for row in point_rows}
    for left_arm, right_arm in (("M1_B512", "dense_top5_C1"), ("M1_B512", "M2_B512")):
        for scenario in ("a_as_judged", "b_human_on_34_failed", "c_upper_fp_on_remaining_judge_yes"):
            key = scenario[0]
            diffs = boot[left_arm][key] - boot[right_arm][key]
            point_diff = float(point_lookup[(left_arm, scenario)]["estimate"]) - float(
                point_lookup[(right_arm, scenario)]["estimate"]
            )
            low, high = np.percentile(diffs, [CI_LOW, CI_HIGH])
            pair_rows.append(
                {
                    "comparison": f"{left_arm} - {right_arm}",
                    "scenario": scenario,
                    "difference": fmt(point_diff),
                    "ci_low": fmt(float(low)),
                    "ci_high": fmt(float(high)),
                    "ci95": interval(float(low), float(high)),
                    "interval_method": "paired item-cluster bootstrap 95%; false-positive limit fixed",
                }
            )
    write_rows_csv(HERE / "accuracy_paired_differences.csv", pair_rows)

    return {
        "false_positive_n": false_positive_n,
        "positive_n": positive_n,
        "false_positive_upper": false_positive_upper,
        "failed_ids": failed_ids,
        "positive_ids": positive_ids,
        "point_rows": point_rows,
        "pair_rows": pair_rows,
    }


def item5_abstention_decomposition(base: dict[str, Any]) -> list[dict[str, Any]]:
    records = pd.DataFrame(base["records"])
    records["context_state"] = records["context_sent"].map(f4.context_state)
    group_specs = (
        ("all", lambda frame: frame),
        ("answerable", lambda frame: frame.loc[frame["answerable"]]),
        ("unanswerable", lambda frame: frame.loc[~frame["answerable"]]),
        (
            "naturally_unanswerable",
            lambda frame: frame.loc[(~frame["answerable"]) & (frame["unanswerable_kind"] == "naturally_unanswerable")],
        ),
        (
            "removed_evidence",
            lambda frame: frame.loc[frame["unanswerable_kind"] == "removed_evidence"],
        ),
    )
    result: list[dict[str, Any]] = []
    for arm in ("C0", "dense_top5_C1", "M1_B512", "M2_B512"):
        arm_rows = records.loc[records["arm_id"] == arm]
        for group_name, selector in group_specs:
            group_rows = selector(arm_rows)
            with_context = group_rows.loc[group_rows["context_state"] == "WITH CONTEXT"]
            no_context = group_rows.loc[group_rows["context_state"] == "NO CONTEXT"]
            total_abstained = int(group_rows["abstained"].sum())
            present_abstained = int(with_context["abstained"].sum())
            absent_abstained = int(no_context["abstained"].sum())
            result.append(
                {
                    "arm": arm,
                    "answerability_group": group_name,
                    "n_rows": int(len(group_rows)),
                    "abstained_n": total_abstained,
                    "answered_n": int(len(group_rows) - total_abstained),
                    "abstention_rate": f4.wilson_row(total_abstained, len(group_rows))["estimate"],
                    "abstention_rate_95": f4.wilson_row(total_abstained, len(group_rows))["ci"],
                    "context_present_n": int(len(with_context)),
                    "context_present_abstained_n": present_abstained,
                    "context_present_abstained_share_of_abstentions": (
                        fmt(present_abstained / total_abstained) if total_abstained else FAIL
                    ),
                    "context_absent_n": int(len(no_context)),
                    "context_absent_empty_n": int((no_context["context_sent"].astype(str).str.strip() == "").sum()),
                    "context_absent_literal_NO_CONTEXT_n": int(
                        (no_context["context_sent"].astype(str).str.strip().str.upper() == "NO CONTEXT").sum()
                    ),
                    "context_absent_abstained_n": absent_abstained,
                    "context_absent_abstained_share_of_abstentions": (
                        fmt(absent_abstained / total_abstained) if total_abstained else FAIL
                    ),
                }
            )
    write_rows_csv(HERE / "abstention_decomposition.csv", result)
    return result


def boot_mean_ci(values: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(values)
    indexes = rng.integers(0, n, size=(BOOTSTRAP_REPLICATES, n))
    boot_values = values[indexes].mean(axis=1)
    low, high = np.percentile(boot_values, [CI_LOW, CI_HIGH])
    return float(low), float(high)


def item6_faithfulness(base: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    records = pd.DataFrame(base["records"])
    baseline_rows: list[dict[str, Any]] = []
    for arm in ("C0", "dense_top5_C1", "M1_B512", "M2_B512"):
        arm_rows = records.loc[
            (records["arm_id"] == arm) & records["answerable"] & (~records["abstained"])
        ].copy()
        yes = arm_rows["judge_supported"].eq("yes").astype(float).to_numpy()
        yes_n = int(yes.sum())
        baseline_rows.append(
            {
                "population": "stage3_test_all",
                "arm": arm,
                "n_answered_answerable": int(len(arm_rows)),
                "support_source": "judge_supported_yes",
                "yes_n": yes_n,
                "yes_rate": fmt(float(yes.mean())),
                "ci95": f4.wilson_row(yes_n, len(arm_rows))["ci"],
                "raw_human_yes_rate": FAIL,
                "human_derived_yes_rate": FAIL,
                "notes": "Stage 3 denominator; Wilson 95% CI",
            }
        )

    human_rows: list[dict[str, Any]] = []
    for source in (*SOURCES, "pooled"):
        source_rows = rows if source == "pooled" else [row for row in rows if row["source"] == source]
        scoped = [
            row
            for row in source_rows
            if row["answerable"] and not row["abstained"] and row["context_state"] == "WITH CONTEXT"
        ]
        for arm in sorted({row["arm_id"] for row in scoped}):
            arm_rows = [row for row in scoped if row["arm_id"] == arm]
            if not arm_rows:
                continue
            derived_yes = sum(1 for row in arm_rows if row["derived_supported"] == "yes")
            raw_yes = sum(1 for row in arm_rows if row["human_supported_raw"] == "yes")
            judge_yes = sum(1 for row in arm_rows if row["judge_supported"] == "yes")
            human_rows.append(
                {
                    "population": f"labeled_{source}",
                    "arm": arm,
                    "n_answered_answerable": len(arm_rows),
                    "support_source": "human_supported_derived",
                    "yes_n": derived_yes,
                    "yes_rate": fmt(derived_yes / len(arm_rows)),
                    "ci95": f4.wilson_row(derived_yes, len(arm_rows))["ci"],
                    "raw_human_yes_rate": fmt(raw_yes / len(arm_rows)),
                    "human_derived_yes_rate": fmt(derived_yes / len(arm_rows)),
                    "notes": f"same rows judge yes rate={judge_yes / len(arm_rows):.4f}; descriptive labeled subset",
                }
            )
    write_rows_csv(HERE / "faithfulness_recomputed.csv", baseline_rows + human_rows)
    return {"baseline_rows": baseline_rows, "human_rows": human_rows}


def base_sheet_rows(base: dict[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row in base["records"]:
        item = dict(row)
        item["model_answer"] = str(item.get("text", ""))
        item["abstained"] = bool(item.get("abstained"))
        item["context_state"] = f4.context_state(item["context_sent"])
        item["context_detail"] = context_detail(item["context_sent"])
        item["answerable"] = bool(item["answerable"])
        item["selection_stratum"] = "stratified_context"
        result.append(item)
    return result


def allocate_strata(groups: dict[tuple[str, str, str], list[dict[str, Any]]], target: int) -> dict[tuple[str, str, str], int]:
    keys = sorted(groups)
    allocation = {key: 1 for key in keys}
    remaining = target - len(keys)
    if remaining < 0:
        raise RuntimeError("target smaller than number of strata")
    total_extra = sum(len(groups[key]) - 1 for key in keys)
    quotas = {key: (len(groups[key]) - 1) * remaining / total_extra for key in keys}
    for key in keys:
        allocation[key] += int(math.floor(quotas[key]))
    left = target - sum(allocation.values())
    for key in sorted(keys, key=lambda key: (-(quotas[key] - math.floor(quotas[key])), key))[:left]:
        allocation[key] += 1
    return allocation


def item7_new_sheet(base: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    disagreement_candidates = [
        row
        for row in rows
        if row["context_state"] == "WITH CONTEXT"
        and not row["abstained"]
        and row["human_supported_raw"] in {"yes", "no", "partly"}
        and row["human_supported_raw"] != row["judge_supported"]
    ]
    disagreement_candidates.sort(key=lambda row: (SOURCE_ORDER[row["source"]], row["row_id"]))
    seen: set[str] = set()
    disagreements: list[dict[str, Any]] = []
    for row in disagreement_candidates:
        if row["qualified_row_id"] in seen:
            continue
        seen.add(row["qualified_row_id"])
        disagreements.append(row)
    if len(disagreements) < SHEET_TARGET_DISAGREEMENTS:
        raise RuntimeError(f"not enough disagreement rows: {len(disagreements)}")
    disagreements = disagreements[:SHEET_TARGET_DISAGREEMENTS]

    base_rows = base_sheet_rows(base)
    base_by_qid = {str(row["qualified_row_id"]): row for row in base_rows}
    selected_qids = {str(row["qualified_row_id"]) for row in disagreements}
    strata: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in base_rows:
        if str(row["qualified_row_id"]) in selected_qids:
            continue
        key = (str(row["arm_id"]), str(row["context_state"]), "answerable" if row["answerable"] else "unanswerable")
        strata[key].append(row)
    allocation = allocate_strata(strata, SHEET_TARGET_STRATIFIED)
    rng = random.Random(SHEET_SEED)
    stratified: list[dict[str, Any]] = []
    for key in sorted(strata):
        pool = sorted(strata[key], key=lambda row: str(row["qualified_row_id"]))
        if len(pool) < allocation[key]:
            raise RuntimeError(f"not enough rows in stratum {key}: {len(pool)} < {allocation[key]}")
        stratified.extend(rng.sample(pool, allocation[key]))
    if len(stratified) != SHEET_TARGET_STRATIFIED:
        raise RuntimeError("stratified sample size mismatch")

    combined: list[tuple[str, dict[str, Any]]] = [("human_supported_disagreement", row) for row in disagreements]
    combined += [("stratified_context", row) for row in stratified]
    rng.shuffle(combined)
    if len(combined) != 70:
        raise RuntimeError(f"unexpected sheet size: {len(combined)}")

    sheet_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for index, (selection_stratum, row) in enumerate(combined, start=1):
        sheet_row_id = f"F5L{index:04d}"
        sheet_rows.append(
            {
                "sheet_row_id": sheet_row_id,
                "question": row.get("question", ""),
                "gold_answer": row.get("gold_answer", ""),
                "context_sent": row.get("context_sent", ""),
                "model_answer": row.get("model_answer", ""),
                "human_supported": "",
                "human_correct": "",
            }
        )
        sample_stratum = (
            "human_supported_disagreement"
            if selection_stratum == "human_supported_disagreement"
            else f"{row['arm_id']}|{row['context_state']}|{'answerable' if row['answerable'] else 'unanswerable'}"
        )
        key_rows.append(
            {
                "sheet_row_id": sheet_row_id,
                "selection_stratum": selection_stratum,
                "sample_stratum": sample_stratum,
                "qualified_row_id": str(row.get("qualified_row_id", "")),
                "item_id": str(row.get("item_id", "")),
                "arm_id": str(row.get("arm_id", "")),
                "category": str(row.get("category", "")),
                "answerable": str(row.get("answerable", "")),
                "context_state": row.get("context_state", ""),
                "context_detail": row.get("context_detail", ""),
                "judge_correct": row.get("judge_correct", ""),
                "judge_supported": row.get("judge_supported", ""),
                "judge_abstain_appropriate": row.get("judge_abstain_appropriate", ""),
                "human_supported_raw": row.get("human_supported_raw", ""),
                "human_correct_raw": row.get("human_correct_raw", ""),
                "source_split": row.get("source", "test"),
                "source_row_id": row.get("row_id", ""),
            }
        )

    hidden_columns = [column for column in sheet_rows[0] if column.startswith("judge_") or column in {"arm_id", "context_state", "selection_stratum"}]
    if hidden_columns:
        raise RuntimeError(f"hidden columns in sheet: {hidden_columns}")
    if len({row["qualified_row_id"] for row in key_rows}) != 70:
        raise RuntimeError("duplicate qualified_row_id in new sheet")
    f4.write_sheet(HERE / "labeling_sheet.csv", sheet_rows)
    write_rows_csv(HERE / "labeling_sheet_key.csv", key_rows)

    selection_rows: list[dict[str, Any]] = [
        {
            "selection_stratum": "human_supported_disagreement",
            "sample_stratum": "all",
            "candidate_rows": len(disagreement_candidates),
            "unique_rows": len(seen),
            "target_rows": SHEET_TARGET_DISAGREEMENTS,
            "selected_rows": len(disagreements),
            "seed": SHEET_SEED,
        }
    ]
    for key in sorted(strata):
        selection_rows.append(
            {
                "selection_stratum": "stratified_context",
                "sample_stratum": f"{key[0]}|{key[1]}|{key[2]}",
                "candidate_rows": len(strata[key]),
                "unique_rows": len(strata[key]),
                "target_rows": allocation[key],
                "selected_rows": allocation[key],
                "seed": SHEET_SEED,
            }
        )
    selection_rows.append(
        {
            "selection_stratum": "total",
            "sample_stratum": "all",
            "candidate_rows": 1100,
            "unique_rows": len({row["qualified_row_id"] for row in key_rows}),
            "target_rows": 70,
            "selected_rows": len(key_rows),
            "seed": SHEET_SEED,
        }
    )
    write_rows_csv(HERE / "labeling_sheet_selection.csv", selection_rows)
    return {
        "disagreements": disagreements,
        "stratified": stratified,
        "sheet_rows": sheet_rows,
        "key_rows": key_rows,
        "selection_rows": selection_rows,
        "seed": SHEET_SEED,
        "disagreement_candidates": len(disagreement_candidates),
        "unique_disagreements": len(seen),
    }


FIRST_REVIEW_FILES = (
    "answerable_review.csv",
    "handwritten_unanswerable_review.csv",
    "removal_review_clean_remainder.csv",
    "removal_review.csv",
)
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
SHARED_COPY_FIELDS = (
    "source_file",
    "question",
    "hidden_gold_answer",
    "audit_status_new",
    "hidden_count",
    "context_sent",
    "clean_sample",
    "gold_answer",
    "answer_terms",
    "dense_top10",
    "bm25_top10",
    "passage_text",
    "alt_gold_ids",
    "check_flags",
)


def clopper_pearson(successes: int, total: int) -> tuple[float | None, float | None]:
    if total <= 0:
        return None, None
    low = 0.0 if successes == 0 else float(beta.ppf(CI_LOW / 100.0, successes, total - successes + 1))
    high = 1.0 if successes == total else float(beta.ppf(CI_HIGH / 100.0, successes + 1, total - successes))
    return low, high


def first_raw_label(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text if text else "unreviewed"


def first_derived_decision(source_file: str, raw_decision: Any) -> str:
    raw = first_raw_label(raw_decision)
    if raw == "unreviewed":
        return "unreviewed"
    if source_file.startswith("removal_review"):
        return {"accept": "remove", "reject": "keep", "fix": "fix"}.get(raw, raw)
    return {"keep": "keep", "reject": "remove", "fix": "fix"}.get(raw, raw)


def second_derived_decision(row: dict[str, Any]) -> str:
    correct = label(row.get("human_correct"))
    supported = label(row.get("human_supported"))
    if correct == "no":
        return "remove"
    if correct == "abstained" and supported == "n/a":
        return "keep"
    if supported == "no":
        return "remove"
    if supported == "partly" or correct == "partly":
        return "fix"
    if supported == "yes" or correct == "yes":
        return "keep"
    return "unreviewed"


def shared_copy_value(field: str, value: Any) -> str:
    text = str(value or "").strip().translate(BN_DIGITS).replace("\u200e", "").replace("\u200f", "")
    if field == "clean_sample":
        return text.lower()
    if field == "hidden_count" and text:
        try:
            return format(float(text), "g")
        except ValueError:
            return text
    return text


def agreement_row(
    analysis: str,
    group: str,
    field_pair: str,
    first: list[str],
    second: list[str],
    note: str = "",
) -> dict[str, Any]:
    n = len(first)
    agrees = sum(left == right for left, right in zip(first, second))
    low, high = clopper_pearson(agrees, n)
    kappa = f4.cohen_kappa(first, second) if n else None
    kappa_low, kappa_high = f4.bootstrap_kappa_ci(first, second) if n >= 2 else (None, None)
    return {
        "analysis": analysis,
        "group": group,
        "field_pair": field_pair,
        "n": n,
        "agrees": agrees,
        "raw_agreement": fmt(agrees / n) if n else "n/a",
        "cp95_low": fmt(low) if low is not None else "n/a",
        "cp95_high": fmt(high) if high is not None else "n/a",
        "kappa": fmt(kappa) if kappa is not None else "n/a",
        "kappa_low": fmt(kappa_low) if kappa_low is not None else "n/a",
        "kappa_high": fmt(kappa_high) if kappa_high is not None else "n/a",
        "note": note,
    }


def confusion_rows(
    analysis: str,
    group: str,
    field_pair: str,
    first: list[str],
    second: list[str],
    first_labels: list[str],
    second_labels: list[str],
) -> list[dict[str, Any]]:
    counts = Counter(zip(first, second))
    return [
        {
            "analysis": analysis,
            "group": group,
            "field_pair": field_pair,
            "rater1_label": left,
            "rater2_label": right,
            "count": counts.get((left, right), 0),
        }
        for left in first_labels
        for right in second_labels
    ]


def second_reader_status(rows: list[dict[str, Any]]) -> dict[str, Any]:
    second = pd.read_csv(SECOND_READER, keep_default_na=False, dtype=str, encoding="utf-8-sig")
    first: dict[str, dict[str, Any]] = {}
    for source_file in FIRST_REVIEW_FILES:
        path = SECOND_READER.parent / source_file
        frame = pd.read_csv(path, keep_default_na=False, dtype=str, encoding="utf-8-sig")
        for record in frame.to_dict("records"):
            item_id = str(record.get("id", "")).strip()
            if not item_id:
                continue
            if item_id in first:
                raise RuntimeError(f"duplicate first-reader id across review files: {item_id}")
            item = dict(record)
            item["_first_source"] = source_file
            first[item_id] = item

    missing = [str(value) for value in second["id"] if str(value) not in first]
    if missing:
        raise RuntimeError(f"missing first-reader labels for {len(missing)} second-reader rows")

    joined: list[dict[str, Any]] = []
    for record in second.to_dict("records"):
        item_id = str(record["id"])
        first_row = first[item_id]
        source_file = str(record.get("source_file", "")).strip()
        if source_file != first_row["_first_source"]:
            raise RuntimeError(f"source mismatch for {item_id}: {source_file} != {first_row['_first_source']}")
        first_raw = first_raw_label(first_row.get("my_decision"))
        first_decision = first_derived_decision(source_file, first_row.get("my_decision"))
        second_decision = second_derived_decision(record)
        joined.append(
            {
                "id": item_id,
                "source_file": source_file,
                "first_source": first_row["_first_source"],
                "first_my_decision": first_raw,
                "first_my_notes": str(first_row.get("my_notes", "")),
                "human_correct": label(record.get("human_correct")),
                "human_supported": label(record.get("human_supported")),
                "review_note": str(record.get("review_note", "")),
                "first_derived_decision": first_decision,
                "second_derived_decision": second_decision,
                "include_primary_iaa": "true" if first_decision != "unreviewed" else "false",
                "question": str(record.get("question", "")),
            }
        )

    primary = [row for row in joined if row["include_primary_iaa"] == "true"]
    first_primary = [row["first_derived_decision"] for row in primary]
    second_primary = [row["second_derived_decision"] for row in primary]
    summary_rows: list[dict[str, Any]] = [
        agreement_row(
            "derived_item_decision",
            "overall",
            "first_keep_remove_fix__second_keep_remove_fix",
            first_primary,
            second_primary,
            "Primary IAA: first keep/accept/reject/fix mapped to keep/remove/fix; second labels mapped from support/correct; 7 first-unreviewed rows excluded.",
        )
    ]
    for source_file in FIRST_REVIEW_FILES:
        group_rows = [row for row in primary if row["source_file"] == source_file]
        if not group_rows:
            continue
        summary_rows.append(
            agreement_row(
                "derived_item_decision",
                source_file,
                "first_keep_remove_fix__second_keep_remove_fix",
                [row["first_derived_decision"] for row in group_rows],
                [row["second_derived_decision"] for row in group_rows],
                "Source-specific derived item-decision IAA.",
            )
        )

    strict_rows: list[dict[str, Any]] = []
    for field, second_field in (
        ("first_my_decision__human_correct", "human_correct"),
        ("first_my_decision__human_supported", "human_supported"),
    ):
        strict_rows.append(
            agreement_row(
                "strict_crosswalk",
                "overall",
                field,
                [row["first_my_decision"] for row in joined],
                [row[second_field] for row in joined],
                "No shared label vocabulary; descriptive cross-tab only. Kappa is not meaningful because the label sets are not the same construct.",
            )
        )
        row = strict_rows[-1]
        row["raw_agreement"] = "n/a"
        row["kappa"] = "n/a"
        row["kappa_low"] = "n/a"
        row["kappa_high"] = "n/a"
        row["cp95_low"] = "n/a"
        row["cp95_high"] = "n/a"
        row["agrees"] = ""
        row["n"] = len(joined)

    shared_rows: list[dict[str, Any]] = []
    for field in SHARED_COPY_FIELDS:
        left_values: list[str] = []
        right_values: list[str] = []
        exact_agrees = 0
        for record in second.to_dict("records"):
            item_id = str(record["id"])
            first_row = first[item_id]
            left = str(record.get(field, ""))
            right = str(first_row.get(field, "")) if field != "source_file" else str(first_row["_first_source"])
            if not left.strip() or not right.strip():
                continue
            left_values.append(shared_copy_value(field, left))
            right_values.append(shared_copy_value(field, right))
            exact_agrees += left == right
        if not left_values:
            continue
        n = len(left_values)
        normalized_agrees = sum(a == b for a, b in zip(left_values, right_values))
        low, high = clopper_pearson(normalized_agrees, n)
        kappa = f4.cohen_kappa(left_values, right_values)
        kappa_low, kappa_high = f4.bootstrap_kappa_ci(left_values, right_values)
        shared_rows.append(
            {
                "field": field,
                "field_role": "copied_metadata_not_independent_annotation",
                "n_both_nonblank": n,
                "exact_agrees": exact_agrees,
                "exact_agreement": fmt(exact_agrees / n),
                "normalized_agrees": normalized_agrees,
                "normalized_agreement": fmt(normalized_agrees / n),
                "cp95_low": fmt(low),
                "cp95_high": fmt(high),
                "kappa": fmt(kappa),
                "kappa_low": fmt(kappa_low),
                "kappa_high": fmt(kappa_high),
                "note": "Inherited from the first-review row when second_reader_sample.csv was built; agreement is a copy audit, not independent IAA.",
            }
        )
        summary_rows.append(
            {
                "analysis": "shared_copied_metadata",
                "group": "overall",
                "field_pair": field,
                "n": n,
                "agrees": normalized_agrees,
                "raw_agreement": fmt(normalized_agrees / n),
                "cp95_low": fmt(low),
                "cp95_high": fmt(high),
                "kappa": fmt(kappa),
                "kappa_low": fmt(kappa_low),
                "kappa_high": fmt(kappa_high),
                "note": "Copied metadata; not independent annotation.",
            }
        )

    for row in strict_rows:
        summary_rows.append(row)

    confusion: list[dict[str, Any]] = []
    decision_labels = ["keep", "remove", "fix"]
    confusion.extend(
        confusion_rows(
            "derived_item_decision",
            "overall",
            "first_keep_remove_fix__second_keep_remove_fix",
            first_primary,
            second_primary,
            decision_labels,
            decision_labels,
        )
    )
    for source_file in FIRST_REVIEW_FILES:
        group_rows = [row for row in primary if row["source_file"] == source_file]
        if not group_rows:
            continue
        confusion.extend(
            confusion_rows(
                "derived_item_decision",
                source_file,
                "first_keep_remove_fix__second_keep_remove_fix",
                [row["first_derived_decision"] for row in group_rows],
                [row["second_derived_decision"] for row in group_rows],
                decision_labels,
                decision_labels,
            )
        )
    first_raw_labels = sorted({row["first_my_decision"] for row in joined})
    for field in ("human_correct", "human_supported"):
        second_labels = sorted({row[field] for row in joined})
        confusion.extend(
            confusion_rows(
                "strict_crosswalk",
                "overall",
                f"first_my_decision__{field}",
                [row["first_my_decision"] for row in joined],
                [row[field] for row in joined],
                first_raw_labels,
                second_labels,
            )
        )
    for field in ("audit_status_new", "clean_sample"):
        left = []
        right = []
        for record in second.to_dict("records"):
            item_id = str(record["id"])
            first_row = first[item_id]
            left_value = str(record.get(field, "")).strip()
            right_value = str(first_row.get(field, "")).strip()
            if not left_value or not right_value:
                continue
            left.append(shared_copy_value(field, left_value))
            right.append(shared_copy_value(field, right_value))
        if left:
            labels = sorted(set(left + right))
            confusion.extend(confusion_rows("shared_copied_metadata", "overall", field, left, right, labels, labels))

    write_rows_csv(HERE / "second_reader_join.csv", joined)
    write_rows_csv(HERE / "second_reader_agreement.csv", summary_rows)
    write_rows_csv(HERE / "second_reader_shared_fields.csv", shared_rows)
    write_rows_csv(HERE / "second_reader_confusion.csv", confusion)
    return {
        "joined": joined,
        "primary": primary,
        "summary_rows": summary_rows,
        "shared_rows": shared_rows,
        "confusion": confusion,
        "n_joined": len(joined),
        "n_primary": len(primary),
        "n_first_unreviewed": len(joined) - len(primary),
        "overall": summary_rows[0],
        "label_counts": {
            "human_correct": dict(sorted(Counter(row["human_correct"] for row in joined).items())),
            "human_supported": dict(sorted(Counter(row["human_supported"] for row in joined).items())),
            "first_my_decision": dict(sorted(Counter(row["first_my_decision"] for row in joined).items())),
        },
    }


def markdown_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def confusion_markdown(
    rows: list[dict[str, Any]],
    analysis: str,
    group: str,
    field_pair: str,
    first_labels: list[str],
    second_labels: list[str],
) -> list[str]:
    lookup = {
        (row["rater1_label"], row["rater2_label"]): row["count"]
        for row in rows
        if row["analysis"] == analysis and row["group"] == group and row["field_pair"] == field_pair
    }
    headers = ["first \\ second"] + second_labels
    body = [
        [left] + [str(lookup.get((left, right), 0)) for right in second_labels]
        for left in first_labels
    ]
    return markdown_table(headers, body)


def write_report(
    hashes_before: int,
    hashes_after: int,
    item1: dict[str, Any],
    item2: dict[str, Any],
    item3: dict[str, Any],
    item4: dict[str, Any],
    item5: list[dict[str, Any]],
    item6: dict[str, Any],
    item7: dict[str, Any],
    item8: dict[str, Any],
) -> None:
    lines: list[str] = []
    lines.append("# Follow-up 5 continuation analysis")
    lines.append("")
    lines.append(
        "Strictly offline and read-only. No dataset, split, prompt, judge output, or label sheet was modified. "
        "All new outputs are in `results/final_analysis/followup5/`."
    )
    lines.append("")
    lines.append(f"- Protected hashes before: `{hashes_before}`")
    lines.append(f"- Protected hashes after: `{hashes_after}`")
    lines.append("- API calls: `0` by construction; this script only reads local files.")
    lines.append("")

    lines.append("## 1. Derived support labels")
    lines.append("")
    lines.append("Derived rule: `human_supported` becomes `n/a` when context is NO CONTEXT/empty or the model abstained; otherwise the raw human label is retained.")
    lines.append("")
    lines.append(f"Rows changing label: `{len(item1['changes'])}`")
    lines.append("")
    if item1["changes"]:
        lines.extend(
            markdown_table(
                [
                    "source",
                    "row_id",
                    "qualified_row_id",
                    "item_id",
                    "arm_id",
                    "context",
                    "abstained",
                    "human raw",
                    "human derived",
                    "judge supported",
                    "judge correct",
                ],
                [
                    [
                        row["source"],
                        row["row_id"],
                        row["qualified_row_id"],
                        row["item_id"],
                        row["arm_id"],
                        row["context_state"],
                        row["abstained"],
                        row["human_supported_raw"],
                        row["human_supported_derived"],
                        row["judge_supported"],
                        row["judge_correct"],
                    ]
                    for row in item1["changes"]
                ],
            )
        )
    lines.append("")
    lines.append("### Supported agreement")
    lines.append("")
    lines.extend(
        markdown_table(
            ["source", "version", "subset", "n", "agree", "raw agreement [95%]", "kappa [95%]"],
            [
                [
                    row["source"],
                    row["version"],
                    row["subset"],
                    row["n_rows"],
                    row["agrees_n"],
                    f"{row['raw_agreement']} {row['raw_agreement_95']}",
                    f"{row['kappa']} {row['kappa_95']}",
                ]
                for row in item1["agreement_rows"]
            ],
        )
    )
    lines.append("")
    lines.append("### With-context confusion matrices")
    lines.append("")
    for source in (*SOURCES, "pooled"):
        for version in ("raw", "derived"):
            lines.append(f"**{source} / {version}**")
            lines.append("")
            rows = item1["confusion_by_source"][(source, version)]
            lines.extend(
                markdown_table(
                    ["human supported", "judge n/a", "judge no", "judge partly", "judge yes", "row n"],
                    [
                        [
                            row["human_supported"],
                            row["judge_n_a"],
                            row["judge_no"],
                            row["judge_partly"],
                            row["judge_yes"],
                            row["row_n"],
                        ]
                        for row in rows
                    ],
                )
            )
            lines.append("")

    lines.append("## 2. Judge sensitivity on human-unsupported answered with-context rows")
    lines.append("")
    summary = item2["summary"][0]
    lines.append(
        f"Unique pooled eligible rows: `{summary['n_pooled_eligible_unique']}`; selected human `no`/`partly` rows: `{summary['n_selected']}`; judge flagged `no`/`partly`: `{summary['judge_flagged_n']}`; judge flag rate `{summary['judge_flag_rate']}` with Clopper-Pearson 95% CI `{summary['judge_flag_rate_cp95']}`."
    )
    lines.append("")
    lines.append(
        f"Dedupe: {summary['dedupe_rule']}. Duplicate groups: `{summary['duplicate_groups_n']}`; duplicate rows: `{summary['duplicate_rows_n']}`. Human `no`=`{summary['human_no_n']}`, `partly`=`{summary['human_partly_n']}`."
    )
    lines.append("")
    lines.extend(
        markdown_table(
            [
                "source",
                "row_id",
                "item_id",
                "arm_id",
                "human supported",
                "human correct",
                "judge supported",
                "judge correct",
                "judge flagged",
            ],
            [
                [
                    row["source"],
                    row["row_id"],
                    row["item_id"],
                    row["arm_id"],
                    row["human_supported_raw"],
                    row["human_correct_raw"],
                    row["judge_supported"],
                    row["judge_correct"],
                    row["judge_flagged_no_or_partly"],
                ]
                for row in item2["detail_rows"]
            ],
        )
    )
    lines.append("")
    if item2["duplicate_rows"]:
        lines.append("### Duplicate underlying rows")
        lines.append("")
        lines.extend(
            markdown_table(
                [
                    "item_id",
                    "arm_id",
                    "source",
                    "row_id",
                    "human supported",
                    "judge supported",
                    "conflict",
                ],
                [
                    [
                        row["item_id"],
                        row["arm_id"],
                        row["source"],
                        row["row_id"],
                        row["human_supported_raw"],
                        row["judge_supported"],
                        row["duplicate_group_has_conflicting_labels"],
                    ]
                    for row in item2["duplicate_rows"]
                ],
            )
        )
        lines.append("")

    lines.append("## 3. Audit-sheet overlap")
    lines.append("")
    lines.extend(
        markdown_table(
            [
                "item_id",
                "arm_id",
                "audit supported",
                "sheet supported",
                "audit correct",
                "sheet correct",
                "agrees supported",
                "agrees correct",
            ],
            [
                [
                    row["item_id"],
                    row["arm_id"],
                    row["audit_human_supported"],
                    row["sheet_human_supported"],
                    row["audit_human_correct"],
                    row["sheet_human_correct"],
                    row["agrees_supported"],
                    row["agrees_correct"],
                ]
                for row in item3["overlap_rows"]
            ],
        )
    )
    lines.append("")
    lines.extend(
        markdown_table(
            ["field", "n", "agree", "raw agreement [95%]", "kappa [95%]"],
            [
                [
                    row["field"],
                    row["n_overlap"],
                    row["agrees_n"],
                    f"{row['raw_agreement']} {row['raw_agreement_95']}",
                    f"{row['kappa']} {row['kappa_95']}",
                ]
                for row in item3["agreement_rows"]
            ],
        )
    )
    lines.append("")

    lines.append("## 4. Accuracy sensitivity")
    lines.append("")
    lines.append(
        f"False-positive sample: `{item4['false_positive_n']}/{item4['positive_n']}` human `correct != yes`; upper 95% Clopper-Pearson false-positive limit `{fmt(item4['false_positive_upper'])}`. Scenario (c) subtracts this limit times the remaining judge-yes answerable rows after excluding the 30-row positive sample. C0 has no positive-sample rows; applying the pooled retrieval-arm limit to C0 is an extrapolation."
    )
    lines.append("")
    lines.extend(
        markdown_table(
            [
                "arm",
                "scenario",
                "n",
                "successes",
                "estimate",
                "95% CI",
                "substituted failed rows",
                "substituted human yes",
                "remaining judge yes",
            ],
            [
                [
                    row["arm"],
                    row["scenario"],
                    row["n_answerable_items"],
                    row["successes"],
                    row["estimate"],
                    row["ci95"],
                    row["substituted_failed_rows"],
                    row["substituted_human_yes"],
                    row["remaining_judge_yes_rows"],
                ]
                for row in item4["point_rows"]
            ],
        )
    )
    lines.append("")
    lines.extend(
        markdown_table(
            ["comparison", "scenario", "difference", "95% CI"],
            [
                [row["comparison"], row["scenario"], row["difference"], row["ci95"]]
                for row in item4["pair_rows"]
            ],
        )
    )
    lines.append("")

    lines.append("## 5. Abstention decomposition")
    lines.append("")
    lines.extend(
        markdown_table(
            [
                "arm",
                "group",
                "n",
                "abstained",
                "answered",
                "abstention rate [95%]",
                "with context n",
                "with context abstained",
                "share of abstentions",
                "no context n",
                "no context abstained",
                "share of abstentions",
            ],
            [
                [
                    row["arm"],
                    row["answerability_group"],
                    row["n_rows"],
                    row["abstained_n"],
                    row["answered_n"],
                    f"{row['abstention_rate']} {row['abstention_rate_95']}",
                    row["context_present_n"],
                    row["context_present_abstained_n"],
                    row["context_present_abstained_share_of_abstentions"],
                    row["context_absent_n"],
                    row["context_absent_abstained_n"],
                    row["context_absent_abstained_share_of_abstentions"],
                ]
                for row in item5
            ],
        )
    )
    lines.append("")
    lines.append("`no context` above includes empty and literal `NO CONTEXT` rows; the CSV records both counts separately.")
    lines.append("")

    lines.append("## 6. Faithfulness recomputation")
    lines.append("")
    lines.append("Stage 3 baseline uses `judge_supported=yes` among answered answerable rows. The labeled-subset rows recompute the same denominator with the derived human support label; these labeled subsets are not population estimates because the 64-row sheet is stratum-enriched. Faithfulness CIs use Wilson 95% intervals; item 4 uses item-cluster bootstrap as requested.")
    lines.append("")
    lines.extend(
        markdown_table(
            ["population", "arm", "n", "support source", "yes n", "yes rate", "95% CI", "raw human yes rate", "derived human yes rate"],
            [
                [
                    row["population"],
                    row["arm"],
                    row["n_answered_answerable"],
                    row["support_source"],
                    row["yes_n"],
                    row["yes_rate"],
                    row["ci95"],
                    row["raw_human_yes_rate"],
                    row["human_derived_yes_rate"],
                ]
                for row in item6["baseline_rows"] + item6["human_rows"]
            ],
        )
    )
    lines.append("")

    lines.append("## 7. New 70-row labeling sheet")
    lines.append("")
    lines.append(
        f"Seed `{item7['seed']}`. Disagreement candidates `{item7['disagreement_candidates']}`; unique `{item7['unique_disagreements']}`; selected `{len(item7['disagreements'])}`. Stratified context rows `{len(item7['stratified'])}`. Every row is unique by `qualified_row_id`. Judge labels, strata, and context state appear only in the key."
    )
    lines.append("")
    lines.extend(
        markdown_table(
            ["selection stratum", "sample stratum", "candidates", "target", "selected"],
            [
                [
                    row["selection_stratum"],
                    row["sample_stratum"],
                    row["candidate_rows"],
                    row["target_rows"],
                    row["selected_rows"],
                ]
                for row in item7["selection_rows"]
            ],
        )
    )
    lines.append("")
    lines.append("Files: `labeling_sheet.csv`, `labeling_sheet_key.csv`, `labeling_sheet_selection.csv`.")
    lines.append("")

    lines.append("## 8. Second-reader inter-annotator agreement")
    lines.append("")
    lines.append(
        f"Joined `{item8['n_joined']}` second-reader rows to the four first-reader review files by `id`; `{item8['n_primary']}` rows have a first-reader decision and enter the primary analysis. `{item8['n_first_unreviewed']}` first-reader rows were blank (all in `removal_review_clean_remainder.csv`) and are excluded from the primary IAA."
    )
    lines.append("")
    lines.append("The two reviewers used different vocabularies: first reader `my_decision` (`keep`/`accept`/`reject`/`fix`) versus second reader `human_correct` (`yes`/`no`/`partly`/`abstained`) and `human_supported` (`yes`/`no`/`partly`/`n/a`). The primary table therefore uses an explicit item-decision crosswalk: first `keep`/`Keep` -> `keep`, `reject`/`Reject` -> `remove`, `fix` -> `fix` for answerable/unanswerable sheets; removal-sheet `Accept` -> `remove` and `Reject` -> `keep`; second `human_supported=yes` -> `keep`, `partly` -> `fix`, `no` -> `remove`, and `abstained`+`n/a` -> `keep` (valid naturally unanswerable item).")
    lines.append("")
    lines.append("Label counts:")
    lines.append("")
    lines.append(f"- First `my_decision`: `{json.dumps(item8['label_counts']['first_my_decision'], ensure_ascii=False)}`.")
    lines.append(f"- Second `human_correct`: `{json.dumps(item8['label_counts']['human_correct'], ensure_ascii=False)}`.")
    lines.append(f"- Second `human_supported`: `{json.dumps(item8['label_counts']['human_supported'], ensure_ascii=False)}`.")
    lines.append("")
    lines.append("### 8.1 Primary derived item-decision agreement")
    lines.append("")
    primary_rows = [row for row in item8["summary_rows"] if row["analysis"] == "derived_item_decision"]
    lines.extend(
        markdown_table(
            ["group", "n", "agrees", "raw agreement", "CP 95%", "kappa", "kappa bootstrap 95%"],
            [
                [
                    row["group"],
                    row["n"],
                    row["agrees"],
                    row["raw_agreement"],
                    f"[{row['cp95_low']}, {row['cp95_high']}]",
                    row["kappa"],
                    f"[{row['kappa_low']}, {row['kappa_high']}]",
                ]
                for row in primary_rows
            ],
        )
    )
    lines.append("")
    lines.append("Raw agreement uses Clopper-Pearson 95% intervals; kappa uses 10,000-row bootstrap intervals with seed `20261124`.")
    lines.append("")
    lines.append("#### Primary confusion matrix: overall")
    lines.append("")
    lines.extend(
        confusion_markdown(
            item8["confusion"],
            "derived_item_decision",
            "overall",
            "first_keep_remove_fix__second_keep_remove_fix",
            ["keep", "remove", "fix"],
            ["keep", "remove", "fix"],
        )
    )
    lines.append("")
    for source_file in FIRST_REVIEW_FILES:
        if not any(row["group"] == source_file for row in primary_rows):
            continue
        lines.append(f"#### Primary confusion matrix: `{source_file}`")
        lines.append("")
        lines.extend(
            confusion_markdown(
                item8["confusion"],
                "derived_item_decision",
                source_file,
                "first_keep_remove_fix__second_keep_remove_fix",
                ["keep", "remove", "fix"],
                ["keep", "remove", "fix"],
            )
        )
        lines.append("")
    lines.append("### 8.2 Strict crosswalk (descriptive only; labels are not the same construct)")
    lines.append("")
    strict_rows = [row for row in item8["summary_rows"] if row["analysis"] == "strict_crosswalk"]
    lines.extend(
        markdown_table(
            ["field pair", "n", "raw agreement", "kappa", "note"],
            [
                [row["field_pair"], row["n"], row["raw_agreement"], row["kappa"], row["note"]]
                for row in strict_rows
            ],
        )
    )
    lines.append("")
    lines.append("The following matrices are full cross-tabs, not IAA estimates: first `my_decision` and second `human_correct`/`human_supported` do not share a label scale.")
    lines.append("")
    first_raw_labels = sorted({row["first_my_decision"] for row in item8["joined"]})
    for field, title in (("human_correct", "human_correct"), ("human_supported", "human_supported")):
        second_labels = sorted({row[field] for row in item8["joined"]})
        lines.append(f"#### Cross-tab: first `my_decision` × second `{title}`")
        lines.append("")
        lines.extend(
            confusion_markdown(
                item8["confusion"],
                "strict_crosswalk",
                "overall",
                f"first_my_decision__{field}",
                first_raw_labels,
                second_labels,
            )
        )
        lines.append("")
    lines.append("### 8.3 Shared same-name fields")
    lines.append("")
    lines.append("The only same-name shared fields are inherited dataset metadata copied when `second_reader_sample.csv` was built; they are not independent second-reader annotations. The table is a copy audit, not IAA.")
    lines.append("")
    lines.extend(
        markdown_table(
            ["field", "n both", "exact agree", "normalized agree", "CP 95%", "kappa", "role"],
            [
                [
                    row["field"],
                    row["n_both_nonblank"],
                    f"{row['exact_agrees']}/{row['n_both_nonblank']} ({row['exact_agreement']})",
                    f"{row['normalized_agrees']}/{row['n_both_nonblank']} ({row['normalized_agreement']})",
                    f"[{row['cp95_low']}, {row['cp95_high']}]",
                    row["kappa"],
                    row["field_role"],
                ]
                for row in item8["shared_rows"]
            ],
        )
    )
    lines.append("")
    lines.append("Normalization: `clean_sample` is lowercased, `hidden_count` is compared numerically, Bengali digits are mapped to ASCII, and LRM/RLM marks are stripped before comparison; `exact agree` remains the unnormalized check.")
    lines.append("")
    lines.append("#### Copy-audit confusion matrices for categorical metadata")
    lines.append("")
    for field in ("audit_status_new", "clean_sample"):
        field_rows = [
            row
            for row in item8["confusion"]
            if row["analysis"] == "shared_copied_metadata" and row["field_pair"] == field
        ]
        labels = sorted({row["rater1_label"] for row in field_rows} | {row["rater2_label"] for row in field_rows})
        lines.append(f"#### Copy-audit confusion: `{field}`")
        lines.append("")
        lines.extend(
            confusion_markdown(
                item8["confusion"],
                "shared_copied_metadata",
                "overall",
                field,
                labels,
                labels,
            )
        )
        lines.append("")
    lines.append("The full categorical copy-audit matrices are in `second_reader_confusion.csv` under `analysis=shared_copied_metadata`; free-text metadata fields are exact-copy checks, not annotation fields.")
    lines.append("")
    lines.append("Files: `second_reader_join.csv`, `second_reader_agreement.csv`, `second_reader_shared_fields.csv`, `second_reader_confusion.csv`.")
    lines.append("")
    lines.append("## Output files")
    lines.append("")
    for path in sorted(HERE.glob("*")):
        if path.is_file() and path.name != Path(__file__).name:
            lines.append(f"- `{path.name}`")
    lines.append("")
    (HERE / "followup5_continuation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    hashes_before = f4.rs34.verify_hashes()
    if hashes_before != 20:
        raise RuntimeError(f"unexpected protected hash count before: {hashes_before}")

    base = f4.load_base()
    if base["hashes_before"] != 20:
        raise RuntimeError(f"unexpected base hash count: {base['hashes_before']}")
    rows = load_labeled_rows()

    item1 = item1_support_agreement(rows)
    item2 = item2_judge_sensitivity(rows)
    item3 = item3_audit_sheet_overlap(rows)
    item4 = item4_accuracy_sensitivity(base)
    item5 = item5_abstention_decomposition(base)
    item6 = item6_faithfulness(base, rows)
    item7 = item7_new_sheet(base, rows)
    item8 = second_reader_status(rows)

    hashes_after = f4.rs34.verify_hashes()
    if hashes_after != hashes_before:
        raise RuntimeError(f"protected hashes changed: {hashes_before} -> {hashes_after}")

    write_report(hashes_before, hashes_after, item1, item2, item3, item4, item5, item6, item7, item8)
    write_json_file(
        HERE / "followup5_continuation_run.json",
        {
            "protected_hashes_before": hashes_before,
            "protected_hashes_after": hashes_after,
            "api_calls_made": 0,
            "bootstraps": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "sheet_seed": item7["seed"],
            "sheet_rows": len(item7["sheet_rows"]),
            "labeling_sheet_rows": len(rows),
            "outputs": sorted(path.name for path in HERE.glob("*") if path.is_file()),
        },
    )
    print(f"protected_hashes_before {hashes_before}")
    print(f"protected_hashes_after {hashes_after}")
    print(f"derived_supported_changes {len(item1['changes'])}")
    print(f"judge_sensitivity_unsupported {item2['summary'][0]['n_selected']} flagged {item2['summary'][0]['judge_flagged_n']}")
    print(f"audit_sheet_overlap {len(item3['overlap_rows'])}")
    print(f"new_sheet_rows {len(item7['sheet_rows'])}")
    print(f"second_reader_primary_n {item8['n_primary']} raw {item8['overall']['raw_agreement']} kappa {item8['overall']['kappa']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
