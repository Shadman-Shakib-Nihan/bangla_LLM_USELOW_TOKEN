from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "results" / "final_run"))
sys.path.insert(0, str(ROOT / "bangla-rag" / "src"))

import run_stage3_stage4 as rs34
from phase5_eval import normalize_answer

ARMS = ("C0", "dense_top5_C1", "M1_B512", "M2_B512")
BOOT_SEED = rs34.BOOTSTRAP_SEED
BOOT_REPLICATES = rs34.BOOTSTRAP_REPLICATES
CI_LOW = rs34.CI_LOW
CI_HIGH = rs34.CI_HIGH
BOOTSTRAP_INDEX_CACHE: dict[int, np.ndarray] = {}
JUDGE_CORRECT_EXACT = "correct_exact"
JUDGE_CORRECT_LENIENT = "correct_lenient_yes_partly"
JUDGE_SUPPORTED = "supported_exact"
JUDGE_ABSTAIN = "abstain_exact"


def read_csv(path: Path, encoding: str = "utf-8-sig") -> list[dict[str, str]]:
    with path.open(encoding=encoding, newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv_df(path: Path, rows: list[dict[str, Any]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    if total == 0:
        return 0.0, 1.0
    z = rs34.Z_95
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def cohen_kappa(left: list[str], right: list[str]) -> float:
    labels = sorted(set(left) | set(right))
    n = len(left)
    observed = sum(a == b for a, b in zip(left, right)) / n
    expected = sum((left.count(label) / n) * (right.count(label) / n) for label in labels)
    if expected >= 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def bootstrap_indices(n_clusters: int) -> np.ndarray:
    if n_clusters not in BOOTSTRAP_INDEX_CACHE:
        rng = np.random.default_rng(BOOT_SEED)
        BOOTSTRAP_INDEX_CACHE[n_clusters] = rng.integers(0, n_clusters, size=(BOOT_REPLICATES, n_clusters))
    return BOOTSTRAP_INDEX_CACHE[n_clusters]


def cluster_groups(items: list[str], clusters: dict[str, str]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, item_id in enumerate(items):
        groups[clusters.get(item_id, item_id)].append(index)
    return dict(sorted(groups.items()))


def boot_mean_ci(items: list[str], clusters: dict[str, str], values: np.ndarray) -> tuple[float, float]:
    groups = cluster_groups(items, clusters)
    roots = sorted(groups)
    cluster_values = np.array([values[groups[root]].sum() for root in roots], dtype=float)
    cluster_sizes = np.array([len(groups[root]) for root in roots], dtype=float)
    indices = bootstrap_indices(len(roots))
    totals = cluster_values[indices].sum(axis=1)
    counts = cluster_sizes[indices].sum(axis=1)
    boot = totals / counts
    low, high = np.percentile(boot, [CI_LOW, CI_HIGH])
    return float(low), float(high)


def boot_ratio_ci(
    items: list[str],
    clusters: dict[str, str],
    numerators: np.ndarray,
    denominators: np.ndarray,
) -> tuple[float, float]:
    groups = cluster_groups(items, clusters)
    roots = sorted(groups)
    num_by_cluster = np.array([numerators[groups[root]].sum() for root in roots], dtype=float)
    den_by_cluster = np.array([denominators[groups[root]].sum() for root in roots], dtype=float)
    indices = bootstrap_indices(len(roots))
    boot_num = num_by_cluster[indices].sum(axis=1)
    boot_den = den_by_cluster[indices].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = np.where(boot_den > 0, boot_num / boot_den, np.nan)
    boot = boot[np.isfinite(boot)]
    low, high = np.percentile(boot, [CI_LOW, CI_HIGH])
    return float(low), float(high)


def boot_common_means(
    items: list[str],
    clusters: dict[str, str],
    values_by_arm: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    groups = cluster_groups(items, clusters)
    roots = sorted(groups)
    cluster_sizes = np.array([len(groups[root]) for root in roots], dtype=float)
    indices = bootstrap_indices(len(roots))
    result: dict[str, np.ndarray] = {}
    for arm_id, values in values_by_arm.items():
        cluster_values = np.array([values[groups[root]].sum() for root in roots], dtype=float)
        result[arm_id] = cluster_values[indices].sum(axis=1) / cluster_sizes[indices].sum(axis=1)
    return result


def audit_stats() -> dict[str, dict[str, Any]]:
    blind = read_csv(ROOT / "results" / "final_run" / "stage4_spotcheck_blind.csv")
    key = json.loads((ROOT / "results" / "final_run" / "stage4_spotcheck_key.json").read_text(encoding="utf-8"))
    key_by_sample = {row["sample_id"]: row for row in key["rows"]}
    pairs = [(row, key_by_sample[row["sample_id"]]) for row in blind]

    def record(
        name: str,
        left_field: str,
        right_field: str,
        left_transform: Callable[[str], str],
        right_transform: Callable[[str], str],
    ) -> dict[str, Any]:
        left = [left_transform(blind_row[left_field]) for blind_row, _ in pairs]
        right = [right_transform(key_row[right_field]) for _, key_row in pairs]
        successes = sum(a == b for a, b in zip(left, right))
        low, high = wilson_interval(successes, len(pairs))
        return {
            "name": name,
            "successes": successes,
            "total": len(pairs),
            "estimate": successes / len(pairs),
            "ci_low": low,
            "ci_high": high,
            "kappa": cohen_kappa(left, right),
        }

    exact_correct = record(
        JUDGE_CORRECT_EXACT,
        "human_correct",
        "judge_correct",
        lambda value: value,
        lambda value: value,
    )
    lenient_transform = lambda value: "yes_partly" if value in {"yes", "partly"} else value
    lenient_correct = record(
        JUDGE_CORRECT_LENIENT,
        "human_correct",
        "judge_correct",
        lenient_transform,
        lenient_transform,
    )
    supported = record(
        JUDGE_SUPPORTED,
        "human_supported",
        "judge_supported",
        lambda value: value,
        lambda value: value,
    )
    abstain = record(
        JUDGE_ABSTAIN,
        "human_abstain_appropriate",
        "judge_abstain_appropriate",
        lambda value: value,
        lambda value: value,
    )
    return {
        JUDGE_CORRECT_EXACT: exact_correct,
        JUDGE_CORRECT_LENIENT: lenient_correct,
        JUDGE_SUPPORTED: supported,
        JUDGE_ABSTAIN: abstain,
    }


def connected_clusters(test_ids: list[str]) -> tuple[dict[str, str], dict[str, int]]:
    rows = read_csv(ROOT / "bangla-rag" / "data" / "custom_final_v3.csv")
    parent: dict[str, str] = {}

    def add(node: str) -> str:
        parent.setdefault(node, node)
        return node

    def find(node: str) -> str:
        add(node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for row in rows:
        record_id = add(row["source_record_id"])
        if row.get("passage_id"):
            union(record_id, "passage:" + row["passage_id"])
        for removed_id in (row.get("removed_evidence_ids") or "").split("|"):
            if removed_id:
                union(record_id, "removed:" + removed_id)
    clusters = {item_id: find(item_id) for item_id in test_ids}
    sizes = Counter(clusters.values())
    return clusters, dict(sorted(Counter(sizes.values()).items()))


def augment_records(loaded: dict[str, Any], clusters: dict[str, str]) -> list[dict[str, Any]]:
    records = [dict(record) for record in loaded["records"]]
    dense_by_item = {record["item_id"]: record for record in records if record["arm_id"] == "dense_top5_C1"}
    augmented: list[dict[str, Any]] = []
    for record in records:
        row = dict(record)
        answerable = row["answerable"]
        answer_norm = normalize_answer(row["text"])
        gold_norm = normalize_answer(row["gold_answer"])
        dense_has_gold = bool(answerable and dense_by_item[row["item_id"]]["evidence_recall"])
        row["cluster"] = clusters.get(row["item_id"], row["item_id"])
        row["judge_correct_strict"] = bool(
            row["judge_correct"] == ("yes" if answerable else "abstained")
        )
        row["judge_correct_lenient"] = bool(
            row["judge_correct"] in {"yes", "partly"} if answerable else row["judge_correct"] == "abstained"
        )
        row["exact_containment"] = bool(answerable and gold_norm and gold_norm in answer_norm)
        row["supported_yes"] = bool(row["judge_supported"] == "yes")
        row["judge_abstain_appropriate"] = bool(row["judge_abstain_appropriate"] == "yes")
        row["dense_has_gold"] = dense_has_gold
        row["retrieval_miss"] = bool(answerable and not row["evidence_recall"])
        row["compression_dropped"] = bool(
            row["arm_id"] in {"M1_B512", "M2_B512"} and dense_has_gold and not row["evidence_recall"]
        )
        row["ignored_context"] = bool(answerable and row["evidence_recall"] and row["judge_correct"] != "yes")
        row["wrong_abstention"] = bool(answerable and row["abstained"])
        row["correct_abstention"] = bool(not answerable and row["abstained"])
        row["hallucination"] = bool(not answerable and not row["abstained"])
        row["judge_success"] = row["judge_correct_strict"]
        augmented.append(row)
    return augmented


METRIC_SPECS: list[dict[str, Any]] = [
    {
        "key": "judge_correct_yes_answerable",
        "label": "Judge-validated accuracy: correct=yes (answerable)",
        "eligible": lambda row: row["answerable"],
        "value": lambda row: float(row["judge_correct_strict"]),
        "audit": JUDGE_CORRECT_EXACT,
        "kind": "proportion",
    },
    {
        "key": "judge_correct_yes_or_partly_answerable",
        "label": "Judge-validated accuracy: yes+partly (answerable)",
        "eligible": lambda row: row["answerable"],
        "value": lambda row: float(row["judge_correct_lenient"]),
        "audit": JUDGE_CORRECT_LENIENT,
        "kind": "proportion",
    },
    {
        "key": "exact_containment_answerable",
        "label": "Exact-containment accuracy (answerable)",
        "eligible": lambda row: row["answerable"],
        "value": lambda row: float(row["exact_containment"]),
        "audit": None,
        "kind": "proportion",
    },
    {
        "key": "answer_evidence_recall",
        "label": "Answer-evidence recall (answerable)",
        "eligible": lambda row: row["answerable"],
        "value": lambda row: float(row["evidence_recall"]),
        "audit": None,
        "kind": "proportion",
    },
    {
        "key": "supported_yes_answered_answerable",
        "label": "Faithfulness: supported=yes among answered answerable",
        "eligible": lambda row: row["answerable"] and not row["abstained"],
        "value": lambda row: float(row["supported_yes"]),
        "audit": JUDGE_SUPPORTED,
        "kind": "proportion",
    },
    {
        "key": "wrong_abstention_answerable",
        "label": "Wrong abstention (answerable)",
        "eligible": lambda row: row["answerable"],
        "value": lambda row: float(row["abstained"]),
        "audit": None,
        "kind": "proportion",
    },
    {
        "key": "correct_abstention_hand_written",
        "label": "Correct abstention: hand-written unanswerable",
        "eligible": lambda row: not row["answerable"] and row["unanswerable_kind"] == "naturally_unanswerable",
        "value": lambda row: float(row["abstained"]),
        "audit": None,
        "kind": "proportion",
    },
    {
        "key": "correct_abstention_removal_based",
        "label": "Correct abstention: removal-based unanswerable",
        "eligible": lambda row: row["unanswerable_kind"] == "removed_evidence",
        "value": lambda row: float(row["abstained"]),
        "audit": None,
        "kind": "proportion",
    },
    {
        "key": "judge_abstain_appropriate_hand_written",
        "label": "Judge abstain-appropriate: hand-written unanswerable",
        "eligible": lambda row: not row["answerable"] and row["unanswerable_kind"] == "naturally_unanswerable",
        "value": lambda row: float(row["judge_abstain_appropriate"]),
        "audit": JUDGE_ABSTAIN,
        "kind": "proportion",
    },
    {
        "key": "judge_abstain_appropriate_removal_based",
        "label": "Judge abstain-appropriate: removal-based unanswerable",
        "eligible": lambda row: row["unanswerable_kind"] == "removed_evidence",
        "value": lambda row: float(row["judge_abstain_appropriate"]),
        "audit": JUDGE_ABSTAIN,
        "kind": "proportion",
    },
    {
        "key": "hallucination_unanswerable",
        "label": "Hallucination: answered unanswerable item",
        "eligible": lambda row: not row["answerable"],
        "value": lambda row: float(row["hallucination"]),
        "audit": None,
        "kind": "proportion",
    },
    {
        "key": "mean_prompt_tokens",
        "label": "Mean prompt tokens",
        "eligible": lambda row: True,
        "value": lambda row: float(row["prompt_tokens"]),
        "audit": None,
        "kind": "continuous",
    },
    {
        "key": "mean_output_tokens",
        "label": "Mean output tokens",
        "eligible": lambda row: True,
        "value": lambda row: float(row["output_tokens"]),
        "audit": None,
        "kind": "continuous",
    },
    {
        "key": "cost_per_correct_answer",
        "label": "Cost per correct answer (all items)",
        "eligible": lambda row: True,
        "value": None,
        "numerator": lambda row: float(row["cost_usd"]),
        "denominator": lambda row: float(row["judge_success"]),
        "audit": JUDGE_CORRECT_EXACT,
        "kind": "ratio",
    },
]


def in_subset(record: dict[str, Any], subset_name: str) -> bool:
    return True if subset_name == "all_275" else bool(record["human_reviewed"])


def audit_label(audits: dict[str, dict[str, Any]], audit_key: str | None) -> str:
    if audit_key is None:
        return "n/a (not judge-based)"
    entry = audits[audit_key]
    return f"{100 * entry['estimate']:.1f}% [{100 * entry['ci_low']:.1f}, {100 * entry['ci_high']:.1f}]"


def compute_metric_rows(
    records: list[dict[str, Any]],
    clusters: dict[str, str],
    audits: dict[str, dict[str, Any]],
    subset_name: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in METRIC_SPECS:
        for arm_id in ARMS:
            arm_records = [record for record in records if record["arm_id"] == arm_id and in_subset(record, subset_name)]
            eligible = [record for record in arm_records if spec["eligible"](record)]
            items = sorted({record["item_id"] for record in eligible})
            by_item = {record["item_id"]: record for record in eligible}
            if spec["kind"] == "ratio":
                numerators = np.array([spec["numerator"](by_item[item]) for item in items], dtype=float)
                denominators = np.array([spec["denominator"](by_item[item]) for item in items], dtype=float)
                denominator_total = int(denominators.sum())
                estimate = float(numerators.sum() / denominator_total) if denominator_total else float("nan")
                ci_low, ci_high = boot_ratio_ci(items, clusters, numerators, denominators)
            else:
                values = np.array([spec["value"](by_item[item]) for item in items], dtype=float)
                denominator_total = len(items)
                estimate = float(values.mean()) if values.size else float("nan")
                ci_low, ci_high = boot_mean_ci(items, clusters, values) if values.size else (float("nan"), float("nan"))
            rows.append(
                {
                    "subset": subset_name,
                    "metric_key": spec["key"],
                    "metric": spec["label"],
                    "arm": arm_id,
                    "n_subset_items": len(arm_records),
                    "n_denominator": denominator_total,
                    "estimate": estimate,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "audit60_agreement": audit_label(audits, spec["audit"]),
                    "audit60_key": spec["audit"] or "",
                    "judge_based": bool(spec["audit"]),
                }
            )
    return rows


def fmt_cell(row: dict[str, Any]) -> str:
    if row["metric_key"] == "cost_per_correct_answer":
        return f"{row['estimate']:.6f} [{row['ci_low']:.6f}, {row['ci_high']:.6f}]"
    if row["metric_key"] in {"mean_prompt_tokens", "mean_output_tokens"}:
        return f"{row['estimate']:.2f} [{row['ci_low']:.2f}, {row['ci_high']:.2f}]"
    return f"{row['estimate']:.4f} [{row['ci_low']:.4f}, {row['ci_high']:.4f}]"


def metric_markdown(metric_rows: list[dict[str, Any]], subset_name: str) -> list[str]:
    subset_rows = [row for row in metric_rows if row["subset"] == subset_name]
    by_key_arm = {(row["metric_key"], row["arm"]): row for row in subset_rows}
    lines = [f"### Per-arm metrics: {subset_name}", ""]
    lines.append("| metric | n | " + " | ".join(ARMS) + " | audit60 agreement/CI |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for spec in METRIC_SPECS:
        rows = [by_key_arm[(spec["key"], arm)] for arm in ARMS]
        denominators = [row["n_denominator"] for row in rows]
        n_text = str(denominators[0]) if len(set(denominators)) == 1 else ", ".join(f"{arm}={n}" for arm, n in zip(ARMS, denominators))
        cells = [fmt_cell(row) for row in rows]
        lines.append("| " + " | ".join([spec["label"], n_text, *cells, rows[0]["audit60_agreement"]]) + " |")
    return lines


def compute_paired_rows(
    records: list[dict[str, Any]],
    clusters: dict[str, str],
    audits: dict[str, dict[str, Any]],
    subset_name: str,
    spec: dict[str, Any],
) -> list[dict[str, Any]]:
    eligible = [record for record in records if in_subset(record, subset_name) and spec["eligible"](record)]
    by_arm_item: dict[str, dict[str, dict[str, Any]]] = {}
    for arm_id in ARMS:
        arm_records = [record for record in eligible if record["arm_id"] == arm_id]
        by_arm_item[arm_id] = {record["item_id"]: record for record in arm_records}
    common_items = sorted(set.intersection(*(set(by_arm_item[arm]) for arm in ARMS)))
    values_by_arm = {
        arm_id: np.array([spec["value"](by_arm_item[arm_id][item]) for item in common_items], dtype=float)
        for arm_id in ARMS
    }
    boot_means = boot_common_means(common_items, clusters, values_by_arm)
    estimates = {arm_id: float(values.mean()) for arm_id, values in values_by_arm.items()}
    pairs = [
        ("dense_top5_C1", "M1_B512"),
        ("dense_top5_C1", "M2_B512"),
        ("M1_B512", "M2_B512"),
        ("dense_top5_C1", "C0"),
        ("M1_B512", "C0"),
        ("M2_B512", "C0"),
    ]
    rows: list[dict[str, Any]] = []
    for left, right in pairs:
        delta = estimates[left] - estimates[right]
        boot_delta = boot_means[left] - boot_means[right]
        low, high = np.percentile(boot_delta, [CI_LOW, CI_HIGH])
        rows.append(
            {
                "subset": subset_name,
                "metric_key": spec["key"],
                "metric": spec["label"],
                "comparison": f"{left} - {right}",
                "n_items": len(common_items),
                "delta": delta,
                "ci_low": float(low),
                "ci_high": float(high),
                "significant": bool(not (low <= 0 <= high)),
                "audit60_agreement": audit_label(audits, spec["audit"]),
                "audit60_key": spec["audit"],
            }
        )
    return rows


def paired_markdown(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## Paired passage-group bootstrap differences",
        "",
        "Primary outcome: judge-validated correct=yes on answerable items. The lenient correct=yes+partly outcome is also shown.",
        "",
        "| subset | outcome | comparison | delta | bootstrap 95% CI | significant | audit60 agreement/CI |",
        "|---|---|---|---:|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["subset"],
                    row["metric_key"],
                    row["comparison"],
                    f"{row['delta']:.4f}",
                    f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}]",
                    "YES" if row["significant"] else "NO",
                    row["audit60_agreement"],
                ]
            )
            + " |"
        )
    lines.append("")
    not_significant = [row for row in rows if row["metric_key"] == "judge_correct_yes_answerable" and not row["significant"]]
    lines.append("### Strict correct=yes differences that are not significant")
    lines.append("")
    if not_significant:
        for row in not_significant:
            lines.append(f"- {row['subset']}: {row['comparison']} (CI [{row['ci_low']:.4f}, {row['ci_high']:.4f}])")
    else:
        lines.append("- None")
    return lines


def compute_token_savings(
    records: list[dict[str, Any]],
    clusters: dict[str, str],
    subset_name: str,
) -> list[dict[str, Any]]:
    eligible = [record for record in records if in_subset(record, subset_name)]
    by_arm_item = {
        arm_id: {record["item_id"]: record for record in eligible if record["arm_id"] == arm_id}
        for arm_id in ARMS
    }
    common_items = sorted(set.intersection(*(set(by_arm_item[arm]) for arm in ARMS)))
    values_by_arm = {
        arm_id: np.array([by_arm_item[arm_id][item]["prompt_tokens"] for item in common_items], dtype=float)
        for arm_id in ARMS
    }
    boot_means = boot_common_means(common_items, clusters, values_by_arm)
    dense_mean = float(values_by_arm["dense_top5_C1"].mean())
    rows: list[dict[str, Any]] = []
    for arm_id in ("M1_B512", "M2_B512"):
        arm_mean = float(values_by_arm[arm_id].mean())
        estimate = 100.0 * (dense_mean - arm_mean) / dense_mean
        boot_reduction = 100.0 * (boot_means["dense_top5_C1"] - boot_means[arm_id]) / boot_means["dense_top5_C1"]
        low, high = np.percentile(boot_reduction, [CI_LOW, CI_HIGH])
        rows.append(
            {
                "subset": subset_name,
                "comparison": f"{arm_id} vs dense_top5_C1",
                "dense_mean_prompt_tokens": dense_mean,
                "arm_mean_prompt_tokens": arm_mean,
                "prompt_token_reduction_pct": estimate,
                "ci_low": float(low),
                "ci_high": float(high),
            }
        )
    return rows


def token_savings_markdown(rows: list[dict[str, Any]]) -> list[str]:
    return [
        "## Prompt-token savings",
        "",
        "| subset | comparison | dense mean tokens | arm mean tokens | reduction % | bootstrap 95% CI |",
        "|---|---|---:|---:|---:|---|",
        *[
            "| "
            + " | ".join(
                [
                    row["subset"],
                    row["comparison"],
                    f"{row['dense_mean_prompt_tokens']:.2f}",
                    f"{row['arm_mean_prompt_tokens']:.2f}",
                    f"{row['prompt_token_reduction_pct']:.2f}",
                    f"[{row['ci_low']:.2f}, {row['ci_high']:.2f}]",
                ]
            )
            + " |"
            for row in rows
        ],
    ]


def plot_accuracy_tokens(metric_rows: list[dict[str, Any]]) -> None:
    lookup = {(row["subset"], row["metric_key"], row["arm"]): row for row in metric_rows}
    x_values, x_errors, y_values, y_errors, labels = [], [], [], [], []
    for arm_id in ARMS:
        token_row = lookup[("all_275", "mean_prompt_tokens", arm_id)]
        accuracy_row = lookup[("all_275", "judge_correct_yes_answerable", arm_id)]
        x_values.append(token_row["estimate"])
        x_errors.append([token_row["estimate"] - token_row["ci_low"], token_row["ci_high"] - token_row["estimate"]])
        y_values.append(accuracy_row["estimate"])
        y_errors.append([accuracy_row["estimate"] - accuracy_row["ci_low"], accuracy_row["ci_high"] - accuracy_row["estimate"]])
        labels.append(arm_id)
    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.errorbar(
        x_values,
        y_values,
        xerr=np.array(x_errors).T,
        yerr=np.array(y_errors).T,
        fmt="o",
        capsize=4,
        color="#1f4e79",
    )
    for x, y, label in zip(x_values, y_values, labels):
        axis.annotate(label, (x, y), xytext=(6, 6), textcoords="offset points", fontsize=9)
    axis.set_xlabel("Mean prompt tokens (all 275 items)")
    axis.set_ylabel("Judge-validated accuracy: correct=yes (answerable)")
    axis.set_title("Stage 3 accuracy vs prompt tokens")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(HERE / "accuracy_vs_prompt_tokens.png", dpi=180)
    figure.savefig(HERE / "accuracy_vs_prompt_tokens.pdf")
    plt.close(figure)


def plot_phase4_recall() -> None:
    rows = read_csv(ROOT / "bangla-rag" / "results" / "phase4_results_all.csv")
    selected = [
        row
        for row in rows
        if row["dataset"] == "tydi_heldout"
        and row["retriever"] == "Dense (e5-small)"
        and row["method"] in {"M1", "M2"}
        and row["budget_tokens"] in {"256", "512", "1024"}
    ]
    figure, axis = plt.subplots(figsize=(8, 5.5))
    for method, color in (("M1", "#2ca02c"), ("M2", "#d62728")):
        method_rows = sorted(
            [row for row in selected if row["method"] == method],
            key=lambda row: int(row["budget_tokens"]),
        )
        x = [float(row["mean_e5_tokens"]) for row in method_rows]
        y = [float(row["answer_evidence_recall"]) for row in method_rows]
        xerr = [
            [x_value - float(row["e5_ci_low"]) for x_value, row in zip(x, method_rows)],
            [float(row["e5_ci_high"]) - x_value for x_value, row in zip(x, method_rows)],
        ]
        yerr = [
            [y_value - float(row["recall_ci_low"]) for y_value, row in zip(y, method_rows)],
            [float(row["recall_ci_high"]) - y_value for y_value, row in zip(y, method_rows)],
        ]
        axis.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="o-", capsize=4, color=color, label=f"{method} (256/512/1024)")
    axis.set_xlabel("Mean E5 tokens")
    axis.set_ylabel("Answer-evidence recall")
    axis.set_title("Phase 4 retrieval-only recall curve (TyDi held-out, dense)")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(HERE / "phase4_retrieval_recall_curve.png", dpi=180)
    figure.savefig(HERE / "phase4_retrieval_recall_curve.pdf")
    plt.close(figure)


def leakage_excluded_ids(test_ids: list[str]) -> set[str]:
    rows = read_csv(ROOT / "bangla-rag" / "results" / "final_build" / "leakage_audit_per_item.csv")
    return {
        row["item_id"]
        for row in rows
        if row["audit_rule"] == "phase5_1_stronger_hidden_set"
        and row["audit_flag"] == "True"
        and row["item_id"] in set(test_ids)
    }


def integrity_summary(loaded: dict[str, Any], clusters: dict[str, str], cluster_sizes: dict[str, int]) -> dict[str, Any]:
    checks = loaded["checks"]
    rows_per_arm = {arm: sum(1 for record in loaded["records"] if record["arm_id"] == arm) for arm in ARMS}
    test_ids = set(loaded["test_ids"])
    fix_rows = read_csv(ROOT / "bangla-rag" / "results" / "final_build" / "pending_fix.csv")
    fix_ids = [row["id"] for row in fix_rows if row["my_decision"] == "fix"]
    gold_typo_item = "cd_0058"
    return {
        "rows_per_arm": rows_per_arm,
        "expected_keys": checks["expected_keys"],
        "generation_rows": checks["generation_rows"],
        "judge_rows": checks["judge_rows"],
        "generation_unique_keys": checks["generation_unique_keys"],
        "judge_unique_keys": checks["judge_unique_keys"],
        "duplicate_generation_rows": checks["generation_rows"] - checks["generation_unique_keys"],
        "duplicate_judge_rows": checks["judge_rows"] - checks["judge_unique_keys"],
        "unparseable_judge_outputs": checks["judge_rows"] - checks["judge_parse_ok"],
        "judge_prompt_hash_ok": checks["judge_prompt_hash_ok"],
        "missing_generation_items": checks["generation_missing"],
        "missing_judge_items": checks["judge_missing"],
        "extra_generation_items": checks["generation_extra"],
        "extra_judge_items": checks["judge_extra"],
        "generation_judge_key_mismatch": checks["generation_judge_key_mismatch"],
        "stage0_nonactive_archived_rows": checks["stage0_nonactive_archived_rows"],
        "connected_clusters": len(set(clusters.values())),
        "cluster_size_counts": cluster_sizes,
        "fix_rows": {
            "ids": fix_ids,
            "in_test": [item_id for item_id in fix_ids if item_id in test_ids],
            "action": "none; no fix row is in the frozen test split",
        },
        "gold_typo": {
            "item": gold_typo_item,
            "in_test": gold_typo_item in test_ids,
            "action": "none; no gold_typo item is in the frozen test split",
        },
    }


def integrity_markdown(integrity: dict[str, Any], hashes_before: int, hashes_after: int) -> list[str]:
    return [
        "## Integrity",
        "",
        f"- Protected hashes before analysis: `{hashes_before}` verified.",
        f"- Protected hashes after analysis: `{hashes_after}` verified.",
        f"- Rows per arm: " + ", ".join(f"`{arm}`={count}" for arm, count in integrity["rows_per_arm"].items()),
        f"- Duplicate generation rows: `{integrity['duplicate_generation_rows']}`.",
        f"- Duplicate judge rows: `{integrity['duplicate_judge_rows']}`.",
        f"- Unparseable judge outputs: `{integrity['unparseable_judge_outputs']}`.",
        f"- Missing generation items: `{integrity['missing_generation_items']}`.",
        f"- Missing judge items: `{integrity['missing_judge_items']}`.",
        f"- Connected passage groups among test items: `{integrity['connected_clusters']}`; size counts `{integrity['cluster_size_counts']}`.",
        f"- `fix` rows in test: `{integrity['fix_rows']['in_test']}`; no test rows were excluded or corrected.",
        f"- `gold_typo` item in test: `{integrity['gold_typo']['in_test']}`; no test rows were corrected.",
    ]


def snapshot_examples(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    categories = {
        "retrieval_miss": lambda row: row["retrieval_miss"],
        "compression_dropped_answer": lambda row: row["compression_dropped"],
        "ignored_context": lambda row: row["ignored_context"],
        "wrong_abstention": lambda row: row["wrong_abstention"],
        "hallucination_unanswerable": lambda row: row["hallucination"],
    }
    result: dict[str, list[dict[str, Any]]] = {}
    for name, predicate in categories.items():
        candidates = sorted(
            [row for row in records if predicate(row)],
            key=lambda row: (row["item_id"], row["arm_id"]),
        )
        by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in candidates:
            by_arm[row["arm_id"]].append(row)
        ordered_arms = [arm for arm in ARMS if by_arm[arm]]
        selected: list[dict[str, Any]] = []
        while len(selected) < 10 and any(by_arm[arm] for arm in ordered_arms):
            for arm_id in ordered_arms:
                if by_arm[arm_id] and len(selected) < 10:
                    selected.append(by_arm[arm_id].pop(0))
        examples = []
        for row in selected:
            context = row["context_sent"]
            snippet = " ".join(context[:400].split())
            example = {
                "item_id": row["item_id"],
                "arm": row["arm_id"],
                "question": row["question"],
                "gold": row["gold_answer"],
                "answer": row["text"],
                "context": context,
                "context_snippet": snippet,
                "judge_correct": row["judge_correct"],
                "judge_supported": row["judge_supported"],
            }
            if name == "compression_dropped_answer":
                example["dense_context_snippet"] = " ".join(
                    next(record for record in records if record["arm_id"] == "dense_top5_C1" and record["item_id"] == row["item_id"])["context_sent"][:400].split()
                )
            examples.append(example)
        result[name] = examples
    return result


def error_counts(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    categories = {
        "retrieval_miss": lambda row: row["retrieval_miss"],
        "compression_dropped_answer": lambda row: row["compression_dropped"],
        "ignored_context": lambda row: row["ignored_context"],
        "wrong_abstention": lambda row: row["wrong_abstention"],
        "hallucination_unanswerable": lambda row: row["hallucination"],
    }
    result: dict[str, dict[str, Any]] = {}
    for name, predicate in categories.items():
        rows = [row for row in records if predicate(row)]
        result[name] = {
            "rows": len(rows),
            "by_arm": {arm: sum(1 for row in rows if row["arm_id"] == arm) for arm in ARMS},
            "unique_items": len({row["item_id"] for row in rows}),
        }
    return result


def error_markdown(counts: dict[str, dict[str, Any]], examples: dict[str, list[dict[str, Any]]]) -> list[str]:
    lines = [
        "# Error analysis",
        "",
        "Definitions are row-level over the 1,100 frozen generation/judge rows.",
        "",
        "| category | rows | unique items | " + " | ".join(ARMS) + " |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, count in counts.items():
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    str(count["rows"]),
                    str(count["unique_items"]),
                    *[str(count["by_arm"][arm]) for arm in ARMS],
                ]
            )
            + " |"
        )
    lines.append("")
    for name, examples_for_category in examples.items():
        lines.extend([f"## {name}", ""])
        for index, example in enumerate(examples_for_category, start=1):
            lines.extend(
                [
                    f"### {index}. {example['item_id']} ({example['arm']})",
                    "",
                    f"- question: {example['question']}",
                    f"- gold: {example['gold']}",
                    f"- answer: {example['answer']}",
                    f"- context snippet: {example['context_snippet']}",
                    "",
                ]
            )
    return lines


def audit_markdown(audits: dict[str, dict[str, Any]]) -> list[str]:
    lines = [
        "## 60-row judge audit agreement",
        "",
        "These values are shown next to every judge-based number in the metric and paired tables.",
        "",
        "| judge mapping | successes | total | agreement | Wilson 95% CI | kappa |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for entry in audits.values():
        lines.append(
            "| "
            + " | ".join(
                [
                    entry["name"],
                    str(entry["successes"]),
                    str(entry["total"]),
                    f"{100 * entry['estimate']:.1f}%",
                    f"[{100 * entry['ci_low']:.1f}, {100 * entry['ci_high']:.1f}]",
                    f"{entry['kappa']:.4f}",
                ]
            )
            + " |"
        )
    return lines


def main() -> int:
    hashes_before = rs34.verify_hashes()
    config = rs34.load_config()
    loaded = rs34.load_records(config)
    test_ids = loaded["test_ids"]
    clusters, cluster_sizes = connected_clusters(test_ids)
    records = augment_records(loaded, clusters)
    audits = audit_stats()

    metric_rows: list[dict[str, Any]] = []
    for subset_name in ("all_275", "human_reviewed"):
        metric_rows.extend(compute_metric_rows(records, clusters, audits, subset_name))

    paired_rows: list[dict[str, Any]] = []
    strict_spec = next(spec for spec in METRIC_SPECS if spec["key"] == "judge_correct_yes_answerable")
    lenient_spec = next(spec for spec in METRIC_SPECS if spec["key"] == "judge_correct_yes_or_partly_answerable")
    for subset_name in ("all_275", "human_reviewed"):
        paired_rows.extend(compute_paired_rows(records, clusters, audits, subset_name, strict_spec))
        paired_rows.extend(compute_paired_rows(records, clusters, audits, subset_name, lenient_spec))

    token_rows: list[dict[str, Any]] = []
    for subset_name in ("all_275", "human_reviewed"):
        token_rows.extend(compute_token_savings(records, clusters, subset_name))

    excluded = leakage_excluded_ids(test_ids)
    leakage_records = [record for record in records if record["item_id"] not in excluded]
    leakage_rows: list[dict[str, Any]] = []
    gold_typo_rows: list[dict[str, Any]] = []
    for subset_name in ("all_275", "human_reviewed"):
        leakage_rows.extend(compute_metric_rows(leakage_records, clusters, audits, subset_name))
        gold_typo_rows.extend(compute_metric_rows(records, clusters, audits, subset_name))

    counts = error_counts(records)
    examples = snapshot_examples(records)
    integrity = integrity_summary(loaded, clusters, cluster_sizes)

    write_csv_df(HERE / "integrity.csv", [{"field": key, "value": json.dumps(value, ensure_ascii=False)} for key, value in integrity.items()])
    write_csv_df(HERE / "per_arm_metrics.csv", metric_rows)
    write_csv_df(HERE / "paired_differences.csv", paired_rows)
    write_csv_df(HERE / "token_savings.csv", token_rows)
    write_csv_df(HERE / "sensitivity_leakage_excluded.csv", leakage_rows)
    write_csv_df(HERE / "sensitivity_gold_typo.csv", gold_typo_rows)
    write_json(HERE / "audit_agreement.json", audits)
    write_json(HERE / "error_counts.json", counts)
    write_json(HERE / "error_examples.json", examples)

    plot_accuracy_tokens(metric_rows)
    plot_phase4_recall()

    (HERE / "error_analysis.md").write_text("\n".join(error_markdown(counts, examples)) + "\n", encoding="utf-8")

    hashes_after = rs34.verify_hashes()
    integrity["hashes_before"] = hashes_before
    integrity["hashes_after"] = hashes_after
    write_json(HERE / "integrity.json", integrity)

    report = ["# Stage 3 final analysis", ""]
    report.extend(integrity_markdown(integrity, hashes_before, hashes_after))
    report.extend(
        [
            "",
            "## Definitions",
            "",
            "- Judge-validated strict: answerable rows with `judge_correct=yes`; lenient: `judge_correct=yes` or `partly`.",
            "- Exact-containment: normalized gold answer is an exact substring of the normalized model answer; deterministic, not a judge output.",
            "- Evidence recall: normalized gold answer is an exact substring of the frozen context; answerable rows only.",
            "- Faithfulness: `judge_supported=yes` among answerable rows where the model did not abstain.",
            "- Wrong abstention: arm-specific abstention sentinel on an answerable row.",
            "- Correct abstention: arm-specific abstention sentinel on an unanswerable row; hand-written and removal-based rows are reported separately.",
            "- Hallucination: answered row on an unanswerable item.",
            "- Cost per correct answer: total frozen generation cost divided by strict judge-validated successes across all items in the subset.",
            "- Bootstrap: 10,000 passage-group cluster resamples, seed 20261124, percentile 95% CIs; paired comparisons resample the same clusters across arms.",
            "- No judge output was corrected; audit agreement is reported alongside judge-based numbers.",
            "- No best arm was selected.",
            "",
        ]
    )
    report.extend(metric_markdown(metric_rows, "all_275"))
    report.append("")
    report.extend(metric_markdown(metric_rows, "human_reviewed"))
    report.append("")
    report.extend(paired_markdown(paired_rows))
    report.append("")
    report.extend(token_savings_markdown(token_rows))
    report.extend(
        [
            "",
            "## Figures",
            "",
            "- `accuracy_vs_prompt_tokens.png` and `accuracy_vs_prompt_tokens.pdf`: Stage 3 accuracy vs mean prompt tokens.",
            "- `phase4_retrieval_recall_curve.png` and `phase4_retrieval_recall_curve.pdf`: Phase 4 retrieval-only recall curve for M1/M2 at 256/512/1024 tokens.",
            "",
        ]
    )
    report.extend(audit_markdown(audits))
    report.append("")
    report.extend(
        [
            "## Sensitivity tables",
            "",
            f"### (a) Excluding stronger-rule leakage-flagged test items ({len(excluded)} excluded, {len(test_ids) - len(excluded)} retained)",
            "",
        ]
    )
    report.extend(metric_markdown(leakage_rows, "all_275"))
    report.append("")
    report.extend(metric_markdown(leakage_rows, "human_reviewed"))
    report.append("")
    report.extend(
        [
            "### (b) Corrected gold for gold_typo items",
            "",
            "No `gold_typo` item is in the frozen test split, so corrected gold affects 0 rows. The table is identical to the main table and no judge output was changed.",
            "",
        ]
    )
    report.extend(metric_markdown(gold_typo_rows, "all_275"))
    report.append("")
    report.extend(metric_markdown(gold_typo_rows, "human_reviewed"))
    report.extend(
        [
            "",
            "### (c) Judge audit agreement",
            "",
            "See the 60-row judge audit agreement table above and the `audit60 agreement/CI` column in every judge-based metric row.",
            "",
            "## Error analysis",
            "",
            "Counts and 10 verbatim examples per category are in `error_analysis.md`; full fields are in `error_examples.json`.",
        ]
    )
    (HERE / "stage3_analysis.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_json(
        HERE / "stage3_analysis.json",
        {
            "hashes_before": hashes_before,
            "hashes_after": hashes_after,
            "integrity": integrity,
            "audit": audits,
            "excluded_leakage_test_items": sorted(excluded),
            "outputs": sorted(path.name for path in HERE.iterdir() if path.is_file()),
        },
    )

    print(
        json.dumps(
            {
                "status": "stage3_analysis_complete",
                "hashes_before": hashes_before,
                "hashes_after": hashes_after,
                "rows_per_arm": integrity["rows_per_arm"],
                "fix_rows_in_test": integrity["fix_rows"]["in_test"],
                "gold_typo_in_test": integrity["gold_typo"]["in_test"],
                "leakage_items_excluded": len(excluded),
                "output_dir": str(HERE),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
