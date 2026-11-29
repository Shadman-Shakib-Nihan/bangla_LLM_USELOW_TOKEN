from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ANALYSIS_DIR = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ANALYSIS_DIR))
sys.path.insert(0, str(ROOT / "results" / "final_run"))
sys.path.insert(0, str(ROOT / "bangla-rag" / "src"))

import run_stage3_analysis as analysis
import run_stage3_stage4 as rs34
from phase5_eval import normalize_answer

ARMS = analysis.ARMS
SUBSETS = ("all_275", "human_reviewed")
FAIL = "n/a"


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
            writer.writerow({key: row.get(key, FAIL) for key in columns})


def plain_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        cells = [str(cell) if cell not in (None, "") else FAIL for cell in row]
        if len(cells) != len(headers):
            raise ValueError(f"row width mismatch: {len(cells)} vs {len(headers)}")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def number(value: float, metric_key: str) -> str:
    if metric_key in {"mean_prompt_tokens", "mean_output_tokens"}:
        return f"{value:.2f}"
    if metric_key == "cost_per_correct_answer":
        return f"{value:.6f}"
    return f"{value:.4f}"


def interval(low: float, high: float, metric_key: str) -> str:
    return f"[{number(low, metric_key)}, {number(high, metric_key)}]"


def denominator_text(rows_by_arm: dict[str, dict[str, Any]], field: str = "n_denominator") -> str:
    return "; ".join(f"{arm}={rows_by_arm[arm][field]}" for arm in ARMS)


def metric_plain_rows(metric_rows: list[dict[str, Any]], subset_name: str) -> list[dict[str, Any]]:
    rows = [row for row in metric_rows if row["subset"] == subset_name]
    by_key_arm = {(row["metric_key"], row["arm"]): row for row in rows}
    result: list[dict[str, Any]] = []
    for spec in analysis.METRIC_SPECS:
        arm_rows = {arm: by_key_arm[(spec["key"], arm)] for arm in ARMS}
        result.append(
            {
                "subset": subset_name,
                "metric": spec["label"],
                "n": denominator_text(arm_rows),
                "C0_estimate": number(arm_rows["C0"]["estimate"], spec["key"]),
                "C0_ci95": interval(arm_rows["C0"]["ci_low"], arm_rows["C0"]["ci_high"], spec["key"]),
                "dense_top5_C1_estimate": number(arm_rows["dense_top5_C1"]["estimate"], spec["key"]),
                "dense_top5_C1_ci95": interval(arm_rows["dense_top5_C1"]["ci_low"], arm_rows["dense_top5_C1"]["ci_high"], spec["key"]),
                "M1_B512_estimate": number(arm_rows["M1_B512"]["estimate"], spec["key"]),
                "M1_B512_ci95": interval(arm_rows["M1_B512"]["ci_low"], arm_rows["M1_B512"]["ci_high"], spec["key"]),
                "M2_B512_estimate": number(arm_rows["M2_B512"]["estimate"], spec["key"]),
                "M2_B512_ci95": interval(arm_rows["M2_B512"]["ci_low"], arm_rows["M2_B512"]["ci_high"], spec["key"]),
            }
        )
    return result


def metric_plain_table(rows: list[dict[str, Any]]) -> list[str]:
    headers = [
        "subset",
        "metric",
        "n",
        "C0 estimate",
        "C0 95% CI",
        "dense_top5_C1 estimate",
        "dense_top5_C1 95% CI",
        "M1_B512 estimate",
        "M1_B512 95% CI",
        "M2_B512 estimate",
        "M2_B512 95% CI",
    ]
    table_rows = [
        [
            row["subset"],
            row["metric"],
            row["n"],
            row["C0_estimate"],
            row["C0_ci95"],
            row["dense_top5_C1_estimate"],
            row["dense_top5_C1_ci95"],
            row["M1_B512_estimate"],
            row["M1_B512_ci95"],
            row["M2_B512_estimate"],
            row["M2_B512_ci95"],
        ]
        for row in rows
    ]
    return plain_table(headers, table_rows)


def discordant_counts(
    records: list[dict[str, Any]],
    subset_name: str,
    spec: dict[str, Any],
    left: str,
    right: str,
) -> dict[str, int]:
    eligible = [row for row in records if analysis.in_subset(row, subset_name) and spec["eligible"](row)]
    by_arm_item = {
        arm: {row["item_id"]: row for row in eligible if row["arm_id"] == arm}
        for arm in ARMS
    }
    items = sorted(set.intersection(*(set(by_arm_item[arm]) for arm in ARMS)))
    left_values = [int(bool(spec["value"](by_arm_item[left][item]))) for item in items]
    right_values = [int(bool(spec["value"](by_arm_item[right][item]))) for item in items]
    left_only = sum(1 for a, b in zip(left_values, right_values) if a == 1 and b == 0)
    right_only = sum(1 for a, b in zip(left_values, right_values) if a == 0 and b == 1)
    return {
        "n_items": len(items),
        "left_only": left_only,
        "right_only": right_only,
        "discordant_total": left_only + right_only,
    }


def paired_rows_with_discordance(
    records: list[dict[str, Any]],
    clusters: dict[str, str],
    audits: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    specs = [
        next(spec for spec in analysis.METRIC_SPECS if spec["key"] == "judge_correct_yes_answerable"),
        next(spec for spec in analysis.METRIC_SPECS if spec["key"] == "judge_correct_yes_or_partly_answerable"),
    ]
    result: list[dict[str, Any]] = []
    for subset_name in SUBSETS:
        for spec in specs:
            paired = analysis.compute_paired_rows(records, clusters, audits, subset_name, spec)
            for row in paired:
                left, right = row["comparison"].split(" - ")
                counts = discordant_counts(records, subset_name, spec, left, right)
                result.append(
                    {
                        "subset": subset_name,
                        "outcome": spec["key"],
                        "comparison": row["comparison"],
                        "n_items": counts["n_items"],
                        "estimate": f"{row['delta']:.4f}",
                        "ci95": f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}]",
                        "left_only_count": counts["left_only"],
                        "right_only_count": counts["right_only"],
                        "discordant_total": counts["discordant_total"],
                    }
                )
    return result


def paired_plain_table(rows: list[dict[str, Any]]) -> list[str]:
    headers = [
        "subset",
        "outcome",
        "comparison",
        "n_items",
        "estimate",
        "95% CI",
        "left_only_count",
        "right_only_count",
        "discordant_total",
    ]
    keys = ["subset", "outcome", "comparison", "n_items", "estimate", "ci95", "left_only_count", "right_only_count", "discordant_total"]
    return plain_table(headers, [[row[key] for key in keys] for row in rows])


def token_rows_plain(metric_rows: list[dict[str, Any]], token_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    token_lookup = {(row["subset"], row["arm"]): row for row in metric_rows if row["metric_key"] == "mean_prompt_tokens"}
    reduction_lookup = {(row["subset"], row["comparison"]): row for row in token_rows}
    result: list[dict[str, Any]] = []
    for subset_name in SUBSETS:
        dense = token_lookup[(subset_name, "dense_top5_C1")]
        arm_values = {
            arm: token_lookup[(subset_name, arm)]
            for arm in ARMS
        }
        m1 = reduction_lookup[(subset_name, "M1_B512 vs dense_top5_C1")]
        m2 = reduction_lookup[(subset_name, "M2_B512 vs dense_top5_C1")]
        result.append(
            {
                "subset": subset_name,
                "C0_mean": f"{arm_values['C0']['estimate']:.2f}",
                "C0_ci95": interval(arm_values["C0"]["ci_low"], arm_values["C0"]["ci_high"], "mean_prompt_tokens"),
                "dense_top5_C1_mean": f"{dense['estimate']:.2f}",
                "dense_top5_C1_ci95": interval(dense["ci_low"], dense["ci_high"], "mean_prompt_tokens"),
                "M1_B512_mean": f"{arm_values['M1_B512']['estimate']:.2f}",
                "M1_B512_ci95": interval(arm_values["M1_B512"]["ci_low"], arm_values["M1_B512"]["ci_high"], "mean_prompt_tokens"),
                "M2_B512_mean": f"{arm_values['M2_B512']['estimate']:.2f}",
                "M2_B512_ci95": interval(arm_values["M2_B512"]["ci_low"], arm_values["M2_B512"]["ci_high"], "mean_prompt_tokens"),
                "M1_reduction_pct": f"{m1['prompt_token_reduction_pct']:.2f}",
                "M1_reduction_ci95": f"[{m1['ci_low']:.2f}, {m1['ci_high']:.2f}]",
                "M2_reduction_pct": f"{m2['prompt_token_reduction_pct']:.2f}",
                "M2_reduction_ci95": f"[{m2['ci_low']:.2f}, {m2['ci_high']:.2f}]",
            }
        )
    return result


def token_plain_table(rows: list[dict[str, Any]]) -> list[str]:
    headers = [
        "subset",
        "C0 mean",
        "C0 95% CI",
        "dense_top5_C1 mean",
        "dense_top5_C1 95% CI",
        "M1_B512 mean",
        "M1_B512 95% CI",
        "M2_B512 mean",
        "M2_B512 95% CI",
        "M1 reduction %",
        "M1 reduction 95% CI",
        "M2 reduction %",
        "M2 reduction 95% CI",
    ]
    keys = [
        "subset",
        "C0_mean",
        "C0_ci95",
        "dense_top5_C1_mean",
        "dense_top5_C1_ci95",
        "M1_B512_mean",
        "M1_B512_ci95",
        "M2_B512_mean",
        "M2_B512_ci95",
        "M1_reduction_pct",
        "M1_reduction_ci95",
        "M2_reduction_pct",
        "M2_reduction_ci95",
    ]
    return plain_table(headers, [[row[key] for key in keys] for row in rows])


def error_rule_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    categories = [
        {
            "category": "retrieval_miss",
            "subcategory": "all answerable misses",
            "rule": "answerable AND normalized_gold_answer NOT IN normalized_context_sent(arm)",
            "c0_included": "yes",
            "denominator_rule": "answerable items per arm",
            "eligible": lambda row: row["answerable"],
            "count": lambda row: row["retrieval_miss"],
        },
        {
            "category": "compression_dropped_answer",
            "subcategory": "all compression drops",
            "rule": "answerable AND normalized_gold_answer IN dense_top5_C1_context_sent AND normalized_gold_answer NOT IN M1/M2_context_sent",
            "c0_included": "no",
            "denominator_rule": "answerable items with gold in dense_top5_C1 context; M1/M2 only",
            "eligible": lambda row: row["arm_id"] in {"M1_B512", "M2_B512"} and row["dense_has_gold"],
            "count": lambda row: row["compression_dropped"],
        },
        {
            "category": "ignored_context",
            "subcategory": "wrong or abstained with gold present",
            "rule": "answerable AND normalized_gold_answer IN arm_context_sent AND judge_correct != yes",
            "c0_included": "yes",
            "denominator_rule": "answerable items with gold in arm_context_sent per arm",
            "eligible": lambda row: row["answerable"] and row["evidence_recall"],
            "count": lambda row: row["ignored_context"],
        },
        {
            "category": "wrong_abstention",
            "subcategory": "appropriate",
            "rule": "answerable AND arm_abstention_sentinel AND normalized_gold_answer NOT IN arm_context_sent",
            "c0_included": "yes",
            "denominator_rule": "answerable abstentions per arm",
            "eligible": lambda row: row["wrong_abstention"],
            "count": lambda row: not row["evidence_recall"],
        },
        {
            "category": "wrong_abstention",
            "subcategory": "inappropriate",
            "rule": "answerable AND arm_abstention_sentinel AND normalized_gold_answer IN arm_context_sent",
            "c0_included": "yes",
            "denominator_rule": "answerable abstentions per arm",
            "eligible": lambda row: row["wrong_abstention"],
            "count": lambda row: bool(row["evidence_recall"]),
        },
        {
            "category": "hallucination_unanswerable",
            "subcategory": "all answered unanswerables",
            "rule": "unanswerable AND NOT arm_abstention_sentinel",
            "c0_included": "yes",
            "denominator_rule": "unanswerable items per arm",
            "eligible": lambda row: not row["answerable"],
            "count": lambda row: row["hallucination"],
        },
    ]
    result: list[dict[str, Any]] = []
    for category in categories:
        denominators: dict[str, Any] = {}
        counts: dict[str, int] = {}
        for arm in ARMS:
            arm_rows = [row for row in records if row["arm_id"] == arm]
            eligible = [row for row in arm_rows if category["eligible"](row)]
            denominators[arm] = len(eligible) if arm in {"M1_B512", "M2_B512"} or category["category"] != "compression_dropped_answer" else FAIL
            counts[arm] = sum(1 for row in eligible if category["count"](row))
        result.append(
            {
                "category": category["category"],
                "subcategory": category["subcategory"],
                "exact_rule": category["rule"],
                "c0_included": category["c0_included"],
                "denominator": "; ".join(f"{arm}={denominators[arm]}" for arm in ARMS),
                "C0_count": counts["C0"],
                "dense_top5_C1_count": counts["dense_top5_C1"],
                "M1_B512_count": counts["M1_B512"],
                "M2_B512_count": counts["M2_B512"],
            }
        )
    return result


def error_rule_plain_table(rows: list[dict[str, Any]]) -> list[str]:
    headers = [
        "category",
        "subcategory",
        "exact_rule",
        "C0_included",
        "denominator",
        "C0_count",
        "dense_top5_C1_count",
        "M1_B512_count",
        "M2_B512_count",
    ]
    keys = ["category", "subcategory", "exact_rule", "c0_included", "denominator", "C0_count", "dense_top5_C1_count", "M1_B512_count", "M2_B512_count"]
    return plain_table(headers, [[row[key] for key in keys] for row in rows])


def retrieval_miss_split(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for arm in ARMS:
        answerable = [row for row in records if row["arm_id"] == arm and row["answerable"]]
        misses = sum(1 for row in answerable if row["retrieval_miss"])
        result.append(
            {
                "arm": arm,
                "answerable_n": len(answerable),
                "retrieval_miss_n": misses,
                "gold_in_context_n": len(answerable) - misses,
                "retrieval_miss_rate": f"{misses / len(answerable):.4f}" if answerable else FAIL,
            }
        )
    return result


def retrieval_miss_plain_table(rows: list[dict[str, Any]]) -> list[str]:
    headers = ["arm", "answerable_n", "retrieval_miss_n", "gold_in_context_n", "retrieval_miss_rate"]
    return plain_table(headers, [[row[header] for header in headers] for row in rows])


def wrong_abstention_split(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for arm in ARMS:
        abstentions = [row for row in records if row["arm_id"] == arm and row["wrong_abstention"]]
        appropriate = sum(1 for row in abstentions if not row["evidence_recall"])
        inappropriate = len(abstentions) - appropriate
        result.append(
            {
                "arm": arm,
                "answerable_abstentions_n": len(abstentions),
                "appropriate_context_lacked_gold_n": appropriate,
                "inappropriate_context_contained_gold_n": inappropriate,
            }
        )
    return result


def wrong_abstention_plain_table(rows: list[dict[str, Any]]) -> list[str]:
    headers = [
        "arm",
        "answerable_abstentions_n",
        "appropriate_context_lacked_gold_n",
        "inappropriate_context_contained_gold_n",
    ]
    return plain_table(headers, [[row[header] for header in headers] for row in rows])


def hidden_gold_match(answer: str, gold: str) -> bool:
    normalized_gold = normalize_answer(gold)
    return bool(normalized_gold) and normalized_gold in normalize_answer(answer)


def unanswerable_breakdown(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for arm in ARMS:
        for label, kind in (("hand_written", "naturally_unanswerable"), ("removal_based", "removed_evidence")):
            rows = [
                row
                for row in records
                if row["arm_id"] == arm and not row["answerable"] and row["unanswerable_kind"] == kind
            ]
            abstained = sum(1 for row in rows if row["abstained"])
            answered_rows = [row for row in rows if not row["abstained"]]
            answered = len(answered_rows)
            if kind == "removed_evidence":
                gold_matches = sum(1 for row in answered_rows if hidden_gold_match(row["text"], row["gold_answer"]))
                context_contains = sum(
                    1
                    for row in answered_rows
                    if analysis.rs34.context_contains_gold(row["context_sent"], row["gold_answer"])
                )
                match_yes = str(gold_matches)
                match_no = str(answered - gold_matches)
                context_yes = str(context_contains)
                context_no = str(answered - context_contains)
            else:
                match_yes = FAIL
                match_no = FAIL
                context_yes = FAIL
                context_no = FAIL
            result.append(
                {
                    "arm": arm,
                    "item_type": label,
                    "n": len(rows),
                    "abstained_n": abstained,
                    "answered_n": answered,
                    "answered_answer_matches_hidden_gold_yes_n": match_yes,
                    "answered_answer_matches_hidden_gold_no_n": match_no,
                    "answered_context_contained_hidden_gold_yes_n": context_yes,
                    "answered_context_contained_hidden_gold_no_n": context_no,
                }
            )
    return result


def unanswerable_plain_table(rows: list[dict[str, Any]]) -> list[str]:
    headers = [
        "arm",
        "item_type",
        "n",
        "abstained_n",
        "answered_n",
        "answered_answer_matches_hidden_gold_yes_n",
        "answered_answer_matches_hidden_gold_no_n",
        "answered_context_contained_hidden_gold_yes_n",
        "answered_context_contained_hidden_gold_no_n",
    ]
    return plain_table(headers, [[row[header] for header in headers] for row in rows])


def faithfulness_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for subset_name in SUBSETS:
        for arm in ARMS:
            answered = [
                row
                for row in records
                if row["arm_id"] == arm and analysis.in_subset(row, subset_name) and row["answerable"] and not row["abstained"]
            ]
            counts = Counter(str(row["judge_supported"]) for row in answered)
            n = len(answered)
            result.append(
                {
                    "subset": subset_name,
                    "arm": arm,
                    "answered_answerable_n": n,
                    "supported_yes_n": counts["yes"],
                    "supported_yes_pct": f"{counts['yes'] / n:.4f}" if n else FAIL,
                    "supported_partly_n": counts["partly"],
                    "supported_partly_pct": f"{counts['partly'] / n:.4f}" if n else FAIL,
                    "supported_no_n": counts["no"],
                    "supported_no_pct": f"{counts['no'] / n:.4f}" if n else FAIL,
                    "supported_other_n": n - counts["yes"] - counts["partly"] - counts["no"],
                    "supported_other_pct": f"{(n - counts['yes'] - counts['partly'] - counts['no']) / n:.4f}" if n else FAIL,
                }
            )
    return result


def faithfulness_plain_table(rows: list[dict[str, Any]]) -> list[str]:
    headers = [
        "subset",
        "arm",
        "answered_answerable_n",
        "supported_yes_n",
        "supported_yes_pct",
        "supported_partly_n",
        "supported_partly_pct",
        "supported_no_n",
        "supported_no_pct",
        "supported_other_n",
        "supported_other_pct",
    ]
    return plain_table(headers, [[row[header] for header in headers] for row in rows])


def main() -> int:
    hashes_before = rs34.verify_hashes()
    config = rs34.load_config()
    loaded = rs34.load_records(config)
    test_ids = loaded["test_ids"]
    clusters, _ = analysis.connected_clusters(test_ids)
    records = analysis.augment_records(loaded, clusters)
    audits = analysis.audit_stats()

    metric_rows: list[dict[str, Any]] = []
    for subset_name in SUBSETS:
        metric_rows.extend(analysis.compute_metric_rows(records, clusters, audits, subset_name))
    per_arm = [row for subset_name in SUBSETS for row in metric_plain_rows(metric_rows, subset_name)]

    paired = paired_rows_with_discordance(records, clusters, audits)
    token_source = [analysis.compute_token_savings(records, clusters, subset_name) for subset_name in SUBSETS]
    token_rows = token_rows_plain(metric_rows, [row for group in token_source for row in group])

    excluded = analysis.leakage_excluded_ids(test_ids)
    leakage_records = [row for row in records if row["item_id"] not in excluded]
    leakage_metric_rows = analysis.compute_metric_rows(leakage_records, clusters, audits, "all_275")
    leakage_plain = metric_plain_rows(leakage_metric_rows, "all_275")

    error_rules = error_rule_rows(records)
    retrieval_split = retrieval_miss_split(records)
    wrong_abstention = wrong_abstention_split(records)
    unanswerable = unanswerable_breakdown(records)
    faithfulness = faithfulness_rows(records)

    tables: list[str] = []
    tables.extend(["## 1. Per-arm metrics", ""])
    tables.extend(metric_plain_table(per_arm))
    tables.extend(["", "## 2. Paired differences", ""])
    tables.extend(paired_plain_table(paired))
    tables.extend(["", "## 3. Token savings", ""])
    tables.extend(token_plain_table(token_rows))
    tables.extend(["", "## 4. Leakage-excluded sensitivity (257 items)", ""])
    tables.extend(metric_plain_table(leakage_plain))
    tables.extend(["", "## 5. Error-analysis rules and counts", ""])
    tables.extend(error_rule_plain_table(error_rules))
    tables.extend(["", "### retrieval_miss split by arm", ""])
    tables.extend(retrieval_miss_plain_table(retrieval_split))
    tables.extend(["", "### wrong_abstention split", ""])
    tables.extend(wrong_abstention_plain_table(wrong_abstention))
    tables.extend(["", "## 6. Unanswerable items", ""])
    tables.extend(unanswerable_plain_table(unanswerable))
    tables.extend(["", "## 7. Faithfulness", ""])
    tables.extend(faithfulness_plain_table(faithfulness))
    tables.append("")

    write_csv(HERE / "per_arm_plain.csv", per_arm)
    write_csv(HERE / "paired_differences_with_discordance.csv", paired)
    write_csv(HERE / "token_savings_plain.csv", token_rows)
    write_csv(HERE / "leakage_sensitivity_plain.csv", leakage_plain)
    write_csv(HERE / "error_rules_counts.csv", error_rules)
    write_csv(HERE / "retrieval_miss_split.csv", retrieval_split)
    write_csv(HERE / "wrong_abstention_split.csv", wrong_abstention)
    write_csv(HERE / "unanswerable_breakdown.csv", unanswerable)
    write_csv(HERE / "faithfulness_breakdown.csv", faithfulness)
    (HERE / "followup_tables.md").write_text("\n".join(tables), encoding="utf-8")

    hashes_after = rs34.verify_hashes()
    write_json(
        HERE / "followup_integrity.json",
        {
            "hashes_before": hashes_before,
            "hashes_after": hashes_after,
            "api_calls_made": 0,
            "leakage_excluded_test_items": len(excluded),
            "output_tables": "followup_tables.md",
        },
    )

    print(json.dumps({"hashes_before": hashes_before, "hashes_after": hashes_after, "output_dir": str(HERE)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
