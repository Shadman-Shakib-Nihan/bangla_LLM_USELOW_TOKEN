from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "results/final_run"))

import run_stage3_stage4 as rs34

CONFIG_PATH = ROOT / "results/final_plan/final_run_config.json"
BLIND_PATH = ROOT / "results/final_run/stage4_spotcheck_blind.csv"
KEY_PATH = ROOT / "results/final_run/stage4_spotcheck_key.json"
REPORT_JSON_PATH = ROOT / "results/final_run/stage4_report.json"
REPORT_MD_PATH = ROOT / "results/final_run/stage4_report.md"

BOOTSTRAP_SEED = 20261124
BOOTSTRAP_REPLICATES = 10000

FIELDS = {
    "correct": {
        "label": "human_correct vs judge_correct",
        "human": "human_correct",
        "judge": "judge_correct",
        "enum": ("abstained", "no", "partly", "yes"),
    },
    "supported": {
        "label": "human_supported vs judge_supported",
        "human": "human_supported",
        "judge": "judge_supported",
        "enum": ("n/a", "no", "partly", "yes"),
    },
    "abstain_appropriate": {
        "label": "human_abstain_appropriate vs judge_abstain_appropriate",
        "human": "human_abstain_appropriate",
        "judge": "judge_abstain_appropriate",
        "enum": ("n/a", "no", "yes"),
    },
}
ARM_ORDER = ("overall", "C0", "dense_top5_C1", "M1_B512", "M2_B512")
FORBIDDEN_BLIND_FIELDS = {
    "config",
    "arm_id",
    "judge_correct",
    "judge_supported",
    "judge_abstain_appropriate",
    "judge_reason",
    "item_id",
    "qualified_row_id",
    "row_id",
    "stratum",
    "actual_pool",
}


def canonical(value: Any) -> str:
    return str(value or "").strip().lower()


def load_blind(config: dict[str, Any]) -> tuple[list[str], list[dict[str, str]]]:
    with BLIND_PATH.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    required = list(config["spot_check"]["blind_columns"])
    missing = [field for field in required if field not in fields]
    if missing:
        raise SystemExit(json.dumps({"stop": "blind_columns_missing", "fields": missing}, indent=2))
    leaks = sorted(FORBIDDEN_BLIND_FIELDS & set(fields))
    if leaks:
        raise SystemExit(json.dumps({"stop": "blind_columns_leak", "fields": leaks}, indent=2))
    return fields, rows


def validate_labels(rows: list[dict[str, str]]) -> dict[str, Any]:
    validation: dict[str, Any] = {"rows": len(rows), "fields": {}, "human_reason_nonempty": 0}
    for field_name, spec in FIELDS.items():
        values = [canonical(row[spec["human"]]) for row in rows]
        empty = [index + 1 for index, value in enumerate(values) if not value]
        invalid = [
            {"row": index + 1, "value": value}
            for index, value in enumerate(values)
            if value and value not in spec["enum"]
        ]
        if empty or invalid:
            raise SystemExit(
                json.dumps(
                    {"stop": "invalid_human_labels", "field": field_name, "empty": empty, "invalid": invalid},
                    indent=2,
                )
            )
        validation["fields"][field_name] = {
            "enum": list(spec["enum"]),
            "counts": dict(Counter(values)),
            "valid": True,
        }
    validation["human_reason_nonempty"] = sum(1 for row in rows if canonical(row["human_reason"]))
    if validation["human_reason_nonempty"] != len(rows):
        raise SystemExit(json.dumps({"stop": "empty_human_reason", "rows": len(rows) - validation["human_reason_nonempty"]}, indent=2))
    return validation


def load_key_and_join(
    config: dict[str, Any],
    blind_rows: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    key_payload = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    key_rows = key_payload["rows"]
    if len(key_rows) != config["spot_check"]["n"] or len(blind_rows) != config["spot_check"]["n"]:
        raise SystemExit(
            json.dumps(
                {
                    "stop": "wrong_row_count",
                    "key_rows": len(key_rows),
                    "blind_rows": len(blind_rows),
                    "expected": config["spot_check"]["n"],
                },
                indent=2,
            )
        )
    key_by_sample = {row["sample_id"]: row for row in key_rows}
    blind_by_sample = {row["sample_id"]: row for row in blind_rows}
    if set(key_by_sample) != set(blind_by_sample):
        raise SystemExit(
            json.dumps(
                {
                    "stop": "sample_id_mismatch",
                    "missing": sorted(set(blind_by_sample) - set(key_by_sample)),
                    "extra": sorted(set(key_by_sample) - set(blind_by_sample)),
                },
                indent=2,
            )
        )

    loaded = rs34.load_records(config)
    frozen = {(record["arm_id"], record["item_id"]): record for record in loaded["records"]}
    joined = []
    mismatches = []
    for sample_id in sorted(key_by_sample):
        key_row = key_by_sample[sample_id]
        blind_row = blind_by_sample[sample_id]
        record_key = (key_row["arm_id"], key_row["item_id"])
        if record_key not in frozen:
            raise SystemExit(json.dumps({"stop": "frozen_record_missing", "sample_id": sample_id, "key": record_key}, indent=2))
        frozen_row = frozen[record_key]
        payload_pairs = {
            "question": blind_row["question"] == frozen_row["question"],
            "gold_answer": blind_row["gold_answer"] == frozen_row["gold_answer"],
            "context_sent": blind_row["context_sent"] == frozen_row["context_sent"],
            "model_answer": blind_row["model_answer"] == frozen_row["text"],
            "category": blind_row["category"] == frozen_row["category"],
            "arm_id": key_row["arm_id"] == frozen_row["arm_id"],
            "config": canonical(key_row["config"]) == canonical(key_row["arm_id"]),
        }
        judge_pairs = {
            "judge_correct": canonical(key_row["judge_correct"]) == canonical(frozen_row["judge_correct"]),
            "judge_supported": canonical(key_row["judge_supported"]) == canonical(frozen_row["judge_supported"]),
            "judge_abstain_appropriate": canonical(key_row["judge_abstain_appropriate"])
            == canonical(frozen_row["judge_abstain_appropriate"]),
            "judge_reason": key_row["judge_reason"] == frozen_row["judge_reason"],
        }
        if not all(payload_pairs.values()) or not all(judge_pairs.values()):
            mismatches.append(
                {
                    "sample_id": sample_id,
                    "payload": payload_pairs,
                    "judge": judge_pairs,
                }
            )
        joined.append(
            {
                "sample_id": sample_id,
                "item_id": key_row["item_id"],
                "qualified_row_id": key_row["qualified_row_id"],
                "arm_id": key_row["arm_id"],
                "config": key_row["config"],
                "category": blind_row["category"],
                "stratum": key_row["stratum"],
                "actual_pool": key_row["actual_pool"],
                "question": blind_row["question"],
                "gold_answer": blind_row["gold_answer"],
                "context_sent": blind_row["context_sent"],
                "model_answer": blind_row["model_answer"],
                "human_correct": canonical(blind_row["human_correct"]),
                "human_supported": canonical(blind_row["human_supported"]),
                "human_abstain_appropriate": canonical(blind_row["human_abstain_appropriate"]),
                "human_reason": blind_row["human_reason"],
                "human_note": blind_row["human_note"],
                "judge_correct": canonical(frozen_row["judge_correct"]),
                "judge_supported": canonical(frozen_row["judge_supported"]),
                "judge_abstain_appropriate": canonical(frozen_row["judge_abstain_appropriate"]),
                "judge_reason": frozen_row["judge_reason"],
            }
        )
    if mismatches:
        raise SystemExit(json.dumps({"stop": "frozen_join_mismatch", "mismatches": mismatches[:10]}, indent=2))
    checks = {
        "key_rows": len(key_rows),
        "blind_rows": len(blind_rows),
        "sample_ids_match": True,
        "frozen_payload_matches": len(joined),
        "frozen_judge_matches": len(joined),
        "mismatches": 0,
        "stage0_nonactive_archived_rows": loaded["checks"]["stage0_nonactive_archived_rows"],
        "generation_rows": loaded["checks"]["generation_rows"],
        "judge_rows": loaded["checks"]["judge_rows"],
    }
    return joined, checks


def cohen_kappa(human: list[str], judge: list[str]) -> float | None:
    n = len(human)
    if n == 0:
        return None
    categories = sorted(set(human) | set(judge))
    observed = sum(left == right for left, right in zip(human, judge)) / n
    human_marginals = {category: human.count(category) / n for category in categories}
    judge_marginals = {category: judge.count(category) / n for category in categories}
    expected = sum(human_marginals[category] * judge_marginals[category] for category in categories)
    if expected >= 1 - 1e-12:
        return None
    return (observed - expected) / (1 - expected)


def bootstrap_kappa_ci(
    human: list[str],
    judge: list[str],
    rng: np.random.Generator,
) -> tuple[float, float] | None:
    n = len(human)
    indices = rng.integers(0, n, size=(BOOTSTRAP_REPLICATES, n))
    values = []
    for sample in indices:
        value = cohen_kappa([human[index] for index in sample], [judge[index] for index in sample])
        if value is not None:
            values.append(value)
    if len(values) < BOOTSTRAP_REPLICATES // 2:
        return None
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def confusion_matrix(human: list[str], judge: list[str]) -> dict[str, dict[str, int]]:
    categories = sorted(set(human) | set(judge))
    return {
        left: {right: sum(h == left and j == right for h, j in zip(human, judge)) for right in categories}
        for left in categories
    }


def agreement_metrics(rows: list[dict[str, Any]], field_name: str, rng: np.random.Generator) -> dict[str, Any]:
    spec = FIELDS[field_name]
    human = [row[spec["human"]] for row in rows]
    judge = [row[spec["judge"]] for row in rows]
    matches = [left == right for left, right in zip(human, judge)]
    n = len(rows)
    observed = sum(matches) / n
    kappa = cohen_kappa(human, judge)
    return {
        "n": n,
        "raw_agreement": observed,
        "agreement_wilson95": rs34.wilson_interval(int(round(sum(matches))), n),
        "kappa": kappa,
        "kappa_bootstrap95": bootstrap_kappa_ci(human, judge, rng) if kappa is not None else None,
        "confusion": confusion_matrix(human, judge),
    }


def build_report(
    joined: list[dict[str, Any]],
    validation: dict[str, Any],
    join_checks: dict[str, Any],
    hashes_before: int,
    hashes_after: int,
    blind_fields: list[str],
) -> dict[str, Any]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    groups = {"overall": joined}
    for arm in ARM_ORDER[1:]:
        groups[arm] = [row for row in joined if row["arm_id"] == arm]

    agreement = {}
    for group_name, rows in groups.items():
        agreement[group_name] = {
            "n": len(rows),
            "metrics": {field_name: agreement_metrics(rows, field_name, rng) for field_name in FIELDS},
        }

    disagreements = []
    for row in joined:
        flags = {}
        for field_name, spec in FIELDS.items():
            flags[field_name] = row[spec["human"]] != row[spec["judge"]]
        if any(flags.values()):
            disagreements.append(
                {
                    "sample_id": row["sample_id"],
                    "item_id": row["item_id"],
                    "arm_id": row["arm_id"],
                    "category": row["category"],
                    "stratum": row["stratum"],
                    "disagreement_fields": [field for field, flagged in flags.items() if flagged],
                    "human_labels": {
                        "correct": row["human_correct"],
                        "supported": row["human_supported"],
                        "abstain_appropriate": row["human_abstain_appropriate"],
                    },
                    "judge_labels": {
                        "correct": row["judge_correct"],
                        "supported": row["judge_supported"],
                        "abstain_appropriate": row["judge_abstain_appropriate"],
                    },
                    "human_reason": row["human_reason"],
                    "human_note": row["human_note"],
                }
            )

    reason_counts = Counter(row["human_reason"] for row in joined)
    disagreement_reason_counts = Counter(row["human_reason"] for row in disagreements)
    return {
        "status": "stage4_complete",
        "offline": True,
        "api_calls_made": 0,
        "billing_changed": False,
        "api_key_printed_or_logged": False,
        "protected_hashes_before": hashes_before,
        "protected_hashes_after": hashes_after,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "methods": {
            "raw_agreement": "exact label equality; Wilson score 95% interval",
            "kappa": "Cohen's kappa over frozen enum labels; item bootstrap percentile 95% interval",
            "joining": "sample_id joins blind sheet to private key; arm_id:item_id joins key to frozen generation/judge records",
            "degenerate_kappa": "reported as null when both marginals collapse to a single category",
        },
        "enums": {field_name: list(spec["enum"]) for field_name, spec in FIELDS.items()},
        "validation": validation,
        "join_checks": join_checks,
        "blind_columns": blind_fields,
        "arm_counts": dict(Counter(row["arm_id"] for row in joined)),
        "agreement": agreement,
        "human_reason_distribution": [
            {"reason": reason, "count": count} for reason, count in sorted(reason_counts.items(), key=lambda item: (-item[1], item[0]))
        ],
        "disagreement_summary": {
            "rows_with_any_disagreement": len(disagreements),
            "by_field": {
                field_name: sum(1 for row in joined if row[FIELDS[field_name]["human"]] != row[FIELDS[field_name]["judge"]])
                for field_name in FIELDS
            },
            "by_arm": dict(Counter(row["arm_id"] for row in disagreements)),
            "by_category": dict(Counter(row["category"] for row in disagreements)),
            "reason_distribution": [
                {"reason": reason, "count": count}
                for reason, count in sorted(disagreement_reason_counts.items(), key=lambda item: (-item[1], item[0]))
            ],
        },
        "disagreements": disagreements,
        "joined_rows": joined,
    }


def fmt_interval(interval: tuple[float, float] | list[float] | None, percent: bool = False) -> str:
    if interval is None:
        return "n/a"
    factor = 100 if percent else 1
    digits = 1 if percent else 4
    return f"[{interval[0] * factor:.{digits}f}, {interval[1] * factor:.{digits}f}]"


def fmt_value(value: float | None, percent: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%" if percent else f"{value:.4f}"


def confusion_table(confusion: dict[str, dict[str, int]]) -> list[str]:
    columns = sorted({right for row in confusion.values() for right in row})
    lines = ["| human \\ judge | " + " | ".join(columns) + " |", "|---|" + "|".join("---:" for _ in columns) + "|"]
    for left in sorted(confusion):
        lines.append(f"| {left} | " + " | ".join(str(confusion[left].get(right, 0)) for right in columns) + " |")
    return lines


def build_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Stage 4 human-vs-judge agreement audit",
        "",
        "- status: `stage4_complete`",
        "- offline: `true`; api_calls_made: `0`",
        "- billing_changed: `false`; api_key_printed_or_logged: `false`",
        f"- protected hashes: `{report['protected_hashes_before']}` verified before and `{report['protected_hashes_after']}` after",
        f"- bootstrap: `{report['bootstrap_replicates']}` item-bootstrap replicates, seed `{report['bootstrap_seed']}`",
        "",
        "## Validation and join checks",
        "",
    ]
    for key, value in report["join_checks"].items():
        lines.append(f"- {key}: `{value}`")
    for key, value in report["validation"]["fields"].items():
        lines.append(f"- {key}_counts: `{value['counts']}`")
    lines.append(f"- human_reason_nonempty: `{report['validation']['human_reason_nonempty']}`")

    lines.extend(["", "## Agreement tables", ""])
    lines.append("| group | field | n | raw agreement | agreement Wilson 95% | kappa | kappa bootstrap 95% |")
    lines.append("|---|---|---:|---:|---|---:|---|")
    for group_name in ARM_ORDER:
        group = report["agreement"][group_name]
        for field_name, metric in group["metrics"].items():
            lines.append(
                f"| {group_name} | {FIELDS[field_name]['label']} | {metric['n']} | "
                f"{fmt_value(metric['raw_agreement'], True)} | {fmt_interval(metric['agreement_wilson95'], True)} | "
                f"{fmt_value(metric['kappa'])} | {fmt_interval(metric['kappa_bootstrap95'])} |"
            )

    lines.extend(["", "## Confusion matrices", ""])
    for group_name in ARM_ORDER:
        lines.append(f"### {group_name}")
        lines.append("")
        for field_name, metric in report["agreement"][group_name]["metrics"].items():
            lines.append(f"#### {FIELDS[field_name]['label']}")
            lines.append("")
            lines.extend(confusion_table(metric["confusion"]))
            lines.append("")

    lines.extend(["## Human-reason distribution", "", "| count | reason |", "|---:|---|"])
    for item in report["human_reason_distribution"]:
        reason = item["reason"].replace("|", "\\|")
        lines.append(f"| {item['count']} | {reason} |")

    summary = report["disagreement_summary"]
    lines.extend(
        [
            "",
            "## Disagreement summary",
            "",
            f"- rows_with_any_disagreement: `{summary['rows_with_any_disagreement']}`",
            f"- by_field: `{summary['by_field']}`",
            f"- by_arm: `{summary['by_arm']}`",
            f"- by_category: `{summary['by_category']}`",
            "",
            "### Disagreement reason distribution",
            "",
            "| count | reason |",
            "|---:|---|",
        ]
    )
    for item in summary["reason_distribution"]:
        reason = item["reason"].replace("|", "\\|")
        lines.append(f"| {item['count']} | {reason} |")

    lines.extend(
        [
            "",
            "### Disagreement rows",
            "",
            "| sample_id | item_id | arm | category | fields | human (correct/supported/abstain) | judge (correct/supported/abstain) | human_note |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for row in report["disagreements"]:
        human = f"{row['human_labels']['correct']} / {row['human_labels']['supported']} / {row['human_labels']['abstain_appropriate']}"
        judge = f"{row['judge_labels']['correct']} / {row['judge_labels']['supported']} / {row['judge_labels']['abstain_appropriate']}"
        note = row["human_note"].replace("|", "\\|") or "(empty)"
        lines.append(
            f"| {row['sample_id']} | {row['item_id']} | {row['arm_id']} | {row['category']} | "
            f"{', '.join(row['disagreement_fields'])} | {human} | {judge} | {note} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    hashes_before = rs34.verify_hashes()
    config = rs34.load_config()
    blind_fields, blind_rows = load_blind(config)
    validation = validate_labels(blind_rows)
    joined, join_checks = load_key_and_join(config, blind_rows)
    report = build_report(joined, validation, join_checks, hashes_before, hashes_before, blind_fields)
    hashes_after = rs34.verify_hashes()
    report["protected_hashes_after"] = hashes_after

    REPORT_JSON_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT_MD_PATH.write_text(build_markdown(report), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "stage4_complete",
                "offline": True,
                "api_calls_made": 0,
                "protected_hashes_before": hashes_before,
                "protected_hashes_after": hashes_after,
                "report_json": str(REPORT_JSON_PATH.relative_to(ROOT)),
                "report_md": str(REPORT_MD_PATH.relative_to(ROOT)),
                "rows": len(joined),
                "rows_with_any_disagreement": report["disagreement_summary"]["rows_with_any_disagreement"],
                "disagreement_by_field": report["disagreement_summary"]["by_field"],
                "disagreement_by_arm": report["disagreement_summary"]["by_arm"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
