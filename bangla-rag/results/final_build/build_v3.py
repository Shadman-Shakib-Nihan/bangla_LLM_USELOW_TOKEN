from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "results/final_build"
DATA = ROOT / "data"
SPLITS = DATA / "splits_v3"
SEED = 20261112
PILOT_TOTAL = 20
PILOT_ANSWERABLE = 12
PILOT_UNANSWERABLE = 8
DEV_FRACTION = 0.25

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(BUILD))

from clean_custom_drafts import answer_type  # noqa: E402
from validator import (  # noqa: E402
    has_explicit_year,
    normalize_decision,
    rate_record,
    read_csv,
    report_as_dict,
    validate_sheet,
    wilson,
    write_csv,
)

SOURCE_SHEETS = {
    "removal": ROOT / "results/human_review/removal_review.csv",
    "answerable": ROOT / "results/human_review/answerable_review.csv",
    "unanswerable": ROOT / "results/human_review/handwritten_unanswerable_review.csv",
}
CLEAN_REMAINDER = ROOT / "results/human_review/removal_review_clean_remainder.csv"
DATASET_SOURCE = DATA / "custom_final.csv"
FROZEN = DATA / "custom_final_v3.csv"
MANIFEST = BUILD / "manifest.json"
PENDING_FIX = BUILD / "pending_fix.csv"
AUDIT_VS_HUMAN_CSV = BUILD / "audit_vs_human.csv"
AUDIT_VS_HUMAN_JSON = BUILD / "audit_vs_human.json"
STATS_JSON = BUILD / "dataset_stats.json"
SPLIT_MANIFEST = SPLITS / "manifest.json"

UNANSWERABLE_TYPE = {
    "answerable": "answerable",
    "naturally_unanswerable": "hand_written_naturally_unanswerable",
    "removed_evidence": "removed_evidence",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def largest_remainder(total: int, weights: dict[Any, int]) -> dict[Any, int]:
    keys = sorted(weights, key=str)
    allocation = {key: 0 for key in keys}
    if total <= 0 or not keys or not sum(weights.values()):
        return allocation
    raw = {key: total * weights[key] / sum(weights.values()) for key in keys}
    for key in keys:
        allocation[key] = min(int(raw[key]), weights[key])
    remaining = total - sum(allocation.values())
    while remaining > 0:
        order = sorted(keys, key=lambda key: (-(raw[key] - math.floor(raw[key])), str(key)))
        progressed = False
        for key in order:
            if remaining <= 0:
                break
            if allocation[key] < weights[key]:
                allocation[key] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return allocation


def seeded_sample(ids: list[str], n: int, salt: str) -> list[str]:
    if n <= 0:
        return []
    return sorted(
        ids,
        key=lambda item: hashlib.sha256(
            f"{SEED}:{salt}:{item}".encode("utf-8")
        ).hexdigest(),
    )[:n]


def round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


def audit_group(row: dict[str, str]) -> str:
    flag = (row.get("clean_sample") or "").strip().lower()
    if flag in {"true", "1", "yes"}:
        return "clean_sample"
    return (row.get("audit_status_new") or "").strip().lower()


def build_audit_vs_human(report_rows: list[dict[str, str]], decisions: dict[str, str]) -> dict[str, Any]:
    groups = ("leaked", "ambiguous", "clean_sample")
    total_exclude = sum(value == "exclude" for value in decisions.values())
    total_keep = sum(value == "keep" for value in decisions.values())
    rows: list[dict[str, Any]] = []
    detail: dict[str, Any] = {}
    for group in groups:
        members = [row for row in report_rows if audit_group(row) == group]
        excluded = sum(decisions.get(row["id"]) == "exclude" for row in members)
        kept = sum(decisions.get(row["id"]) == "keep" for row in members)
        record: dict[str, Any] = {
            "audit_group": group,
            "n": len(members),
            "human_exclude": excluded,
            "human_keep": kept,
            "true_positive": excluded,
            "false_positive": kept,
            "false_negative": total_exclude - excluded,
            "true_negative": total_keep - kept,
        }
        if group == "clean_sample":
            record["metric"] = "false_clean_rate"
            record["definition"] = "human excludes labeled clean / all clean_sample items"
            record.update({"metric_" + key: value for key, value in rate_record(excluded, len(members)).items()})
            record["specificity"] = rate_record(kept, len(members))
            record["excluded_labeled_clean_share"] = rate_record(excluded, total_exclude)
        else:
            record["metric"] = "precision"
            record["definition"] = "human excludes within audit-flagged group / all items flagged by group"
            record.update({"metric_" + key: value for key, value in rate_record(excluded, len(members)).items()})
            record["recall"] = rate_record(excluded, total_exclude)
        rows.append(record)
        detail[group] = record
    fields = [
        "audit_group", "n", "human_exclude", "human_keep", "true_positive",
        "false_positive", "false_negative", "true_negative", "metric",
        "definition", "metric_k", "metric_n", "metric_rate",
        "metric_wilson_95_low", "metric_wilson_95_high",
    ]
    write_csv(AUDIT_VS_HUMAN_CSV, fields, rows)
    payload = {
        "truth": "my_decision after normalization (keep vs exclude)",
        "audit_positive_groups": ["leaked", "ambiguous"],
        "audit_negative_group": "clean_sample",
        "total_human_exclude": total_exclude,
        "total_human_keep": total_keep,
        "groups": detail,
    }
    AUDIT_VS_HUMAN_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def compute_stats(rows: list[dict[str, str]], original_columns: list[str]) -> dict[str, Any]:
    category = Counter(row["category"] for row in rows)
    unanswerable_type = Counter(UNANSWERABLE_TYPE[row["category"]] for row in rows)
    review_status = Counter(row["review_status"] for row in rows)
    question_type = Counter(row["question_type"] for row in rows)
    answer_kind = Counter(
        answer_type(
            row["question"],
            row["answer"],
            row["category"] == "answerable",
        )
        for row in rows
    )
    when = sum(row["question_type"] == "when" for row in rows)
    explicit_year = sum(has_explicit_year(row["question"]) for row in rows)
    n = len(rows)
    return {
        "rows": n,
        "columns": original_columns + ["review_status", "my_notes"],
        "category": dict(sorted(category.items())),
        "unanswerable_type": dict(sorted(unanswerable_type.items())),
        "review_status": dict(sorted(review_status.items())),
        "question_type": dict(sorted(question_type.items())),
        "answer_type": dict(sorted(answer_kind.items())),
        "year_question_share": {
            "definition": "question_type == 'when' / rows",
            "n": when,
            "total": n,
            "share": round(when / n, 6) if n else None,
        },
        "explicit_year_share": {
            "definition": "question text contains a 4-digit year / rows",
            "n": explicit_year,
            "total": n,
            "share": round(explicit_year / n, 6) if n else None,
        },
        "category_question_type": {
            f"{category}|{question_type}": count
            for (category, question_type), count in sorted(
                Counter((row["category"], row["question_type"]) for row in rows).items()
            )
        },
    }


def build_splits(rows: list[dict[str, str]]) -> dict[str, Any]:
    by_id = {row["source_record_id"]: row for row in rows}
    strata: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for row in rows:
        key = (
            row["category"],
            UNANSWERABLE_TYPE[row["category"]],
            row["review_status"],
        )
        strata[key].append(row["source_record_id"])

    pilot_pool = {
        key: ids
        for key, ids in strata.items()
        if key[2] == "human_reviewed" and key[1] != "removed_evidence"
    }
    answerable_keys = [key for key in pilot_pool if key[0] == "answerable"]
    unanswerable_keys = [key for key in pilot_pool if key[0] != "answerable"]
    pilot_alloc = largest_remainder(
        PILOT_ANSWERABLE,
        {key: len(pilot_pool[key]) for key in answerable_keys},
    )
    pilot_alloc.update(
        largest_remainder(
            PILOT_UNANSWERABLE,
            {key: len(pilot_pool[key]) for key in unanswerable_keys},
        )
    )
    if sum(pilot_alloc.values()) != PILOT_TOTAL:
        raise RuntimeError("pilot allocation cannot satisfy 12 answerable / 8 unanswerable")
    pilot: list[str] = []
    for key, count in pilot_alloc.items():
        pilot.extend(seeded_sample(pilot_pool[key], count, "pilot"))
    pilot_set = set(pilot)
    if len(pilot_set) != PILOT_TOTAL:
        raise RuntimeError("pilot produced duplicate ids")

    remaining = [row["source_record_id"] for row in rows if row["source_record_id"] not in pilot_set]
    dev_pool = [
        rid for rid in remaining if by_id[rid]["category"] != "removed_evidence"
    ]
    dev_strata: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for rid in dev_pool:
        row = by_id[rid]
        dev_strata[
            (row["category"], UNANSWERABLE_TYPE[row["category"]], row["review_status"])
        ].append(rid)
    dev: list[str] = []
    dev_alloc: dict[str, int] = {}
    for key in sorted(dev_strata, key=str):
        count = min(round_half_up(DEV_FRACTION * len(dev_strata[key])), len(dev_strata[key]))
        dev_alloc["|".join(key)] = count
        dev.extend(seeded_sample(dev_strata[key], count, "dev"))
    dev_set = set(dev)
    test = [rid for rid in remaining if rid not in dev_set]
    test_set = set(test)

    removal_ids = {row["source_record_id"] for row in rows if row["category"] == "removed_evidence"}
    if removal_ids & (pilot_set | dev_set):
        raise RuntimeError("removal items must only be in test")
    if not removal_ids <= test_set:
        raise RuntimeError("removal items missing from test")
    if len(pilot_set) + len(dev_set) + len(test_set) != len(rows):
        raise RuntimeError("split sizes do not add up")
    if pilot_set & dev_set or pilot_set & test_set or dev_set & test_set:
        raise RuntimeError("split overlap detected")
    if pilot_set | dev_set | test_set != set(by_id):
        raise RuntimeError("splits do not cover the frozen dataset")

    pilot_answerable = sum(by_id[rid]["category"] == "answerable" for rid in pilot)
    pilot_unanswerable = len(pilot) - pilot_answerable

    def composition(ids: list[str]) -> dict[str, Any]:
        cats = Counter(by_id[rid]["category"] for rid in ids)
        statuses = Counter(by_id[rid]["review_status"] for rid in ids)
        return {
            "n": len(ids),
            "answerable": cats["answerable"],
            "unanswerable": sum(
                count for category, count in cats.items() if category != "answerable"
            ),
            "by_category": dict(sorted(cats.items())),
            "by_review_status": dict(sorted(statuses.items())),
            "unanswerable_by_type": {
                key: value
                for key, value in sorted(cats.items())
                if key != "answerable"
            },
        }

    splits = {
        "pilot": sorted(pilot),
        "dev": sorted(dev),
        "test": sorted(test),
    }
    for name, ids in splits.items():
        (SPLITS / f"{name}.json").write_text(
            json.dumps(ids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    detail = {
        "seed": SEED,
        "source": str(FROZEN.relative_to(ROOT)),
        "source_sha256": sha256_file(FROZEN),
        "strata_fields": ["category", "unanswerable_type", "review_status"],
        "sizes": {name: len(ids) for name, ids in splits.items()},
        "total": len(rows),
        "pilot_target": {
            "total": PILOT_TOTAL,
            "answerable": PILOT_ANSWERABLE,
            "unanswerable": PILOT_UNANSWERABLE,
            "answerable_observed": pilot_answerable,
            "unanswerable_observed": pilot_unanswerable,
            "human_reviewed_only": True,
        },
        "dev_fraction_target": DEV_FRACTION,
        "dev_share_of_non_pilot": round(len(dev) / (len(rows) - len(pilot)), 6),
        "dev_share_of_eligible_non_pilot": round(len(dev) / len(dev_pool), 6),
        "constraints": {
            "removal_items_test_only": True,
            "removal_items_in_test": len(removal_ids),
            "splits_disjoint": True,
            "split_ids_unique": True,
        },
        "pilot_allocation": {"|".join(key): count for key, count in pilot_alloc.items()},
        "dev_allocation": dev_alloc,
        "composition": {name: composition(ids) for name, ids in splits.items()},
        "low_unanswerable_splits": [
            name for name, ids in splits.items() if composition(ids)["unanswerable"] < 15
        ],
    }
    SPLIT_MANIFEST.write_text(json.dumps(detail, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return detail


def main() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)
    reports = {name: validate_sheet(path, name) for name, path in SOURCE_SHEETS.items()}
    validation = {name: report_as_dict(report) for name, report in reports.items()}
    problems = [name for name, report in reports.items() if not report.ok]
    if problems:
        (BUILD / "validation.json").write_text(
            json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        raise SystemExit(f"validation failed for: {', '.join(problems)}")

    _, remainder_rows = read_csv(CLEAN_REMAINDER)
    remainder_decisions = {
        row["id"]: normalize_decision(row.get("my_decision"), "removal")
        for row in remainder_rows
    }
    remainder_keeps = {rid for rid, value in remainder_decisions.items() if value == "keep"}
    remainder_has_decisions = any(value is not None for value in remainder_decisions.values())

    removal_decisions = reports["removal"].normalized
    answerable_decisions = reports["answerable"].normalized
    unanswerable_decisions = reports["unanswerable"].normalized

    _, removal_rows = read_csv(SOURCE_SHEETS["removal"])
    audit_vs_human = build_audit_vs_human(removal_rows, removal_decisions)

    source_fields, source_rows = read_csv(DATASET_SOURCE)
    reviewed_answerable_ids = set(answerable_decisions)
    output_rows: list[dict[str, Any]] = []
    excluded_by_reason: Counter[str] = Counter()
    included_by_reason: Counter[str] = Counter()
    notes_by_id: dict[str, str] = {}
    for name in ("removal", "answerable", "unanswerable"):
        _, rows = read_csv(SOURCE_SHEETS[name])
        for row in rows:
            notes_by_id[row["id"]] = row.get("my_notes") or ""

    for row in source_rows:
        rid = row["source_record_id"]
        category = row["category"]
        new_row = dict(row)
        if category == "answerable":
            decision = answerable_decisions.get(rid)
            if decision == "keep":
                new_row["review_status"] = "human_reviewed"
                new_row["my_notes"] = notes_by_id.get(rid, "")
                included_by_reason["answerable_human_keep"] += 1
            elif rid not in reviewed_answerable_ids:
                new_row["review_status"] = "unreviewed_population"
                new_row["my_notes"] = ""
                included_by_reason["answerable_unreviewed"] += 1
            else:
                excluded_by_reason[f"answerable_human_{decision}"] += 1
                continue
        elif category == "removed_evidence":
            if removal_decisions.get(rid) == "keep":
                new_row["review_status"] = "human_reviewed"
                new_row["my_notes"] = notes_by_id.get(rid, "")
                included_by_reason["removed_human_keep"] += 1
            elif rid in remainder_keeps:
                new_row["review_status"] = "human_reviewed"
                new_row["my_notes"] = notes_by_id.get(rid, "")
                included_by_reason["removed_clean_remainder_keep"] += 1
            else:
                excluded_by_reason["removed_human_exclude"] += 1
                continue
        else:
            if unanswerable_decisions.get(rid) == "keep":
                new_row["review_status"] = "human_reviewed"
                new_row["my_notes"] = notes_by_id.get(rid, "")
                included_by_reason["handwritten_human_keep"] += 1
            else:
                excluded_by_reason["handwritten_human_reject"] += 1
                continue
        output_rows.append(new_row)

    output_fields = source_fields + ["review_status", "my_notes"]
    write_csv(FROZEN, output_fields, output_rows)
    FROZEN.chmod(0o444)

    _, answerable_sheet_rows = read_csv(SOURCE_SHEETS["answerable"])
    fix_rows = [
        row
        for row in answerable_sheet_rows
        if answerable_decisions.get(row["id"]) == "fix"
    ]
    write_csv(PENDING_FIX, list(answerable_sheet_rows[0].keys()), fix_rows)

    stats = compute_stats(output_rows, source_fields)
    STATS_JSON.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rejection_rate = rate_record(
        sum(value == "reject" for value in answerable_decisions.values()),
        len(answerable_decisions),
        "answerable_sample_rejection_rate",
    )
    manifest = {
        "dataset_filename": str(FROZEN.relative_to(ROOT)),
        "dataset_path": str(FROZEN),
        "sha256": sha256_file(FROZEN),
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "read_only": True,
        "source_files": {
            name: {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256_file(path),
            }
            for name, path in SOURCE_SHEETS.items()
        },
        "dataset_source": {
            "path": str(DATASET_SOURCE.relative_to(ROOT)),
            "sha256": sha256_file(DATASET_SOURCE),
        },
        "clean_remainder": {
            "path": str(CLEAN_REMAINDER.relative_to(ROOT)),
            "rows": len(remainder_rows),
            "has_decisions": remainder_has_decisions,
            "included_keeps": len(remainder_keeps),
            "included": bool(remainder_keeps),
        },
        "normalization_mappings": {
            "removal": {
                "Accept": "keep",
                "Reject": "exclude",
                "case_insensitive": True,
                "trim_whitespace": True,
            },
            "answerable": {
                "keep": "keep",
                "Keep": "keep",
                "fix": "fix",
                "Fix": "fix",
                "reject": "reject",
                "Reject": "reject",
                "case_insensitive": True,
                "trim_whitespace": True,
                "row_24_keep_trailing_space": "keep",
            },
            "unanswerable": {
                "Keep": "keep",
                "Reject": "reject",
                "case_insensitive": True,
                "trim_whitespace": True,
            },
        },
        "included_row_counts": dict(sorted(included_by_reason.items())),
        "included_total": len(output_rows),
        "excluded_row_counts": dict(sorted(excluded_by_reason.items())),
        "excluded_total": sum(excluded_by_reason.values()),
        "source_rows": len(source_rows),
        "review_status_counts": dict(sorted(Counter(row["review_status"] for row in output_rows).items())),
        "category_counts": stats["category"],
        "unanswerable_type_counts": stats["unanswerable_type"],
        "question_type_counts": stats["question_type"],
        "answer_type_counts": stats["answer_type"],
        "year_question_share": stats["year_question_share"],
        "estimated_answerable_error_rate": rejection_rate,
        "validation": validation,
        "audit_vs_human": audit_vs_human,
        "checkpoint": {
            "clean_sample_exclusion_rate": audit_vs_human["groups"]["clean_sample"]["metric_rate"],
            "clean_sample_threshold": 0.10,
            "clean_sample_exceeded": audit_vs_human["groups"]["clean_sample"]["metric_rate"] > 0.10,
            "answerable_rejection_rate": rejection_rate["rate"],
            "answerable_threshold": 0.25,
            "answerable_exceeded": rejection_rate["rate"] > 0.25,
            "user_acknowledged": True,
            "build_proceeded_with_untrusted_clean_label": True,
        },
        "pending_fix": {
            "path": str(PENDING_FIX.relative_to(ROOT)),
            "rows": len(fix_rows),
            "fixes_applied": False,
        },
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    split_detail = build_splits(output_rows)
    (BUILD / "validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "frozen": str(FROZEN),
        "rows": len(output_rows),
        "sha256": manifest["sha256"],
        "splits": split_detail["sizes"],
        "pilot_composition": split_detail["pilot_target"],
        "low_unanswerable_splits": split_detail["low_unanswerable_splits"],
        "pending_fix_rows": len(fix_rows),
        "clean_remainder_included": len(remainder_keeps),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
