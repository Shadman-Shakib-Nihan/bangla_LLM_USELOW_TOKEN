from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = ROOT / "results/judge_validation/model_judge_v1/joined_rows.csv"
DEFAULT_JUDGE = ROOT / "results/judge_validation/model_judge_v1/judge_v3_report.jsonl"
DEFAULT_OUT = ROOT / "results/final_plan"
STRATA = [
    ("C0", 10),
    ("non_C0_judge_supported_answered", 20),
    ("non_C0_abstentions", 20),
    ("non_C0_answered_not_judge_supported", 10),
]
BLIND_FIELDS = [
    "sample_id",
    "question",
    "gold_answer",
    "context_sent",
    "model_answer",
    "category",
    "human_correct",
    "human_supported",
    "human_abstain_appropriate",
    "human_reason",
    "human_note",
]
KEY_FIELDS = [
    "sample_id",
    "stratum",
    "qualified_row_id",
    "row_id",
    "item_id",
    "category",
    "config",
    "judge_correct",
    "judge_supported",
    "judge_abstain_appropriate",
    "judge_reason",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return {row["qualified_row_id"]: row for row in csv.DictReader(fh)}


def read_judge(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def is_abstention(answer: str) -> bool:
    value = answer.strip().lower().replace(" ", "_")
    return value in {"insufficient_evidence", "dont_know", "don't_know"}


def merge_rows(rows: dict[str, dict[str, str]], judge_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged = []
    for record in judge_records:
        qid = record.get("qualified_row_id")
        if qid not in rows:
            continue
        row = dict(rows[qid])
        config = record.get("config") or record.get("arm_id") or row.get("config", "")
        merged.append(
            {
                "qualified_row_id": qid,
                "row_id": row.get("row_id", ""),
                "item_id": row.get("item_id", ""),
                "category": record.get("category") or row.get("category", ""),
                "config": config,
                "question": row.get("question", ""),
                "gold_answer": row.get("gold_answer", ""),
                "context_sent": row.get("context_sent", ""),
                "model_answer": row.get("model_answer", ""),
                "judge_correct": record.get("judge_correct", ""),
                "judge_supported": record.get("judge_supported", ""),
                "judge_abstain_appropriate": record.get("judge_abstain_appropriate", ""),
                "judge_reason": record.get("judge_reason", ""),
                "abstained": is_abstention(row.get("model_answer", "")),
            }
        )
    return merged


def pools(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    result = {name: [] for name, _ in STRATA}
    for row in rows:
        config = row["config"]
        abstained = row["abstained"]
        supported = row["judge_supported"] == "yes"
        if config in {"C0", "c0"}:
            result["C0"].append(row)
        elif abstained:
            result["non_C0_abstentions"].append(row)
        elif supported:
            result["non_C0_judge_supported_answered"].append(row)
        else:
            result["non_C0_answered_not_judge_supported"].append(row)
    for name in result:
        result[name].sort(
            key=lambda row: (
                row["config"],
                row["category"],
                row["item_id"],
                row["row_id"],
                row["qualified_row_id"],
            )
        )
    return result


def choose(pool: list[dict[str, Any]], n: int, rng: random.Random) -> tuple[list[dict[str, Any]], int]:
    if len(pool) >= n:
        return rng.sample(pool, n), 0
    return list(pool), n - len(pool)


def build(args: argparse.Namespace) -> dict[str, Any]:
    rows = read_rows(args.rows_csv)
    judge_records = read_judge(args.judge_jsonl)
    merged = merge_rows(rows, judge_records)
    source_pools = pools(merged)
    rng = random.Random(args.seed)
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    substitutions: list[dict[str, Any]] = []
    target_counts = dict(STRATA)

    for name, target in STRATA:
        available = [row for row in source_pools[name] if row["qualified_row_id"] not in used]
        picked, deficit = choose(available, target, rng)
        for row in picked:
            used.add(row["qualified_row_id"])
            row_with_stratum = dict(row)
            row_with_stratum["stratum"] = name
            selected.append(row_with_stratum)
        if deficit:
            substitutions.append({"from_stratum": name, "missing": deficit})
            for donor_name, _ in STRATA:
                if deficit == 0:
                    break
                donor = [
                    row
                    for row in source_pools[donor_name]
                    if row["qualified_row_id"] not in used
                ]
                more, remaining = choose(donor, deficit, rng)
                for row in more:
                    used.add(row["qualified_row_id"])
                    row_with_stratum = dict(row)
                    row_with_stratum["stratum"] = name
                    selected.append(row_with_stratum)
                deficit = remaining

    if len(selected) != args.n:
        raise SystemExit(
            f"[stop] only {len(selected)} rows available for {args.n}-row spot check"
        )

    rng.shuffle(selected)
    for index, row in enumerate(selected, 1):
        row["sample_id"] = f"SC-{index:04d}"

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / "spot_check_labeling_sheet.csv"
    key_path = out_dir / "spot_check_key.csv"
    design_path = out_dir / "spot_check_design.json"

    with sheet_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=BLIND_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in selected:
            writer.writerow({field: row.get(field, "") for field in BLIND_FIELDS})
    with key_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=KEY_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in selected:
            writer.writerow({field: row.get(field, "") for field in KEY_FIELDS})

    design = {
        "status": args.status,
        "seed": args.seed,
        "n": args.n,
        "target_counts": target_counts,
        "selected_counts": dict(Counter(row["stratum"] for row in selected)),
        "selected_config_counts": dict(Counter(row["config"] for row in selected)),
        "selected_category_counts": dict(Counter(row["category"] for row in selected)),
        "substitutions": substitutions,
        "input_rows_csv": str(args.rows_csv.relative_to(ROOT)),
        "input_judge_jsonl": str(args.judge_jsonl.relative_to(ROOT)),
        "input_sha256": {
            str(args.rows_csv.relative_to(ROOT)): sha256_file(args.rows_csv),
            str(args.judge_jsonl.relative_to(ROOT)): sha256_file(args.judge_jsonl),
        },
        "outputs": {
            "blind_sheet": str(sheet_path.relative_to(ROOT)),
            "hidden_key": str(key_path.relative_to(ROOT)),
        },
        "blind_sheet_fields": BLIND_FIELDS,
        "hidden_key_fields": KEY_FIELDS,
    }
    design_path.write_text(json.dumps(design, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return design


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows-csv", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--judge-jsonl", type=Path, default=DEFAULT_JUDGE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument(
        "--status",
        default="pilot_dry_run_not_final_evidence",
        choices=("pilot_dry_run_not_final_evidence", "final_run_pending_human_labels"),
    )
    design = build(parser.parse_args())
    print(json.dumps({"status": design["status"], "selected_counts": design["selected_counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
