from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SEED = 20261112

INPUTS = [
    {
        "source": "pilot",
        "sheet": ROOT / "bangla-rag/results/phase5_v3/label_sheet.csv",
        "key": ROOT / "bangla-rag/results/phase5_v3/label_key.csv",
        "base": ROOT,
    },
    {
        "source": "dev",
        "sheet": ROOT / "results/judge_validation/judge_label_sheet.csv",
        "key": ROOT / "results/judge_validation/judge_label_key.csv",
        "base": ROOT,
    },
]

SHEET_REQUIRED = {
    "row_id", "question", "gold_answer", "unanswerable_type", "context_sent",
    "model_answer", "human_correct", "human_supported", "abstain_appropriate",
    "notes",
}
ALLOWED = {
    "unanswerable_type": {"answerable", "hand_written_naturally_unanswerable", "removed_evidence"},
    "human_correct": {"yes", "partly", "no", "abstained"},
    "human_supported": {"yes", "partly", "no", "n/a"},
    "abstain_appropriate": {"yes", "no", "n/a"},
    "config": {"C0", "C1", "C2", "C3"},
    "answer_correct": {"True", "False", ""},
    "abstained": {"True", "False"},
}
CATEGORY_BY_TYPE = {
    "answerable": "answerable",
    "hand_written_naturally_unanswerable": "naturally_unanswerable",
    "removed_evidence": "removed_evidence",
}
GOLD_TYPO_ITEM = "cd_0058"


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    return fields, rows


def sha256_json(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def validate() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    problems: list[str] = []
    joined: list[dict[str, Any]] = []
    per_source: dict[str, Any] = {}

    for spec in INPUTS:
        sheet_path: Path = spec["sheet"]
        key_path: Path = spec["key"]
        source = spec["source"]
        sheet_fields, sheet_rows = read_csv(sheet_path)
        key_fields, key_rows = read_csv(key_path)
        missing_sheet = sorted(SHEET_REQUIRED - set(sheet_fields))
        if missing_sheet:
            problems.append(f"{source}: sheet missing columns {missing_sheet}")
        if "row_id" not in key_fields or "item_id" not in key_fields or "config" not in key_fields:
            problems.append(f"{source}: key missing required row_id/item_id/config")

        key_by_row: dict[str, dict[str, str]] = {}
        for row in key_rows:
            rid = row.get("row_id", "").strip()
            if not rid:
                problems.append(f"{source}: key has blank row_id")
                continue
            if rid in key_by_row:
                problems.append(f"{source}: duplicate key row_id {rid}")
                continue
            key_by_row[rid] = row

        sheet_ids = [r.get("row_id", "").strip() for r in sheet_rows]
        if any(not x for x in sheet_ids):
            problems.append(f"{source}: sheet has blank row_id")
        if len(sheet_ids) != len(set(sheet_ids)):
            problems.append(f"{source}: duplicate sheet row_id")
        if set(sheet_ids) != set(key_by_row):
            problems.append(
                f"{source}: sheet/key row_id mismatch "
                f"(sheet-only={sorted(set(sheet_ids) - set(key_by_row))}, "
                f"key-only={sorted(set(key_by_row) - set(sheet_ids))})"
            )

        label_counts: dict[str, Counter[str]] = {
            col: Counter() for col in (
                "unanswerable_type", "human_correct", "human_supported", "abstain_appropriate"
            )
        }
        for row in sheet_rows:
            rid = row.get("row_id", "").strip()
            row_problems: list[str] = []
            for col in ("row_id", "question", "gold_answer", "unanswerable_type",
                        "context_sent", "model_answer", "human_correct",
                        "human_supported", "abstain_appropriate"):
                if col == "gold_answer" and row.get("unanswerable_type") != "answerable":
                    if row.get(col, "").strip():
                        row_problems.append(f"{col} must be blank for non-answerable")
                    continue
                if not row.get(col, "").strip():
                    row_problems.append(f"blank {col}")

            for col, allowed in ALLOWED.items():
                if col in row and col in ("unanswerable_type", "human_correct",
                                          "human_supported", "abstain_appropriate"):
                    value = row[col].strip()
                    if value not in allowed:
                        row_problems.append(f"invalid {col}={value!r}")
                    else:
                        label_counts[col][value] += 1

            matches = row.get("matches_hidden_gold", "").strip()
            if matches and matches not in {"yes", "no"}:
                row_problems.append(f"invalid matches_hidden_gold={matches!r}")

            key = key_by_row.get(rid, {})
            config = key.get("config", "").strip()
            if config not in ALLOWED["config"]:
                row_problems.append(f"invalid config={config!r}")
            item_id = key.get("item_id", "").strip()
            if not item_id:
                row_problems.append("blank item_id")
            expected_category = CATEGORY_BY_TYPE.get(row.get("unanswerable_type", "").strip())
            if "category" in key_fields:
                category = key.get("category", "").strip()
                if category not in CATEGORY_BY_TYPE.values():
                    row_problems.append(f"invalid category={category!r}")
                elif category != expected_category:
                    row_problems.append(f"category mismatch: key={category}, sheet={expected_category}")
            else:
                category = expected_category
            if "answer_correct" in key_fields:
                answer_correct = key.get("answer_correct", "").strip()
                if answer_correct not in ALLOWED["answer_correct"]:
                    row_problems.append(f"invalid answer_correct={answer_correct!r}")
                elif category == "answerable" and answer_correct == "":
                    row_problems.append("answerable row has blank answer_correct")
                elif category != "answerable" and answer_correct != "":
                    row_problems.append("non-answerable row has nonblank answer_correct")
            else:
                answer_correct = ""
            if "abstained" in key_fields:
                abstained_raw = key.get("abstained", "").strip()
                if abstained_raw not in ALLOWED["abstained"]:
                    row_problems.append(f"invalid abstained={abstained_raw!r}")
                abstained = abstained_raw == "True"
            else:
                abstained = None

            if row_problems:
                problems.extend(f"{source}:{rid}: {p}" for p in row_problems)

            joined.append({
                "source": source,
                "row_id": rid,
                "qualified_row_id": f"{source}:{rid}",
                "item_id": item_id,
                "config": config,
                "category": category,
                "question": row.get("question", "").strip(),
                "gold_answer": row.get("gold_answer", "").strip(),
                "unanswerable_type": row.get("unanswerable_type", "").strip(),
                "context_sent": row.get("context_sent", "").strip(),
                "model_answer": row.get("model_answer", "").strip(),
                "human_correct": row.get("human_correct", "").strip(),
                "human_supported": row.get("human_supported", "").strip(),
                "abstain_appropriate": row.get("abstain_appropriate", "").strip(),
                "notes": row.get("notes", "").strip(),
                "answer_correct": answer_correct,
                "abstained": abstained,
                "gold_typo": item_id == GOLD_TYPO_ITEM,
            })

        per_source[source] = {
            "sheet": str(sheet_path.relative_to(ROOT)),
            "key": str(key_path.relative_to(ROOT)),
            "sheet_sha256": sha256_text(sheet_path),
            "key_sha256": sha256_text(key_path),
            "n_rows": len(sheet_rows),
            "n_items": len({r.get("item_id", "").strip() for r in key_rows if r.get("item_id", "").strip()}),
            "label_counts": {k: dict(v) for k, v in label_counts.items()},
        }

    item_categories: dict[str, set[str]] = defaultdict(set)
    for row in joined:
        item_categories[row["item_id"]].add(row["category"])
    multi = {i: sorted(c) for i, c in item_categories.items() if len(c) > 1}
    if multi:
        problems.append(f"items with multiple categories: {multi}")

    pilot_items = {r["item_id"] for r in joined if r["source"] == "pilot"}
    dev_items = {r["item_id"] for r in joined if r["source"] == "dev"}
    overlap = sorted(pilot_items & dev_items)
    if overlap:
        problems.append(f"pilot/dev item overlap: {overlap}")

    report = {
        "status": "pass" if not problems else "fail",
        "seed": SEED,
        "inputs": per_source,
        "n_rows": len(joined),
        "n_items": len(item_categories),
        "category_item_counts": dict(Counter(next(iter(c)) for c in item_categories.values())),
        "gold_typo_item": GOLD_TYPO_ITEM,
        "gold_typo_rows": sum(1 for r in joined if r["gold_typo"]),
        "problems": problems,
    }
    if problems:
        raise ValueError("validation failed:\n" + "\n".join(problems))
    return joined, report


def sha256_text(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    category_by_item: dict[str, str] = {}
    for row in rows:
        by_item[row["item_id"]].append(row)
        category_by_item[row["item_id"]] = row["category"]

    rng = random.Random(SEED)
    tune_items: list[str] = []
    report_items: list[str] = []
    category_detail: dict[str, Any] = {}
    for category in sorted(set(category_by_item.values())):
        items = sorted(i for i, c in category_by_item.items() if c == category)
        rng.shuffle(items)
        n_tune = round(0.40 * len(items))
        tune = sorted(items[:n_tune])
        report = sorted(items[n_tune:])
        tune_items.extend(tune)
        report_items.extend(report)
        category_detail[category] = {
            "n_items": len(items),
            "tune_items": tune,
            "report_items": report,
            "tune_rows": sum(len(by_item[i]) for i in tune),
            "report_rows": sum(len(by_item[i]) for i in report),
        }

    tune_items.sort()
    report_items.sort()
    split_hash = sha256_json({
        "seed": SEED,
        "tune_items": tune_items,
        "report_items": report_items,
    })
    assert not (set(tune_items) & set(report_items))
    assert set(tune_items) | set(report_items) == set(by_item)

    for row in rows:
        row["split"] = "tune" if row["item_id"] in tune_items else "report"

    return {
        "seed": SEED,
        "ratio": {"tune": 0.40, "report": 0.60},
        "split_hash": split_hash,
        "tune_items": tune_items,
        "report_items": report_items,
        "category_detail": category_detail,
        "tune_n_items": len(tune_items),
        "report_n_items": len(report_items),
        "tune_n_rows": sum(1 for r in rows if r["split"] == "tune"),
        "report_n_rows": sum(1 for r in rows if r["split"] == "report"),
    }


def write_outputs(rows: list[dict[str, Any]], validation: dict[str, Any], split: dict[str, Any]) -> None:
    (OUT / "validation_report.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Label validation", "",
        f"Status: **{validation['status']}**", "",
        "| source | rows | items | sheet SHA-256 | key SHA-256 |",
        "|---|---:|---:|---|---|",
    ]
    for source, info in validation["inputs"].items():
        lines.append(
            f"| {source} | {info['n_rows']} | {info['n_items']} | "
            f"`{info['sheet_sha256'][:16]}…` | `{info['key_sha256'][:16]}…` |"
        )
    lines.extend([
        "", f"Total rows: **{validation['n_rows']}**; items: **{validation['n_items']}**.",
        f"Gold-typo item `{validation['gold_typo_item']}`: **{validation['gold_typo_rows']}** rows tagged `gold_typo`.",
        "", "Problems: **none**.", "",
        "# Item split", "",
        f"Seed: **{SEED}**; split SHA-256: `{split['split_hash']}`", "",
        "| category | items | tune items | report items | tune rows | report rows |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for category, info in split["category_detail"].items():
        lines.append(
            f"| {category} | {info['n_items']} | {len(info['tune_items'])} | "
            f"{len(info['report_items'])} | {info['tune_rows']} | {info['report_rows']} |"
        )
    lines.extend([
        "", f"Tune: **{split['tune_n_items']} items / {split['tune_n_rows']} rows**; "
        f"report: **{split['report_n_items']} items / {split['report_n_rows']} rows**.",
        "No item appears in both halves. Row ID collisions across pilot/dev are qualified by source.",
    ])
    (OUT / "validation_and_split.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "split.json").write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    fields = [
        "source", "row_id", "qualified_row_id", "item_id", "config", "category", "split",
        "gold_typo", "question", "gold_answer", "unanswerable_type", "context_sent",
        "model_answer", "human_correct", "human_supported", "abstain_appropriate",
        "notes", "answer_correct", "abstained",
    ]
    with (OUT / "joined_rows.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def main() -> None:
    rows, validation = validate()
    split = make_split(rows)
    write_outputs(rows, validation, split)
    print(json.dumps({
        "status": validation["status"],
        "n_rows": validation["n_rows"],
        "n_items": validation["n_items"],
        "split_hash": split["split_hash"],
        "tune_items": split["tune_n_items"],
        "tune_rows": split["tune_n_rows"],
        "report_items": split["report_n_items"],
        "report_rows": split["report_n_rows"],
        "gold_typo_rows": validation["gold_typo_rows"],
    }, indent=2))


if __name__ == "__main__":
    main()
