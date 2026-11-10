"""Freeze the accepted evaluation set and build seeded stratified splits.

Reads ``results/independent_final_review/combined_final_accepted_with_context.csv``
and writes new artifacts only:

* ``data/custom_final.csv`` (read-only copy)
* ``results/custom_final_manifest.json`` (sha256 + metadata)
* ``data/splits/{pilot,dev,test}.json`` (id lists)
* ``data/splits/manifest.json`` (seed, sizes, stratum counts)

The source file is never modified.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_ROOT / "results/independent_final_review/combined_final_accepted_with_context.csv"
FROZEN = PROJECT_ROOT / "data/custom_final.csv"
MANIFEST = PROJECT_ROOT / "results/custom_final_manifest.json"
SPLIT_DIR = PROJECT_ROOT / "data/splits"
SPLIT_MANIFEST = SPLIT_DIR / "manifest.json"

SEED = 20261111
PILOT_TOTAL = 20
PILOT_ANSWERABLE = 12
PILOT_UNANSWERABLE = 8
DEV_FRACTION = 0.25

UNANSWERABLE_CATEGORIES = {"naturally_unanswerable", "removed_evidence"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    csv.field_size_limit(sys.maxsize)
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def largest_remainder(
    total: int, weights: dict[tuple[str, str], int]
) -> dict[tuple[str, str], int]:
    """Allocate ``total`` seats proportionally, capped by stratum size."""
    keys = sorted(weights)
    allocation = {key: 0 for key in keys}
    if total <= 0 or not keys:
        return allocation
    sum_weights = sum(weights.values())
    if sum_weights == 0:
        return allocation
    raw = {key: total * weights[key] / sum_weights for key in keys}
    for key in keys:
        allocation[key] = min(int(raw[key]), weights[key])
    remaining = total - sum(allocation.values())
    while remaining > 0:
        order = sorted(
            keys,
            key=lambda key: (-(raw[key] - math.floor(raw[key])), key),
        )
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
    ordered = sorted(
        ids,
        key=lambda item: hashlib.sha256(
            f"{SEED}:{salt}:{item}".encode("utf-8")
        ).hexdigest(),
    )
    return ordered[:n]


def round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


def percentile(sorted_values: list[int], p: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * p / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[int(position)])
    return sorted_values[lower] * (upper - position) + sorted_values[upper] * (
        position - lower
    )


def build_splits(
    rows: list[dict[str, str]],
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    by_stratum: dict[tuple[str, str], list[str]] = defaultdict(list)
    category_of: dict[str, str] = {}
    question_type_of: dict[str, str] = {}
    for row in rows:
        record_id = row["source_record_id"]
        category = row["category"]
        question_type = row["question_type"]
        by_stratum[(category, question_type)].append(record_id)
        category_of[record_id] = category
        question_type_of[record_id] = question_type

    answerable_keys = [key for key in by_stratum if key[0] == "answerable"]
    unanswerable_keys = [
        key for key in by_stratum if key[0] in UNANSWERABLE_CATEGORIES
    ]
    pilot_allocation = largest_remainder(
        PILOT_ANSWERABLE, {key: len(by_stratum[key]) for key in answerable_keys}
    )
    pilot_allocation.update(
        largest_remainder(
            PILOT_UNANSWERABLE,
            {key: len(by_stratum[key]) for key in unanswerable_keys},
        )
    )
    if sum(pilot_allocation.values()) != PILOT_TOTAL:
        raise RuntimeError(
            f"pilot allocation produced {sum(pilot_allocation.values())} items, "
            f"expected {PILOT_TOTAL}"
        )

    pilot: list[str] = []
    for key, count in pilot_allocation.items():
        pilot.extend(seeded_sample(by_stratum[key], count, "pilot"))
    pilot_set = set(pilot)
    if len(pilot_set) != PILOT_TOTAL:
        raise RuntimeError("pilot sampling produced duplicate ids")

    remaining = [
        row["source_record_id"]
        for row in rows
        if row["source_record_id"] not in pilot_set
    ]
    remaining_by_stratum: dict[tuple[str, str], list[str]] = defaultdict(list)
    for record_id in remaining:
        remaining_by_stratum[
            (category_of[record_id], question_type_of[record_id])
        ].append(record_id)

    dev: list[str] = []
    dev_allocation: dict[tuple[str, str], int] = {}
    for key, ids in sorted(remaining_by_stratum.items()):
        count = min(round_half_up(DEV_FRACTION * len(ids)), len(ids))
        dev_allocation[key] = count
        dev.extend(seeded_sample(ids, count, "dev"))
    dev_set = set(dev)
    test = [record_id for record_id in remaining if record_id not in dev_set]

    all_ids = {row["source_record_id"] for row in rows}
    if len(pilot_set) + len(dev_set) + len(test) != len(all_ids):
        raise RuntimeError("split sizes do not add up to the frozen set")
    if pilot_set & dev_set or pilot_set & set(test) or dev_set & set(test):
        raise RuntimeError("split overlap detected")
    if pilot_set | dev_set | set(test) != all_ids:
        raise RuntimeError("splits do not cover the frozen set")

    splits = {
        "pilot": sorted(pilot),
        "dev": sorted(dev),
        "test": sorted(test),
    }
    detail = {
        "seed": SEED,
        "pilot_allocation": {
            f"{category}:{question_type}": count
            for (category, question_type), count in sorted(pilot_allocation.items())
        },
        "dev_allocation": {
            f"{category}:{question_type}": count
            for (category, question_type), count in sorted(dev_allocation.items())
        },
    }
    return splits, detail


def question_key(question: str) -> str:
    return " ".join(unicodedata.normalize("NFC", question).split()).casefold()


def report_counts(rows: list[dict[str, str]]) -> dict[str, Any]:
    total = len(rows)
    categories = Counter(row["category"] for row in rows)
    answerable = categories.get("answerable", 0)
    unanswerable = sum(categories.get(name, 0) for name in UNANSWERABLE_CATEGORIES)
    batches = Counter(row["batch"] for row in rows)
    question_types = Counter(row["question_type"] for row in rows)
    language_pairs = Counter(row["language_pair"] or "(empty)" for row in rows)

    lengths = sorted(len(row["answer"]) for row in rows)
    bins = Counter()
    for length in lengths:
        if length == 0:
            bins["0"] += 1
        elif length <= 5:
            bins["1-5"] += 1
        elif length <= 10:
            bins["6-10"] += 1
        elif length <= 20:
            bins["11-20"] += 1
        elif length <= 40:
            bins["21-40"] += 1
        elif length <= 80:
            bins["41-80"] += 1
        elif length <= 160:
            bins["81-160"] += 1
        else:
            bins[">160"] += 1

    question_groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        question_groups[question_key(row["question"])].append(row["source_record_id"])
    duplicate_questions = {
        key: ids for key, ids in question_groups.items() if len(ids) > 1
    }

    passage_groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        passage_groups[row["passage_id"]].append(row["source_record_id"])
    reused_passages = {
        passage_id: ids for passage_id, ids in passage_groups.items() if len(ids) > 1
    }

    report = {
        "total": total,
        "answerable": answerable,
        "unanswerable": unanswerable,
        "unanswerable_type": {
            "hand_written_naturally_unanswerable": categories.get(
                "naturally_unanswerable", 0
            ),
            "removed_evidence": categories.get("removed_evidence", 0),
        },
        "batch": dict(sorted(batches.items())),
        "question_type": dict(sorted(question_types.items())),
        "language_pair": dict(sorted(language_pairs.items())),
        "answer_length_chars": {
            "empty": bins.get("0", 0),
            "min": lengths[0] if lengths else 0,
            "p25": percentile(lengths, 25),
            "median": percentile(lengths, 50),
            "p75": percentile(lengths, 75),
            "p90": percentile(lengths, 90),
            "max": lengths[-1] if lengths else 0,
            "mean": sum(lengths) / len(lengths) if lengths else 0.0,
            "bins": {
                key: bins.get(key, 0)
                for key in ("0", "1-5", "6-10", "11-20", "21-40", "41-80", "81-160", ">160")
            },
        },
        "duplicate_questions": {
            key: ids for key, ids in sorted(duplicate_questions.items())
        },
        "reused_passage_ids": {
            passage_id: ids for passage_id, ids in sorted(reused_passages.items())
        },
    }
    return report


def print_counts(report: dict[str, Any]) -> None:
    print("== Counts ==")
    print(f"Total: {report['total']}")
    print(f"Answerable: {report['answerable']}")
    print(f"Unanswerable: {report['unanswerable']}")
    for name, count in report["unanswerable_type"].items():
        print(f"  {name}: {count}")
    print(f"Batch: {report['batch']}")
    print(f"Question type: {report['question_type']}")
    print(f"Language pair: {report['language_pair']}")
    length = report["answer_length_chars"]
    print(
        "Answer length (chars): "
        f"min={length['min']} p25={length['p25']:.1f} median={length['median']:.1f} "
        f"p75={length['p75']:.1f} p90={length['p90']:.1f} max={length['max']} "
        f"mean={length['mean']:.2f}"
    )
    print(f"  bins: {length['bins']}")
    print(f"Duplicate questions (normalized): {len(report['duplicate_questions'])}")
    for key, ids in report["duplicate_questions"].items():
        print(f"  - {key!r}: {ids}")
    print(f"Passage IDs used more than once: {len(report['reused_passage_ids'])}")
    for passage_id, ids in report["reused_passage_ids"].items():
        print(f"  - {passage_id}: {len(ids)} uses -> {ids}")


def main() -> int:
    if not SOURCE.exists():
        raise SystemExit(f"missing source: {SOURCE}")

    source_hash = sha256_file(SOURCE)
    if FROZEN.exists():
        frozen_hash = sha256_file(FROZEN)
        if frozen_hash != source_hash:
            raise SystemExit(
                "data/custom_final.csv already exists with a different hash; "
                "refusing to overwrite"
            )
    else:
        FROZEN.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE, FROZEN)
        FROZEN.chmod(0o444)
        frozen_hash = sha256_file(FROZEN)

    if frozen_hash != source_hash:
        raise SystemExit("copy verification failed: hashes differ")

    fieldnames, rows = read_rows(FROZEN)
    counts = report_counts(rows)
    splits, split_detail = build_splits(rows)

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        (SPLIT_DIR / f"{name}.json").write_text(
            json.dumps(ids, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    split_manifest = {
        "seed": SEED,
        "source": str(FROZEN.relative_to(PROJECT_ROOT)),
        "sha256": frozen_hash,
        "sizes": {name: len(ids) for name, ids in splits.items()},
        "total": len(rows),
        "pilot_target": {
            "total": PILOT_TOTAL,
            "answerable": PILOT_ANSWERABLE,
            "unanswerable": PILOT_UNANSWERABLE,
        },
        "dev_fraction": DEV_FRACTION,
        **split_detail,
    }
    SPLIT_MANIFEST.write_text(
        json.dumps(split_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "sha256": frozen_hash,
        "size_bytes": FROZEN.stat().st_size,
        "rows": len(rows),
        "columns": fieldnames,
        "source": str(SOURCE.relative_to(PROJECT_ROOT)),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "seed": SEED,
        "splits": {name: len(ids) for name, ids in splits.items()},
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print_counts(counts)
    print("== Splits ==")
    print(f"Seed: {SEED}")
    print(f"Sizes: { {name: len(ids) for name, ids in splits.items()} }")
    print(f"Files: {SPLIT_DIR.relative_to(PROJECT_ROOT)}/{{pilot,dev,test}}.json")
    print(f"Manifest: {MANIFEST.relative_to(PROJECT_ROOT)}")
    print(f"Frozen sha256: {frozen_hash}")
    print(f"Frozen file: {FROZEN.relative_to(PROJECT_ROOT)} (read-only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
