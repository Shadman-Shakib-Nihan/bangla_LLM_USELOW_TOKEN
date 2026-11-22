from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

BUILD = Path(__file__).resolve().parents[1]
ROOT = BUILD.parents[1]
FROZEN = ROOT / "data/custom_final_v3.csv"
MANIFEST = BUILD / "manifest.json"
SPLIT_DIR = ROOT / "data/splits_v3"

sys.path.insert(0, str(BUILD))

from validator import normalize_decision, read_csv, validate_sheet  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_splits() -> dict[str, list[str]]:
    return {
        name: json.loads((SPLIT_DIR / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("pilot", "dev", "test")
    }


def test_frozen_hash_matches_manifest() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["dataset_filename"] == "data/custom_final_v3.csv"
    assert sha256_file(FROZEN) == manifest["sha256"]
    assert manifest["read_only"] is True
    assert FROZEN.stat().st_mode & 0o222 == 0


def test_split_overlap_and_coverage() -> None:
    splits = load_splits()
    _, rows = read_csv(FROZEN)
    all_ids = {row["source_record_id"] for row in rows}
    pilot, dev, test = (set(splits[name]) for name in ("pilot", "dev", "test"))
    assert not pilot & dev
    assert not pilot & test
    assert not dev & test
    assert pilot | dev | test == all_ids
    assert sum(len(ids) for ids in splits.values()) == len(rows)


def test_split_ids_unique() -> None:
    for name, ids in load_splits().items():
        assert len(ids) == len(set(ids)), f"duplicate ids in {name}"


def test_pilot_composition() -> None:
    splits = load_splits()
    _, rows = read_csv(FROZEN)
    category = {row["source_record_id"]: row["category"] for row in rows}
    status = {row["source_record_id"]: row["review_status"] for row in rows}
    pilot = splits["pilot"]
    assert len(pilot) == 20
    assert sum(category[rid] == "answerable" for rid in pilot) == 12
    assert sum(category[rid] != "answerable" for rid in pilot) == 8
    assert all(status[rid] == "human_reviewed" for rid in pilot)


def test_removal_items_test_only_and_human_reviewed() -> None:
    splits = load_splits()
    _, rows = read_csv(FROZEN)
    removal = {
        row["source_record_id"]
        for row in rows
        if row["category"] == "removed_evidence"
    }
    assert removal
    assert removal <= set(splits["test"])
    assert not removal & set(splits["pilot"])
    assert not removal & set(splits["dev"])
    assert all(
        row["review_status"] == "human_reviewed"
        for row in rows
        if row["source_record_id"] in removal
    )


def test_validator_allowed_values() -> None:
    assert normalize_decision("keep", "removal") == "keep"
    assert normalize_decision("exclude", "removal") == "exclude"
    assert normalize_decision("keep", "answerable") == "keep"
    assert normalize_decision("fix", "answerable") == "fix"
    assert normalize_decision("reject", "answerable") == "reject"
    assert normalize_decision("keep", "unanswerable") == "keep"
    assert normalize_decision("reject", "unanswerable") == "reject"
    assert normalize_decision("exclude", "answerable") is None
    assert normalize_decision("fix", "unanswerable") is None


def test_validator_case_and_whitespace_normalization() -> None:
    assert normalize_decision("  Accept ", "removal") == "keep"
    assert normalize_decision("REJECT", "removal") == "exclude"
    assert normalize_decision(" keep ", "answerable") == "keep"
    assert normalize_decision(" FiX ", "answerable") == "fix"
    assert normalize_decision("\tReject\n", "answerable") == "reject"
    assert normalize_decision(" Keep ", "unanswerable") == "keep"
    assert normalize_decision(" ReJeCt ", "unanswerable") == "reject"


def _write_sheet(path: Path, rows: list[tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "my_decision", "my_notes"])
        writer.writerows(rows)


def test_validator_blank_decisions(tmp_path: Path) -> None:
    path = tmp_path / "blank.csv"
    _write_sheet(path, [("a", "keep", ""), ("b", "", ""), ("c", "  ", "")])
    report = validate_sheet(path, "unanswerable")
    assert report.blanks == [3, 4]
    assert not report.ok


def test_validator_invalid_values(tmp_path: Path) -> None:
    path = tmp_path / "invalid.csv"
    _write_sheet(path, [("a", "keep", ""), ("b", "exclude", ""), ("c", "fix", "")])
    report = validate_sheet(path, "unanswerable")
    assert report.invalids == [(3, "exclude"), (4, "fix")]
    assert not report.ok


def test_validator_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.csv"
    _write_sheet(path, [("dup", "keep", ""), ("dup", "reject", ""), ("other", "keep", "")])
    report = validate_sheet(path, "unanswerable")
    assert report.duplicate_ids == {"dup": [2, 3]}
    assert not report.ok
