from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FROZEN = PROJECT_ROOT / "data/custom_final.csv"
MANIFEST = PROJECT_ROOT / "results/custom_final_manifest.json"
SPLIT_DIR = PROJECT_ROOT / "data/splits"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rows() -> list[dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with FROZEN.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _split(name: str) -> list[str]:
    return json.loads((SPLIT_DIR / f"{name}.json").read_text(encoding="utf-8"))


def test_frozen_hash_matches_manifest() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert _sha256(FROZEN) == manifest["sha256"]
    assert manifest["rows"] == len(_rows())


def test_splits_are_disjoint_complete_and_unique() -> None:
    all_ids = [row["source_record_id"] for row in _rows()]
    assert len(all_ids) == len(set(all_ids))
    splits = {name: _split(name) for name in ("pilot", "dev", "test")}
    for name, ids in splits.items():
        assert isinstance(ids, list)
        assert all(isinstance(item, str) for item in ids)
        assert len(ids) == len(set(ids)), f"{name} contains duplicate ids"
    pilot = set(splits["pilot"])
    dev = set(splits["dev"])
    test = set(splits["test"])
    assert not (pilot & dev)
    assert not (pilot & test)
    assert not (dev & test)
    assert pilot | dev | test == set(all_ids)
    assert len(pilot) + len(dev) + len(test) == len(all_ids)


def test_pilot_has_12_answerable_and_8_unanswerable() -> None:
    category = {row["source_record_id"]: row["category"] for row in _rows()}
    pilot = _split("pilot")
    assert len(pilot) == 20
    answerable = sum(1 for record_id in pilot if category[record_id] == "answerable")
    unanswerable = sum(1 for record_id in pilot if category[record_id] != "answerable")
    assert answerable == 12
    assert unanswerable == 8


def test_split_manifest_matches_split_files() -> None:
    manifest = json.loads((SPLIT_DIR / "manifest.json").read_text(encoding="utf-8"))
    for name in ("pilot", "dev", "test"):
        assert manifest["sizes"][name] == len(_split(name))
    assert sum(manifest["sizes"].values()) == manifest["total"]
