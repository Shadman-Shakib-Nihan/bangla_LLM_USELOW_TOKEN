from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

BUILD = Path(__file__).resolve().parents[1]
ROOT = BUILD.parents[1]
SOURCE = ROOT / "data/custom_final_v3.csv"
OLD = ROOT / "data/splits_v3"
OUT = ROOT / "data/splits_v3b"
MANIFEST = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if item.is_file():
            digest.update(str(item.relative_to(path)).encode("utf-8"))
            digest.update(b"\0")
            digest.update(item.read_bytes())
    return digest.hexdigest()


def read_rows() -> list[dict[str, str]]:
    with SOURCE.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def connected_groups(rows: list[dict[str, str]]) -> list[list[str]]:
    parent = {row["source_record_id"]: row["source_record_id"] for row in rows}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[a] = b

    key_to_ids: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        keys = set()
        if row["passage_id"].strip():
            keys.add(row["passage_id"].strip())
        for value in row["removed_evidence_ids"].split("|"):
            if value.strip():
                keys.add(value.strip())
        for key in keys:
            key_to_ids[key].append(row["source_record_id"])
    for ids in key_to_ids.values():
        for other in ids[1:]:
            union(ids[0], other)

    groups: dict[str, list[str]] = defaultdict(list)
    for rid in parent:
        groups[find(rid)].append(rid)
    return [sorted(ids) for ids in groups.values()]


def load_split(name: str) -> list[str]:
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def unanswerable_type(row: dict[str, str]) -> str:
    if row["category"] == "answerable":
        return "answerable"
    if row["category"] == "naturally_unanswerable":
        return "hand_written_naturally_unanswerable"
    return "removed_evidence"


def distribution(ids: list[str], by_id: dict[str, dict[str, str]]) -> dict[str, dict[str, int]]:
    return {
        "category": dict(sorted(Counter(by_id[rid]["category"] for rid in ids).items())),
        "unanswerable_type": dict(sorted(Counter(unanswerable_type(by_id[rid]) for rid in ids).items())),
        "question_type": dict(sorted(Counter(by_id[rid]["question_type"] for rid in ids).items())),
        "review_status": dict(sorted(Counter(by_id[rid]["review_status"] for rid in ids).items())),
    }


def test_source_frozen_and_old_splits_untouched() -> None:
    assert sha256_file(SOURCE) == MANIFEST["source_sha256"]
    assert SOURCE.stat().st_mode & 0o222 == 0
    old_hash = dir_hash(OLD)
    assert old_hash == MANIFEST["splits_v3_dir_sha256_before"] == MANIFEST["splits_v3_dir_sha256_after"]
    assert sha256_file(OLD / "pilot.json") == MANIFEST["pilot_source_sha256"]


def test_pilot_unchanged() -> None:
    old_pilot = json.loads((OLD / "pilot.json").read_text(encoding="utf-8"))
    assert load_split("pilot") == old_pilot == sorted(old_pilot)


def test_counts_partition_and_unique_sorted_ids() -> None:
    rows = read_rows()
    splits = {name: load_split(name) for name in ("pilot", "dev", "test")}
    assert {name: len(ids) for name, ids in splits.items()} == MANIFEST["sizes"] == {
        "pilot": 20,
        "dev": 123,
        "test": 275,
    }
    assert not set(splits["pilot"]) & set(splits["dev"])
    assert not set(splits["pilot"]) & set(splits["test"])
    assert not set(splits["dev"]) & set(splits["test"])
    assert set().union(*(set(ids) for ids in splits.values())) == {r["source_record_id"] for r in rows}
    for ids in splits.values():
        assert ids == sorted(ids) and len(ids) == len(set(ids))


def test_unanswerable_allocation() -> None:
    rows = {row["source_record_id"]: row for row in read_rows()}
    splits = {name: load_split(name) for name in ("pilot", "dev", "test")}
    counts = {
        category: tuple(sum(rows[rid]["category"] == category for rid in splits[name]) for name in ("pilot", "dev", "test"))
        for category in ("removed_evidence", "naturally_unanswerable")
    }
    assert counts == {"removed_evidence": (0, 36, 36), "naturally_unanswerable": (8, 12, 15)}
    actual = {
        name: sum(rows[rid]["category"] != "answerable" for rid in ids)
        for name, ids in splits.items()
    }
    assert actual == MANIFEST["unanswerable_counts"] == {"pilot": 8, "dev": 48, "test": 51}
    assert actual["dev"] >= 40


def test_answerable_allocation() -> None:
    rows = {row["source_record_id"]: row for row in read_rows()}
    splits = {name: load_split(name) for name in ("pilot", "dev", "test")}
    counts = tuple(sum(rows[rid]["category"] == "answerable" for rid in splits[name]) for name in ("pilot", "dev", "test"))
    assert counts == (12, 75, 224)
    assert MANIFEST["allocation"]["answerable"]["dev_share_of_remaining"] == round(75 / 299, 6)


def test_human_reviewed_in_every_split_and_unreviewed_shares() -> None:
    rows = {row["source_record_id"]: row for row in read_rows()}
    splits = {name: load_split(name) for name in ("pilot", "dev", "test")}
    for name, ids in splits.items():
        assert any(rows[rid]["review_status"] == "human_reviewed" for rid in ids)
        share = round(
            sum(rows[rid]["review_status"] == "unreviewed_population" for rid in ids) / len(ids),
            6,
        )
        assert share == MANIFEST["unreviewed_share"][name]
    assert MANIFEST["unreviewed_share"] == {"pilot": 0.0, "dev": 0.341463, "test": 0.454545}


def test_connected_groups_never_cross_splits() -> None:
    rows = read_rows()
    by_id = {row["source_record_id"]: row for row in rows}
    split_of = {rid: name for name in ("pilot", "dev", "test") for rid in load_split(name)}
    groups = connected_groups(rows)
    for group in groups:
        assert len({split_of[rid] for rid in group}) == 1
    multi = [
        {
            "ids": group,
            "category": by_id[group[0]]["category"],
            "question_type": by_id[group[0]]["question_type"],
            "review_status": by_id[group[0]]["review_status"],
            "split": sorted({split_of[rid] for rid in group})[0],
        }
        for group in groups
        if len(group) > 1
    ]
    assert multi == MANIFEST["multi_row_groups"]
    assert MANIFEST["cross_split_groups"] == []


def test_chosen_ids_hash() -> None:
    splits = {name: load_split(name) for name in ("pilot", "dev", "test")}
    payload = "".join(f"{name}\t{rid}\n" for name in ("pilot", "dev", "test") for rid in splits[name])
    assert sha256_text(payload) == MANIFEST["chosen_ids_sha256"]
    for name, ids in splits.items():
        assert sha256_text("".join(f"{rid}\n" for rid in ids)) == MANIFEST["per_split_ids_sha256"][name]


def test_distributions_match_manifest() -> None:
    rows = {row["source_record_id"]: row for row in read_rows()}
    for name in ("pilot", "dev", "test"):
        assert distribution(load_split(name), rows) == MANIFEST["distributions"][name]
