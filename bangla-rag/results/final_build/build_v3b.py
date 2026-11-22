from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

BUILD = Path(__file__).resolve().parent
ROOT = BUILD.parents[1]
SOURCE = ROOT / "data/custom_final_v3.csv"
OLD_SPLITS = ROOT / "data/splits_v3"
OUT = ROOT / "data/splits_v3b"
SEED = 20261112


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


def passage_keys(row: dict[str, str]) -> set[str]:
    keys = set()
    if row["passage_id"].strip():
        keys.add(row["passage_id"].strip())
    for value in row["removed_evidence_ids"].split("|"):
        if value.strip():
            keys.add(value.strip())
    return keys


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
        for key in passage_keys(row):
            key_to_ids[key].append(row["source_record_id"])
    for ids in key_to_ids.values():
        for other in ids[1:]:
            union(ids[0], other)

    groups: dict[str, list[str]] = defaultdict(list)
    for rid in parent:
        groups[find(rid)].append(rid)
    return [sorted(ids) for ids in groups.values()]


def choose_subset(sizes: list[int], target: int, order: list[int]) -> tuple[int, ...] | None:
    reachable: dict[int, tuple[int, ...]] = {0: ()}
    for index in order:
        for total, subset in list(reachable.items()):
            new_total = total + sizes[index]
            if new_total <= target and new_total not in reachable:
                reachable[new_total] = subset + (index,)
        if target in reachable:
            return reachable[target]
    return reachable.get(target)


def stratum_targets(strata: dict[tuple[str, ...], int], target: int) -> dict[tuple[str, ...], int]:
    total = sum(strata.values())
    quotas = {key: target * count / total for key, count in strata.items()}
    result = {key: int(value) for key, value in quotas.items()}
    remaining = target - sum(result.values())
    ranked = sorted(strata, key=lambda key: (-(quotas[key] - result[key]), repr(key)))
    for key in ranked[:remaining]:
        result[key] += 1
    return result


def allocate_groups(
    groups: list[list[str]],
    target: int,
    stratum_of: dict[tuple[str, ...], tuple[str, ...]],
    salt: str,
) -> list[str]:
    strata: dict[tuple[str, ...], int] = defaultdict(int)
    for group, stratum in stratum_of.items():
        strata[stratum] += len(group)
    targets = stratum_targets(strata, target)
    chosen: list[str] = []
    for stratum in sorted(strata, key=repr):
        candidates = [key for key, value in stratum_of.items() if value == stratum]
        rng = random.Random(f"{SEED}|{salt}|{repr(stratum)}")
        order = list(range(len(candidates)))
        rng.shuffle(order)
        sizes = [len(candidates[index]) for index in order]
        subset = choose_subset(sizes, targets[stratum], list(range(len(candidates))))
        assert subset is not None, (salt, stratum, targets[stratum], sizes)
        for position in subset:
            chosen.extend(candidates[order[position]])
    assert len(chosen) == target
    return chosen


def distribution(ids: list[str], by_id: dict[str, dict[str, str]]) -> dict[str, dict[str, int]]:
    return {
        "category": dict(sorted(Counter(by_id[rid]["category"] for rid in ids).items())),
        "unanswerable_type": dict(
            sorted(
                Counter(
                    "answerable" if by_id[rid]["category"] == "answerable"
                    else "hand_written_naturally_unanswerable" if by_id[rid]["category"] == "naturally_unanswerable"
                    else "removed_evidence"
                    for rid in ids
                ).items()
            )
        ),
        "question_type": dict(sorted(Counter(by_id[rid]["question_type"] for rid in ids).items())),
        "review_status": dict(sorted(Counter(by_id[rid]["review_status"] for rid in ids).items())),
    }


def hash_payload(name: str, ids: list[str]) -> str:
    return sha256_text("".join(f"{rid}\n" for rid in ids))


def main() -> None:
    assert SOURCE.exists()
    assert SOURCE.stat().st_mode & 0o222 == 0
    source_hash = sha256_file(SOURCE)
    old_hash_before = dir_hash(OLD_SPLITS)

    rows = read_rows()
    by_id = {row["source_record_id"]: row for row in rows}
    assert len(by_id) == len(rows) == 418
    pilot = sorted(json.loads((OLD_SPLITS / "pilot.json").read_text(encoding="utf-8")))
    assert len(pilot) == 20 and len(set(pilot)) == 20 and set(pilot) <= set(by_id)

    groups = connected_groups(rows)
    pilot_set = set(pilot)
    pilot_groups = [group for group in groups if pilot_set & set(group)]
    assert all(set(group) <= pilot_set for group in pilot_groups)

    remaining = set(by_id) - pilot_set
    removal_ids = {rid for rid in remaining if by_id[rid]["category"] == "removed_evidence"}
    handwritten_ids = {rid for rid in remaining if by_id[rid]["category"] == "naturally_unanswerable"}
    answerable_ids = {rid for rid in remaining if by_id[rid]["category"] == "answerable"}
    assert (len(removal_ids), len(handwritten_ids), len(answerable_ids)) == (72, 27, 299)

    group_ids = {tuple(group) for group in groups}
    for pool in (removal_ids, handwritten_ids, answerable_ids):
        assert all(set(group) <= pool or not (set(group) & pool) for group in groups)

    removal_groups = [group for group in groups if set(group) <= removal_ids]
    handwritten_groups = [group for group in groups if set(group) <= handwritten_ids]
    answerable_groups = [group for group in groups if set(group) <= answerable_ids]

    def group_strata(pool_groups: list[list[str]], fields: tuple[str, ...]) -> dict[tuple[str, ...], tuple[str, ...]]:
        result = {}
        for group in pool_groups:
            values = {tuple(by_id[rid][field] for field in fields) for rid in group}
            assert len(values) == 1
            key = tuple(group)
            result[key] = values.pop()
        return result

    removal_dev = allocate_groups(
        removal_groups, 36, group_strata(removal_groups, ("question_type",)), "removal"
    )
    handwritten_dev = allocate_groups(
        handwritten_groups, 12, group_strata(handwritten_groups, ("question_type",)), "handwritten"
    )
    answerable_dev = allocate_groups(
        answerable_groups,
        75,
        group_strata(answerable_groups, ("question_type", "review_status")),
        "answerable",
    )

    dev = sorted(removal_dev + handwritten_dev + answerable_dev)
    test = sorted(remaining - set(dev))
    splits = {"pilot": pilot, "dev": dev, "test": test}
    assert len(dev) == 123 and len(test) == 275
    assert not set(dev) & set(test)
    assert set(pilot) | set(dev) | set(test) == set(by_id)

    split_of = {rid: name for name, ids in splits.items() for rid in ids}
    group_report = []
    for group in sorted((group for group in groups if len(group) > 1), key=lambda item: item[0]):
        names = sorted({split_of[rid] for rid in group})
        assert len(names) == 1
        group_report.append(
            {
                "ids": group,
                "category": by_id[group[0]]["category"],
                "question_type": by_id[group[0]]["question_type"],
                "review_status": by_id[group[0]]["review_status"],
                "split": names[0],
            }
        )
    assert all(len({split_of[rid] for rid in group}) == 1 for group in groups)

    unreviewed_share = {
        name: round(sum(by_id[rid]["review_status"] == "unreviewed_population" for rid in ids) / len(ids), 6)
        for name, ids in splits.items()
    }
    for ids in splits.values():
        assert any(by_id[rid]["review_status"] == "human_reviewed" for rid in ids)

    id_hash_payload = "".join(f"{name}\t{rid}\n" for name in ("pilot", "dev", "test") for rid in splits[name])
    manifest = {
        "seed": SEED,
        "source": "data/custom_final_v3.csv",
        "source_sha256": source_hash,
        "source_read_only": True,
        "split_dir": "data/splits_v3b",
        "pilot_source": "data/splits_v3/pilot.json",
        "pilot_source_sha256": sha256_file(OLD_SPLITS / "pilot.json"),
        "splits_v3_dir_sha256_before": old_hash_before,
        "splits_v3_dir_sha256_after": dir_hash(OLD_SPLITS),
        "id_hash_definition": "sha256 of concatenated lines '<split>\\t<source_record_id>\\n' in split order pilot,dev,test with ids sorted",
        "chosen_ids_sha256": sha256_text(id_hash_payload),
        "per_split_ids_sha256": {name: hash_payload(name, ids) for name, ids in splits.items()},
        "sizes": {name: len(ids) for name, ids in splits.items()},
        "unanswerable_counts": {
            name: sum(by_id[rid]["category"] != "answerable" for rid in ids)
            for name, ids in splits.items()
        },
        "unreviewed_share": unreviewed_share,
        "category_counts": {
            name: dict(sorted(Counter(by_id[rid]["category"] for rid in ids).items()))
            for name, ids in splits.items()
        },
        "distributions": {name: distribution(ids, by_id) for name, ids in splits.items()},
        "multi_row_groups": group_report,
        "cross_split_groups": [],
        "allocation": {
            "pilot": "unchanged from data/splits_v3/pilot.json",
            "removal": {"dev": 36, "test": 36, "stratified_by": ["question_type"]},
            "handwritten": {
                "pilot": 8,
                "dev": 12,
                "test": 15,
                "stratified_by": ["question_type"],
                "note": "27 handwritten rows remain after the fixed pilot",
            },
            "answerable": {
                "pilot": 12,
                "dev": 75,
                "test": 224,
                "dev_share_of_remaining": round(75 / 299, 6),
                "stratified_by": ["question_type", "review_status"],
            },
        },
        "group_rule": "connected components over shared identifiers: passage_id or any removed_evidence_ids value",
    }
    assert manifest["splits_v3_dir_sha256_before"] == manifest["splits_v3_dir_sha256_after"]

    OUT.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        (OUT / f"{name}.json").write_text(json.dumps(ids, indent=2) + "\n", encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
