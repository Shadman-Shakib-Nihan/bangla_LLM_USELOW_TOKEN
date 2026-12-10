"""Build M3/M4 contexts for the frozen 1,390-item TyDi held-out set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from baselines import BaselineContextCache, build_item_contexts  # noqa: E402
from common import OUT_ROOT, ROOT, write_json  # noqa: E402
from contexts import strict_truncate  # noqa: E402
from phase4_context_compression import O200k, load_parent_texts, load_questions, load_rankings  # noqa: E402

PHASE4_SPLIT = ROOT / "bangla-rag" / "results" / "phase4_tydi_split.json"
PHASE4_DENSE_SYSTEM = "Dense (e5-small)"
BASELINE_ARMS = ("M3_BGERerank_B512", "M4_LLMLingua2_B512")
MANIFEST_PATH = OUT_ROOT / "heldout_baseline_contexts_manifest.json"


def heldout_items() -> list[dict[str, Any]]:
    split = json.loads(PHASE4_SPLIT.read_text(encoding="utf-8"))
    heldout_ids = list(split["heldout_question_ids"])
    if len(heldout_ids) != 1390:
        raise SystemExit(f"[stop] unexpected heldout count: {len(heldout_ids)}")
    questions = load_questions("tydi_train")
    by_id = {row["question_id"]: row for row in questions}
    missing = set(heldout_ids) - set(by_id)
    if missing:
        raise SystemExit(f"[stop] {len(missing)} heldout ids missing from tydi_train")
    return [by_id[item_id] for item_id in heldout_ids]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args()

    all_items = heldout_items()
    items = all_items
    if args.shard_count < 1:
        raise SystemExit("--shard-count must be >= 1")
    if not 0 <= args.shard_index < args.shard_count:
        raise SystemExit("--shard-index must be in [0, shard-count)")
    if args.shard_count > 1:
        items = items[args.shard_index :: args.shard_count]
    if args.limit:
        items = items[: args.limit]
    rankings = load_rankings()
    needed: set[str] = set()
    for row in items:
        needed.update(
            rankings["tydi_train"][PHASE4_DENSE_SYSTEM][row["question_id"]][:10]
        )
    parent_texts = load_parent_texts(needed)
    o200k = O200k()
    cache = BaselineContextCache(args.cache_path)
    missing = 0
    token_totals = {arm: 0 for arm in BASELINE_ARMS}
    devices: set[str] = set()

    for index, row in enumerate(items, start=1):
        item_id = row["question_id"]
        top10 = [
            parent_texts[parent_id]
            for parent_id in rankings["tydi_train"][PHASE4_DENSE_SYSTEM][item_id][:10]
        ]
        built = build_item_contexts(
            split="heldout",
            item_id=item_id,
            question=row["question"],
            passages=top10,
            o200k=o200k,
            strict_truncate=strict_truncate,
            cache=cache,
        )
        for arm_id in BASELINE_ARMS:
            context_row = built.get(arm_id)
            if context_row is None:
                missing += 1
                continue
            token_totals[arm_id] += int(context_row.get("context_tokens") or 0)
            devices.add(str(context_row.get("device") or ""))
        if index % 25 == 0 or index == len(items):
            print(f"[heldout] {index}/{len(items)} items", flush=True)

    manifest = {
        "n_items_requested": len(items),
        "n_heldout_total": len(all_items),
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "arms": list(BASELINE_ARMS),
        "missing": missing,
        "mean_context_tokens": {
            arm: round(token_totals[arm] / len(items), 3) if items else 0.0
            for arm in BASELINE_ARMS
        },
        "cache_path": str(cache.path),
        "devices": sorted(device for device in devices if device),
        "complete": missing == 0 and len(items) == 1390 and args.shard_count == 1,
    }
    write_json(args.manifest, manifest)
    print(f"[manifest] {args.manifest}")
    return 0 if missing == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
