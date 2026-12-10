"""Exact context construction and frozen reproduction gate."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from common import (
    BANGLA_ROOT,
    CONTEXTS_PATH,
    GATE_PATH,
    OUT_ROOT,
    answerable_rows,
    append_jsonl,
    item_rows,
    load_frozen_config,
    read_json,
    read_jsonl,
    sha256_text,
    utc_now,
    verify_frozen_hashes,
    write_json,
)

from baselines import BaselineContextCache, build_item_contexts
from phase4_context_compression import E5Encoder, O200k
from src.batch2_text import E5_QUERY_PREFIX
from src.compression import build_candidates, m1_hard_budget, m2_e5
from src.phase3_artifacts import (
    UNITS_EMB,
    build_dense_index,
    build_units_and_parent_index,
    dense_rankings,
    load_parent_texts,
)

BUDGETS = (256, 512, 1024)
ARM_ORDER = (
    "C0",
    "dense_top5_C1",
    "RawTrunc_B512",
    "M1_B256",
    "M1_B512",
    "M1_B1024",
    "M2_B256",
    "M2_B512",
    "M2_B1024",
    "M3_BGERerank_B512",
    "M4_LLMLingua2_B512",
)


def strict_truncate(text: str, budget: int, o200k: O200k) -> tuple[str, dict[str, Any]]:
    ids = o200k.enc.encode(text)
    original_tokens = len(ids)
    removed = 0
    if original_tokens <= budget:
        return text, {
            "rule": "strict_utf8_decode_step_back",
            "original_tokens": original_tokens,
            "removed_tokens": 0,
            "replacement_chars": 0,
        }
    ids = ids[:budget]
    while ids:
        out = o200k.enc.decode(ids)
        if "\ufffd" not in out and o200k.count(out) <= budget:
            return out, {
                "rule": "strict_utf8_decode_step_back",
                "original_tokens": original_tokens,
                "removed_tokens": original_tokens - len(ids),
                "replacement_chars": 0,
            }
        ids = ids[:-1]
        removed += 1
    return "", {
        "rule": "strict_utf8_decode_step_back",
        "original_tokens": original_tokens,
        "removed_tokens": original_tokens,
        "replacement_chars": 0,
    }


def build_all_contexts() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = item_rows()
    config = load_frozen_config()
    if [arm["arm_id"] for arm in config["arms"]] != [
        "C0",
        "dense_top5_C1",
        "M1_B512",
        "M2_B512",
    ]:
        raise SystemExit("[stop] frozen arm set changed")

    o200k = O200k()
    e5 = E5Encoder()
    _, _, _, pidx = build_units_and_parent_index()
    unit_emb = np.load(UNITS_EMB).astype(np.float32)
    index, _ = build_dense_index()
    parent_texts = load_parent_texts()
    query_rows = [
        {"question_id": row["item_id"], "question": row["question"]}
        for row in rows
    ]
    qvec = e5.embed([E5_QUERY_PREFIX + row["question"] for row in query_rows])
    dense = dense_rankings(
        index, unit_emb, pidx, qvec, query_rows, top_k=100, full_search=True
    )

    contexts: list[dict[str, Any]] = []
    raw_trunc_meta: Counter[str] = Counter()
    baseline_cache = BaselineContextCache()
    for i, row in enumerate(rows):
        if i and i % 25 == 0:
            print(f"[contexts] {i}/{len(rows)} items", flush=True)
        rid = row["item_id"]
        dense_top10 = [parent_texts[pid] for pid in dense[rid][:10]]
        raw_text, raw_meta = strict_truncate(
            "\n\n".join(dense_top10[:5]), 512, o200k
        )
        raw_trunc_meta[raw_meta["rule"]] += 1
        values = {
            "C0": "",
            "dense_top5_C1": "\n\n".join(dense_top10[:5]),
            "RawTrunc_B512": raw_text,
        }
        for budget in BUDGETS:
            values[f"M1_B{budget}"] = m1_hard_budget(
                dense_top10, budget, o200k.count, o200k.truncate
            )
        candidates = build_candidates(dense_top10)
        if candidates:
            vectors = e5.embed([f"passage: {c.text}" for c in candidates])
            scores = vectors @ qvec[i]
            for budget in BUDGETS:
                values[f"M2_B{budget}"] = m2_e5(
                    candidates, scores, budget, o200k.count, o200k.truncate
                ).context
        else:
            for budget in BUDGETS:
                values[f"M2_B{budget}"] = ""

        baseline_rows = build_item_contexts(
            split="test",
            item_id=rid,
            question=row["question"],
            passages=dense_top10,
            o200k=o200k,
            strict_truncate=strict_truncate,
            cache=baseline_cache,
        )
        for arm_id, baseline_row in baseline_rows.items():
            values[arm_id] = str(baseline_row.get("context_sent") or "")

        for arm_id in ARM_ORDER:
            context = values[arm_id]
            baseline_row = baseline_rows.get(arm_id)
            contexts.append(
                {
                    "item_id": rid,
                    "arm_id": arm_id,
                    "category": row["category"],
                    "unanswerable_type": row["unanswerable_type"],
                    "question": row["question"],
                    "gold_answer": row["gold_answer"],
                    "context_sent": context,
                    "context_sha256": sha256_text(context),
                    "context_tokens": o200k.count(context),
                    "dense_top10_sha256": sha256_text("\n\n".join(dense_top10)),
                    "raw_trunc": raw_meta if arm_id == "RawTrunc_B512" else None,
                    "context_meta": (
                        baseline_row.get("metadata") if baseline_row else None
                    ),
                }
            )

    meta = {
        "generated_at_utc": utc_now(),
        "n_items": len(rows),
        "arms": list(ARM_ORDER),
        "budgets": list(BUDGETS),
        "raw_trunc_rules": dict(raw_trunc_meta),
    }
    return contexts, meta


def frozen_context_map() -> dict[str, dict[str, Any]]:
    paths = [
        BANGLA_ROOT.parent / "results" / "final_run" / "state" / "stage0_contexts.jsonl",
        BANGLA_ROOT.parent / "results" / "final_run" / "state" / "stage1_contexts.jsonl",
    ]
    mapping: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in read_jsonl(path):
            if row.get("arm_id") not in {"M1_B512", "M2_B512"}:
                continue
            key = f"{row['arm_id']}:{row['item_id']}"
            if key in mapping:
                raise SystemExit(f"[stop] duplicate frozen context row: {key}")
            mapping[key] = row
    for arm_id in ("M1_B512", "M2_B512"):
        count = sum(1 for key in mapping if key.startswith(f"{arm_id}:"))
        if count != 275:
            raise SystemExit(
                f"[stop] frozen {arm_id} contexts are not 275 items: {count}"
            )
    return mapping


def run_gate(skip_hash_check: bool = False) -> dict[str, Any]:
    if not skip_hash_check:
        verify_frozen_hashes("before_context_gate")
    contexts, meta = build_all_contexts()
    CONTEXTS_PATH.unlink(missing_ok=True)
    for row in contexts:
        append_jsonl(CONTEXTS_PATH, row)

    frozen = frozen_context_map()
    mismatches = []
    checked = 0
    for row in contexts:
        if row["arm_id"] not in {"M1_B512", "M2_B512"}:
            continue
        key = f"{row['arm_id']}:{row['item_id']}"
        want = frozen.get(key)
        checked += 1
        if want is None:
            mismatches.append({"key": key, "reason": "missing_frozen"})
            continue
        if row["context_sha256"] != want.get("context_sha256"):
            mismatches.append(
                {
                    "key": key,
                    "reason": "sha256_mismatch",
                    "expected": want.get("context_sha256"),
                    "actual": row["context_sha256"],
                }
            )
        elif row["context_sent"] != want.get("context_sent"):
            mismatches.append({"key": key, "reason": "text_mismatch"})

    by_arm = Counter(row["arm_id"] for row in contexts)
    token_violations = [
        {
            "item_id": row["item_id"],
            "arm_id": row["arm_id"],
            "tokens": row["context_tokens"],
        }
        for row in contexts
        if row["arm_id"].startswith(("M1_B", "M2_B", "M3_", "M4_", "RawTrunc_B"))
        and row["context_tokens"] > int(row["arm_id"].rsplit("B", 1)[-1])
    ]
    gate = {
        "status": "pass" if not mismatches else "fail",
        "checked_at_utc": utc_now(),
        "n_test_items": meta["n_items"],
        "n_context_rows": len(contexts),
        "by_arm": dict(sorted(by_arm.items())),
        "b512_arm_item_hashes_checked": checked,
        "b512_exact_matches": checked - len(mismatches),
        "mismatches": mismatches,
        "token_budget_violations": token_violations,
        "raw_trunc_rules": meta["raw_trunc_rules"],
        "meta": meta,
    }
    write_json(GATE_PATH, gate)
    if mismatches:
        raise SystemExit(
            f"[stop] B512 reproduction failed for {len(mismatches)} rows; "
            f"see {GATE_PATH}"
        )
    if token_violations:
        raise SystemExit(
            f"[stop] {len(token_violations)} contexts exceed their token budget"
        )
    return gate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-hash-check", action="store_true")
    args = parser.parse_args(argv)
    gate = run_gate(skip_hash_check=args.skip_hash_check)
    print(
        f"[ok] B512 gate passed: {gate['b512_exact_matches']}/"
        f"{gate['b512_arm_item_hashes_checked']} exact matches"
    )
    print(f"[ok] wrote {CONTEXTS_PATH.relative_to(OUT_ROOT.parent.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
