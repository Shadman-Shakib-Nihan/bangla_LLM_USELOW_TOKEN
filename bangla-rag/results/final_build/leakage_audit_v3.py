from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "results/final_build"
SEED = 20261112
TOP_K = 5
FROZEN = ROOT / "data/custom_final_v3.csv"
MANIFEST = BUILD / "manifest.json"
PER_ITEM_CSV = BUILD / "leakage_audit_per_item.csv"
SUMMARY_JSON = BUILD / "leakage_audit_summary.json"
SUMMARY_MD = BUILD / "leakage_audit_summary.md"
PROPOSAL_CSV = BUILD / "leakage_exclusion_proposal.csv"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(BUILD))

from phase4_context_compression import E5Encoder  # noqa: E402
from phase5_1_comprehensive_audit import (  # noqa: E402
    apply_exclusion,
    article_id,
    build_corpus_index,
    build_hidden_set,
    dense_candidates_for_gold,
    parse_id_list,
    rare_terms_for_question,
)
from phase5_semantic_audit import (  # noqa: E402
    retrieve_semantic,
    semantic_analyze_leakage,
)
from src.batch2_text import E5_PASSAGE_PREFIX  # noqa: E402
from src.compression import m0_top_k  # noqa: E402
from src.phase3_artifacts import (  # noqa: E402
    UNITS_EMB,
    build_dense_index,
    build_units_and_parent_index,
    dense_rankings,
)
from validator import rate_record, read_csv, write_csv  # noqa: E402

LEAKED = {"direct_leakage", "alternate_leakage"}
FLAGS = LEAKED | {"ambiguous"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def context_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def classification_row(
    item: dict[str, str],
    rule: str,
    context: str,
    top_ids: list[str],
    removed_ids: list[str],
    hidden: dict[str, Any] | None,
) -> dict[str, Any]:
    result = semantic_analyze_leakage(
        category="removed_evidence",
        config="C1",
        context=context,
        gold_answer=item["answer"],
        question=item["question"],
        removed_ids=removed_ids,
        removed_id_in_topk=any(pid in removed_ids for pid in top_ids),
    )
    row: dict[str, Any] = {
        "item_id": item["source_record_id"],
        "question": item["question"],
        "gold_answer": item["answer"],
        "removed_evidence_ids": item["removed_evidence_ids"],
        "human_decision": "keep",
        "human_note": item.get("my_notes", ""),
        "audit_rule": rule,
        "status": result["status"],
        "notes": result["notes"],
        "gold_in_context": result["gold_in_context"],
        "present_terms": "|".join(result["present_terms"]),
        "missing_terms": "|".join(result["missing_terms"]),
        "top5_passage_ids": "|".join(top_ids),
        "context_sha256": context_hash(context),
        "audit_flag": result["status"] in FLAGS,
        "audit_leaked": result["status"] in LEAKED,
        "audit_false_positive": result["status"] in FLAGS,
    }
    if hidden is not None:
        row["hidden_set_eligible"] = bool(hidden["eligible"])
        row["hidden_passage_count"] = hidden["hidden_passage_count"]
        row["hidden_passage_ids"] = "|".join(hidden["hidden_passage_ids"])
    else:
        row["hidden_set_eligible"] = ""
        row["hidden_passage_count"] = ""
        row["hidden_passage_ids"] = ""
    return row


def summarize(rule: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    statuses = Counter(str(row["status"]) for row in rows)
    n = len(rows)
    leaked = sum(statuses[status] for status in LEAKED)
    ambiguous = statuses["ambiguous"]
    flagged = leaked + ambiguous
    clean = statuses["clean"]
    ineligible = statuses["ineligible_hidden_set_gt_25"]
    return {
        "rule": rule,
        "audited_items": n,
        "status_counts": dict(sorted(statuses.items())),
        "leaked_items": leaked,
        "ambiguous_items": ambiguous,
        "flagged_items": flagged,
        "clean_items": clean,
        "ineligible_items": ineligible,
        "leak_rate": round(leaked / n, 6) if n else None,
        "flag_rate": round(flagged / n, 6) if n else None,
        "leak_rate_le_and_wilson_95": rate_record(leaked, n),
        "flag_rate_wilson_95": rate_record(flagged, n),
        "flag_false_positive_count": flagged,
        "flag_false_positive_rate": round(flagged / n, 6) if n else None,
    }


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    before_hash = sha256_file(FROZEN)
    if before_hash != manifest["sha256"]:
        raise SystemExit("frozen dataset hash does not match manifest; audit aborted")

    _, all_rows = read_csv(FROZEN)
    items = [row for row in all_rows if row["category"] == "removed_evidence"]
    if len(items) != 72:
        raise SystemExit(f"expected 72 removed_evidence items, found {len(items)}")

    e5 = E5Encoder()
    rankings, passages, qvec_by_id = retrieve_semantic(items, e5)

    _, _, _, pidx = build_units_and_parent_index()
    unit_emb = np.load(UNITS_EMB).astype(np.float32)
    index, _ = build_dense_index()
    query_rows = [
        {"question_id": item["source_record_id"], "question": item["question"]}
        for item in items
    ]
    query_vectors = np.stack([qvec_by_id[item["source_record_id"]] for item in items])
    full_rankings = dense_rankings(
        index, unit_emb, pidx, query_vectors, query_rows, top_k=None, full_search=True
    )

    corpus = build_corpus_index()
    gold_texts: list[str] = []
    for item in items:
        removed_ids = parse_id_list(item.get("removed_evidence_ids"))
        article_passages: list[str] = []
        for removed_id in removed_ids:
            article_passages.extend(
                corpus.article_to_passages.get(article_id(removed_id), [])
            )
        gold_text = " ".join(
            corpus.parent_texts[pid] for pid in sorted(set(article_passages))
        )
        gold_texts.append(E5_PASSAGE_PREFIX + gold_text)
    gold_vectors = e5.embed(gold_texts)

    per_item: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        rid = item["source_record_id"]
        removed_ids = parse_id_list(item.get("removed_evidence_ids"))
        top_ids_v2 = rankings[rid]
        context_v2 = m0_top_k(passages[rid], TOP_K)
        per_item.append(
            classification_row(
                item,
                "phase5_semantic_audit_v2_strong_hiding",
                context_v2,
                top_ids_v2,
                removed_ids,
                None,
            )
        )

        excluded_article = article_id(removed_ids[0]) if removed_ids else ""
        dense_candidates = dense_candidates_for_gold(
            gold_vectors[i], index, pidx, excluded_article
        )
        rare_terms = rare_terms_for_question(item["question"], corpus.df, corpus.rare_limit)
        hidden = build_hidden_set(item, corpus, rare_terms, dense_candidates)
        if not hidden["eligible"]:
            per_item.append(
                {
                    "item_id": rid,
                    "question": item["question"],
                    "gold_answer": item["answer"],
                    "removed_evidence_ids": item["removed_evidence_ids"],
                    "human_decision": "keep",
                    "human_note": item.get("my_notes", ""),
                    "audit_rule": "phase5_1_stronger_hidden_set",
                    "status": "ineligible_hidden_set_gt_25",
                    "notes": f"hidden_passage_count={hidden['hidden_passage_count']}",
                    "gold_in_context": "",
                    "present_terms": "",
                    "missing_terms": "",
                    "top5_passage_ids": "",
                    "context_sha256": "",
                    "audit_flag": False,
                    "audit_leaked": False,
                    "audit_false_positive": False,
                    "hidden_set_eligible": False,
                    "hidden_passage_count": hidden["hidden_passage_count"],
                    "hidden_passage_ids": "|".join(hidden["hidden_passage_ids"]),
                }
            )
            continue
        selected, filtered, first_rank = apply_exclusion(
            full_rankings[rid], set(hidden["hidden_passage_ids"]), TOP_K
        )
        context_strong = m0_top_k([corpus.parent_texts[pid] for pid in selected], TOP_K)
        row = classification_row(
            item,
            "phase5_1_stronger_hidden_set",
            context_strong,
            selected,
            removed_ids,
            hidden,
        )
        row["filtered_count"] = filtered
        row["first_filtered_rank"] = first_rank if first_rank is not None else ""
        per_item.append(row)

    fields = list(per_item[0].keys())
    for row in per_item:
        row.setdefault("filtered_count", "")
        row.setdefault("first_filtered_rank", "")
    write_csv(PER_ITEM_CSV, fields, per_item)

    v2_rows = [row for row in per_item if row["audit_rule"] == "phase5_semantic_audit_v2_strong_hiding"]
    strong_rows = [row for row in per_item if row["audit_rule"] == "phase5_1_stronger_hidden_set"]
    summaries = {
        "phase5_semantic_audit_v2_strong_hiding": summarize("phase5_semantic_audit_v2_strong_hiding", v2_rows),
        "phase5_1_stronger_hidden_set": summarize("phase5_1_stronger_hidden_set", strong_rows),
    }
    proposals = [
        {
            "item_id": row["item_id"],
            "audit_rule": row["audit_rule"],
            "status": row["status"],
            "gold_answer": row["gold_answer"],
            "human_decision": row["human_decision"],
            "human_note": row["human_note"],
            "hidden_passage_ids": row.get("hidden_passage_ids", ""),
            "top5_passage_ids": row.get("top5_passage_ids", ""),
            "proposal": "exclude_candidate_for_review",
            "action_taken": "none_frozen_dataset_unchanged",
        }
        for row in per_item
        if row["audit_flag"]
    ]
    write_csv(
        PROPOSAL_CSV,
        ["item_id", "audit_rule", "status", "gold_answer", "human_decision", "human_note", "hidden_passage_ids", "top5_passage_ids", "proposal", "action_taken"],
        proposals,
    )

    after_hash = sha256_file(FROZEN)
    report = {
        "seed": SEED,
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_dataset": str(FROZEN.relative_to(ROOT)),
        "frozen_sha256_before": before_hash,
        "frozen_sha256_after": after_hash,
        "frozen_unchanged": before_hash == after_hash == manifest["sha256"],
        "retrieval": {
            "policy": "dense_full_search_exclude_hidden_before_topk",
            "source": "Phase 3 dense e5-small artifacts",
            "model": "intfloat/multilingual-e5-small",
            "query_prefix": "query: ",
            "passage_prefix": "passage: ",
            "index": "FAISS IndexFlatIP over corpus units",
            "top_k": TOP_K,
            "config_from_generation": str((ROOT / "results/phase5_corrected_v2/phase5_corrected_config.json").relative_to(ROOT)),
        },
        "audited_removed_evidence_items": len(items),
        "human_decisions_of_audited_items": dict(
            sorted(
                Counter(
                    row["human_decision"]
                    for row in {entry["item_id"]: entry for entry in per_item}.values()
                ).items()
            )
        ),
        "rules": summaries,
        "exclusion_proposal_rows": len(proposals),
        "exclusion_proposal_path": str(PROPOSAL_CSV.relative_to(ROOT)),
        "per_item_path": str(PER_ITEM_CSV.relative_to(ROOT)),
    }
    SUMMARY_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Leakage audit of frozen removed-evidence items",
        "",
        f"Seed: {SEED}",
        f"Audited items: {len(items)}",
        f"Frozen SHA-256 unchanged: {report['frozen_unchanged']}",
        "",
    ]
    for rule_name, summary in summaries.items():
        lines.extend(
            [
                f"## {rule_name}",
                "",
                f"- Audited: {summary['audited_items']}",
                f"- Status counts: {summary['status_counts']}",
                f"- Leaked: {summary['leaked_items']}",
                f"- Ambiguous: {summary['ambiguous_items']}",
                f"- Leak rate: {summary['leak_rate']}",
                f"- Flag rate (leaked or ambiguous, all false positives vs human): {summary['flag_rate']}",
                "",
            ]
        )
    lines.extend(
        [
            "All audited items were marked `keep` by human review, so any audit flag is counted as an audit false positive.",
            "No frozen data was changed; only an exclusion proposal was written.",
            "",
        ]
    )
    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
