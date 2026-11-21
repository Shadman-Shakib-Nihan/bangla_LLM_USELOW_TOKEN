"""Build human-review sheets from the frozen dataset and completed audits.

Reads the frozen dataset and existing audit outputs only. Writes new CSV/MD
files under ``results/human_review/`` and never sets ``my_decision`` or
``my_notes``.
"""
from __future__ import annotations

import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from phase4_context_compression import E5Encoder  # noqa: E402
from phase5_corrected import (  # noqa: E402
    answer_terms,
    distinctive_terms,
    term_variants,
)
from phase5_semantic_audit import SPELLING_VARIANTS  # noqa: E402
from src.batch2_text import E5_QUERY_PREFIX  # noqa: E402
from src.phase3_artifacts import (  # noqa: E402
    bm25_rankings,
    build_dense_index,
    build_units_and_parent_index,
    dense_rankings,
    load_bm25,
    load_parent_texts,
)

SEED = 20261112
CUSTOM_FINAL = PROJECT_ROOT / "data/custom_final.csv"
ITEM_AUDIT = (
    PROJECT_ROOT
    / "results/leakage_audit/phase5_1_item_audit.csv"
)
CONTEXT_AUDIT = (
    PROJECT_ROOT
    / "results/leakage_audit/phase5_1_context_audit.csv"
)
OUT = PROJECT_ROOT / "results/human_review"
FINAL_REMOVAL_CONFIG = "C2_top5"
HIDDEN_THRESHOLD = 0.88
BM25_K1 = 0.9
BM25_B = 0.35
ANSWERABLE_SAMPLE = 150
CLEAN_SAMPLE = 30
SECOND_READER_SAMPLE = 50
GENERIC_MARK_TERMS = {
    "সাল",
    "সালে",
    "সল",
    "সনে",
    "খ্রিস্টাব্দ",
    "খ্রিষ্টাব্দ",
    "শতাব্দী",
    "শতাব্দীতে",
    "টি",
    "টা",
    "জন",
    "নং",
    "নম্বর",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(
    path: Path,
    rows: Sequence[dict[str, Any]],
    fields: Sequence[str],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def normalize_status(status: str) -> str:
    if status in {"direct_leakage", "alternate_leakage"}:
        return "leaked"
    if status in {"clean", "ambiguous"}:
        return status
    return status


def raw_answer_variants(
    answer: str,
    extra_terms: Sequence[str] = (),
    question: str = "",
) -> set[str]:
    raw = answer.strip()
    if not raw and not extra_terms:
        return set()
    variants = {raw} if raw else set()
    for token in re.split(r"[\s,;।!?()\[\]{}]+", raw):
        token = token.strip()
        if len(token) >= 2:
            variants.add(token)
        match = re.fullmatch(r"(.+?)(টি|টা|জন)", token)
        if match and len(match.group(1)) >= 1:
            variants.add(match.group(1))
    for term in answer_terms(answer):
        variants.add(term)
        variants.update(term_variants(term))
        variants.update(SPELLING_VARIANTS.get(term, set()))
    variants.update(extra_terms)
    if question:
        variants = {
            variant
            for variant in variants
            if distinctive_terms([variant], question)
        }
    variants = {
        variant
        for variant in variants
        if variant not in GENERIC_MARK_TERMS
    }
    return variants


def mark_terms(
    text: str,
    answer: str,
    extra_terms: Sequence[str] = (),
    question: str = "",
) -> str:
    variants = sorted(
        {
            variant
            for variant in raw_answer_variants(
                answer, extra_terms, question
            )
            if variant and variant in text
        },
        key=len,
        reverse=True,
    )
    if not variants:
        return text
    patterns: list[str] = []
    for variant in variants:
        escaped = re.escape(variant)
        if re.search(r"\d", variant):
            patterns.append(rf"(?<!\d){escaped}(?!\d)")
        elif re.search(r"[\u0980-\u09ff]", variant):
            patterns.append(
                rf"(?<![\u0980-\u09ff]){escaped}(?![\u0980-\u09ff])"
            )
        else:
            patterns.append(rf"(?<!\w){escaped}(?!\w)")
    pattern = re.compile("|".join(patterns))
    return pattern.sub(lambda match: f"⟦{match.group(0)}⟧", text)


def centered_text(text: str, answer: str, width: int = 800) -> str:
    if not text:
        return ""
    answer = answer.strip()
    index = text.find(answer) if answer else -1
    if index < 0 and answer:
        for variant in sorted(raw_answer_variants(answer), key=len, reverse=True):
            if variant and variant in text:
                index = text.find(variant)
                break
    if index < 0:
        return text[:width]
    answer_len = max(len(answer), 1)
    start = max(0, index - max(0, width - answer_len) // 2)
    end = min(len(text), start + width)
    start = max(0, end - width)
    return text[start:end]


def answerable_flags(answer: str, passage: str, alt_ids: str) -> str:
    flags: list[str] = []
    if not answer.strip():
        flags.append("empty_answer")
    elif answer not in passage:
        flags.append("answer_not_in_passage")
    if alt_ids.strip():
        flags.append("has_alt_gold")
    if re.search(r"\d", answer):
        flags.append("numeric_answer")
    if len(passage) < 800:
        flags.append("passage_shorter_than_800")
    return ";".join(flags)


def load_removal_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    item_rows = [
        row
        for row in read_csv(ITEM_AUDIT)
        if row.get("eligible") == "True"
    ]
    contexts: dict[str, dict[str, str]] = {}
    for row in read_csv(CONTEXT_AUDIT):
        if row["rule"] == "new" and row["config"] == FINAL_REMOVAL_CONFIG:
            contexts[row["item_id"]] = row
    missing = [
        row["item_id"] for row in item_rows if row["item_id"] not in contexts
    ]
    if missing:
        raise RuntimeError(f"missing final contexts: {missing[:5]}")

    rows: list[dict[str, Any]] = []
    for item in item_rows:
        item_id = item["item_id"]
        context = contexts[item_id]
        try:
            present_terms = json.loads(context.get("present_terms") or "[]")
        except json.JSONDecodeError:
            present_terms = []
        rows.append(
            {
                "id": item_id,
                "question": item["question"],
                "hidden_gold_answer": item["gold_answer"],
                "audit_status_new": normalize_status(item["new_item_status"]),
                "hidden_count": int(item["hidden_passage_count"]),
                "context_sent": mark_terms(
                    context["context"],
                    item["gold_answer"],
                    present_terms,
                    item["question"],
                ),
                "clean_sample": "false",
                "my_decision": "",
                "my_notes": "",
            }
        )
    return rows, item_rows


def build_removal_sheets(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    leaked = sorted(
        [row for row in rows if row["audit_status_new"] == "leaked"],
        key=lambda row: row["id"],
    )
    ambiguous = sorted(
        [row for row in rows if row["audit_status_new"] == "ambiguous"],
        key=lambda row: row["id"],
    )
    clean = [row for row in rows if row["audit_status_new"] == "clean"]
    rng = random.Random(SEED)
    clean_sample = rng.sample(clean, CLEAN_SAMPLE)
    sampled_ids = {row["id"] for row in clean_sample}
    for row in clean_sample:
        row["clean_sample"] = "true"
    remainder = sorted(
        [row for row in clean if row["id"] not in sampled_ids],
        key=lambda row: row["id"],
    )
    return leaked + ambiguous + clean_sample, remainder


def build_answerable_sheet() -> list[dict[str, Any]]:
    source_rows = [
        row
        for row in read_csv(CUSTOM_FINAL)
        if row["category"] == "answerable"
    ]
    rng = random.Random(SEED + 1)
    sample = rng.sample(source_rows, ANSWERABLE_SAMPLE)
    out: list[dict[str, Any]] = []
    for row in sample:
        passage = centered_text(row["passage_text"], row["answer"])
        out.append(
            {
                "id": row["source_record_id"],
                "question": row["question"],
                "gold_answer": row["answer"],
                "passage_text": passage,
                "alt_gold_ids": row["alternate_evidence_ids"],
                "check_flags": answerable_flags(
                    row["answer"], row["passage_text"], row["alternate_evidence_ids"]
                ),
                "my_decision": "",
                "my_notes": "",
            }
        )
    return out


def build_unanswerable_sheet() -> list[dict[str, Any]]:
    rows = [
        row
        for row in read_csv(CUSTOM_FINAL)
        if row["category"] == "naturally_unanswerable"
    ]
    parent_texts = load_parent_texts()
    query_rows = [
        {
            "question_id": row["source_record_id"],
            "question": row["question"],
        }
        for row in rows
    ]
    e5 = E5Encoder()
    query_vectors = e5.embed(
        [E5_QUERY_PREFIX + row["question"] for row in rows]
    )
    index, _ = build_dense_index()
    _, _, _, pidx = build_units_and_parent_index()
    dense = dense_rankings(
        index,
        None,
        pidx,
        query_vectors,
        query_rows,
        top_k=10,
        full_search=True,
    )
    bm25_index = load_bm25([])
    bm25 = bm25_rankings(
        bm25_index,
        pidx,
        query_rows,
        k1=BM25_K1,
        b=BM25_B,
        top_k=10,
    )

    out: list[dict[str, Any]] = []
    for row in rows:
        item_id = row["source_record_id"]
        answer = row["answer"]
        dense_passages = [
            {
                "rank": rank,
                "passage_id": passage_id,
                "text": mark_terms(
                    parent_texts.get(passage_id, ""),
                    answer,
                    (),
                    row["question"],
                ),
            }
            for rank, passage_id in enumerate(dense[item_id], start=1)
        ]
        bm25_passages = [
            {
                "rank": rank,
                "passage_id": passage_id,
                "text": mark_terms(
                    parent_texts.get(passage_id, ""),
                    answer,
                    (),
                    row["question"],
                ),
            }
            for rank, passage_id in enumerate(bm25[item_id], start=1)
        ]
        out.append(
            {
                "id": item_id,
                "question": row["question"],
                "gold_answer": answer,
                "answer_terms": ";".join(answer_terms(answer)),
                "dense_top10": json.dumps(
                    dense_passages, ensure_ascii=False
                ),
                "bm25_top10": json.dumps(
                    bm25_passages, ensure_ascii=False
                ),
                "my_decision": "",
                "my_notes": "",
            }
        )
    return out


def build_second_reader(
    removal: list[dict[str, Any]],
    remainder: list[dict[str, Any]],
    answerable: list[dict[str, Any]],
    unanswerable: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []
    for source_name, rows in (
        ("removal_review.csv", removal),
        ("removal_review_clean_remainder.csv", remainder),
        ("answerable_review.csv", answerable),
        ("handwritten_unanswerable_review.csv", unanswerable),
    ):
        for row in rows:
            item = {
                "source_file": source_name,
                **{
                    key: value
                    for key, value in row.items()
                    if key not in {"my_decision", "my_notes"}
                },
            }
            pool.append(item)
    rng = random.Random(SEED + 2)
    return rng.sample(pool, SECOND_READER_SAMPLE)


def field_union(rows: Sequence[dict[str, Any]]) -> list[str]:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    return fields


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    removal_rows, item_rows = load_removal_rows()
    removal, remainder = build_removal_sheets(removal_rows)
    answerable = build_answerable_sheet()
    unanswerable = build_unanswerable_sheet()
    second_reader = build_second_reader(
        removal, remainder, answerable, unanswerable
    )

    removal_fields = [
        "id",
        "question",
        "hidden_gold_answer",
        "audit_status_new",
        "hidden_count",
        "context_sent",
        "clean_sample",
        "my_decision",
        "my_notes",
    ]
    answerable_fields = [
        "id",
        "question",
        "gold_answer",
        "passage_text",
        "alt_gold_ids",
        "check_flags",
        "my_decision",
        "my_notes",
    ]
    unanswerable_fields = [
        "id",
        "question",
        "gold_answer",
        "answer_terms",
        "dense_top10",
        "bm25_top10",
        "my_decision",
        "my_notes",
    ]
    second_reader_fields = field_union(second_reader)

    write_csv(OUT / "removal_review.csv", removal, removal_fields)
    write_csv(
        OUT / "removal_review_clean_remainder.csv",
        remainder,
        removal_fields,
    )
    write_csv(
        OUT / "answerable_review.csv",
        answerable,
        answerable_fields,
    )
    write_csv(
        OUT / "handwritten_unanswerable_review.csv",
        unanswerable,
        unanswerable_fields,
    )
    write_csv(
        OUT / "second_reader_sample.csv",
        second_reader,
        second_reader_fields,
    )

    status_counts = Counter(row["audit_status_new"] for row in removal_rows)
    second_counts = Counter(row["source_file"] for row in second_reader)
    summary = {
        "seed": SEED,
        "final_removal_config": FINAL_REMOVAL_CONFIG,
        "hidden_threshold": HIDDEN_THRESHOLD,
        "removal_items_audited": len(item_rows),
        "removal_review_rows": len(removal),
        "removal_review_status_counts": dict(sorted(status_counts.items())),
        "removal_review_clean_sample_rows": sum(
            row["clean_sample"] == "true" for row in removal
        ),
        "removal_clean_remainder_rows": len(remainder),
        "answerable_source_rows": len(
            [
                row
                for row in read_csv(CUSTOM_FINAL)
                if row["category"] == "answerable"
            ]
        ),
        "answerable_review_rows": len(answerable),
        "handwritten_unanswerable_rows": len(unanswerable),
        "second_reader_rows": len(second_reader),
        "second_reader_source_counts": dict(sorted(second_counts.items())),
        "my_decision_set": False,
        "my_notes_set": False,
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Human review sheets",
        "",
        f"- Seed: `{SEED}`",
        f"- Removal review context: `{FINAL_REMOVAL_CONFIG}` "
        f"(M1, 256 o200k; hidden threshold cosine >= `{HIDDEN_THRESHOLD}`)",
        "- Answer terms in contexts and passages are marked with "
        "`⟦...⟧` to avoid collision with existing `[[...]]` wiki links.",
        "- `audit_status_new` is the overall new-rule item status across "
        "configs; `context_sent` is the final `C2_top5` context.",
        "- `my_decision` and `my_notes` are present but empty in every "
        "review sheet; they are omitted from the second-reader sample.",
        "",
        "## Counts",
        "",
        "| File | Rows | Notes |",
        "|---|---:|---|",
        f"| `removal_review.csv` | {len(removal)} | "
        f"leaked {status_counts['leaked']}, ambiguous "
        f"{status_counts['ambiguous']}, clean sample "
        f"{sum(row['clean_sample'] == 'true' for row in removal)} |",
        f"| `removal_review_clean_remainder.csv` | {len(remainder)} | "
        "remaining clean rows |",
        f"| `answerable_review.csv` | {len(answerable)} | "
        f"seeded sample from {summary['answerable_source_rows']} accepted "
        "answerable items |",
        f"| `handwritten_unanswerable_review.csv` | {len(unanswerable)} | "
        "all naturally_unanswerable items |",
        f"| `second_reader_sample.csv` | {len(second_reader)} | "
        f"{dict(sorted(second_counts.items()))} |",
        "",
        "## Totals",
        "",
        f"- Audited removed_evidence items: {len(item_rows)}",
        f"- Removal rows across both removal files: "
        f"{len(removal) + len(remainder)}",
        f"- Accepted answerable items available: "
        f"{summary['answerable_source_rows']}",
        f"- Hand-written unanswerable items: {len(unanswerable)}",
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
