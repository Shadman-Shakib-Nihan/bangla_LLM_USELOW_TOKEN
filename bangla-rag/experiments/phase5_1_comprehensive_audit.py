"""Phase 5.1 comprehensive removed-evidence leakage audit.

This audit covers all 135 removed-evidence rows in ``data/custom_final.csv``
without changing frozen data or calling a paid LLM. It builds the stronger
hidden set described in the Phase 5.1 task, filters it before context
construction, and audits every generated context with the existing
deterministic classifier from ``experiments/phase5_semantic_audit.py``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from clean_custom_drafts import (  # noqa: E402
    RARE_DF_RATIO,
    compact,
    question_terms,
    stem_bn,
    word_tokens,
)
from phase5_semantic_audit import semantic_analyze_leakage  # noqa: E402
from src.batch2_text import E5_PASSAGE_PREFIX, E5_QUERY_PREFIX  # noqa: E402
from src.compression import (  # noqa: E402
    build_candidates,
    m0_top_k,
    m1_hard_budget,
    m2_e5,
    split_sentences,
)
from src.phase3_artifacts import (  # noqa: E402
    UNITS_EMB,
    build_dense_index,
    build_units_and_parent_index,
    dense_rankings,
)
from src.phase5_eval import normalize_answer  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "results/phase5_1_comprehensive_audit"
CUSTOM_FINAL = PROJECT_ROOT / "data/custom_final.csv"
CORPUS = PROJECT_ROOT / "data/processed/corpus.jsonl"
PHASE5_CONFIG = PROJECT_ROOT / "results/phase5_config.json"
V2_RESULTS = (
    PROJECT_ROOT / "results/phase5_corrected_v2/phase5_corrected_results.csv"
)
V2_COST = PROJECT_ROOT / "results/phase5_corrected_v2/phase5_corrected_cost.json"
V2_CONFIG = (
    PROJECT_ROOT / "results/phase5_corrected_v2/phase5_corrected_config.json"
)
V2_STATE = PROJECT_ROOT / "results/phase5_corrected_v2/phase5_corrected_state.json"
V2_REPORT = (
    PROJECT_ROOT / "results/phase5_corrected_v2/phase5_semantic_audit_report.md"
)

EXPERIMENT_VERSION = "phase5_1_comprehensive_audit"
RARE_TERM_CAP = 10
COSINE_THRESHOLD = 0.88
MAX_HIDDEN_PASSAGES = 25
FINAL_BUDGET = 256
DENSE_TOP_N = 10

CONFIG_SPECS: tuple[tuple[str, str, int, int | None], ...] = (
    ("C1_top5", "M0", 5, None),
    ("C2_top5", "M1", 5, FINAL_BUDGET),
    ("C3_top5", "M2", 5, FINAL_BUDGET),
    ("C1_top10", "M0", 10, None),
    ("C2_top10", "M1", 10, FINAL_BUDGET),
    ("C3_top10", "M2", 10, FINAL_BUDGET),
)
CONFIG_NAMES = tuple(spec[0] for spec in CONFIG_SPECS)
TOP5_CONFIGS = ("C1_top5", "C2_top5", "C3_top5")
TOP10_CONFIGS = ("C1_top10", "C2_top10", "C3_top10")
LEAKED_STATUSES = {"direct_leakage", "alternate_leakage"}
STATUS_ORDER = (
    "direct_leakage",
    "alternate_leakage",
    "ambiguous",
    "clean",
    "not_applicable_no_context",
)

ITEM_FIELDS = [
    "item_id",
    "question",
    "gold_answer",
    "removed_evidence_ids",
    "duplicate_id_group",
    "A_gold_id_count",
    "A_passage_count",
    "B_same_article_count",
    "C_answer_rare_count",
    "D_neighbor_count",
    "hidden_passage_count",
    "eligible",
    "exclusion_reason",
    "old_item_status",
    "new_item_status",
    "old_top5_status",
    "new_top5_status",
    "old_top10_status",
    "new_top10_status",
    "old_leaked_configs",
    "new_leaked_configs",
    "old_ambiguous_configs",
    "new_ambiguous_configs",
    "notes",
]
RETRIEVAL_FIELDS = [
    "item_id",
    "rule",
    "k",
    "retrieved_passage_ids",
    "filtered_hidden_count",
    "first_hidden_rank",
    "hidden_ids_in_topk",
    "full_ranking_depth",
]
CONTEXT_FIELDS = [
    "item_id",
    "rule",
    "config",
    "method",
    "k",
    "budget_o200k",
    "question",
    "gold_answer",
    "retrieved_passage_ids",
    "context_tokens_o200k",
    "leakage_status",
    "leakage_notes",
    "gold_in_context",
    "present_terms",
    "missing_terms",
    "leaking_passage_ids",
    "ambiguous_passage_ids",
    "hidden_ids_in_topk",
    "removed_ids_in_topk",
    "context_excerpt",
    "context",
]
EXCLUSION_FIELDS = [
    "item_id",
    "question",
    "gold_answer",
    "removed_evidence_ids",
    "A_count",
    "B_count",
    "C_count",
    "D_count",
    "hidden_passage_count",
    "hidden_passage_ids",
    "reason",
]
RECLASSIFICATION_FIELDS = [
    "item_id",
    "config",
    "old_status",
    "new_status",
    "change_type",
    "old_retrieved_passage_ids",
    "new_retrieved_passage_ids",
    "reason",
]
AMBIGUOUS_FIELDS = [
    "review_id",
    "item_id",
    "config",
    "rule",
    "status",
    "question",
    "gold_answer",
    "present_terms",
    "missing_terms",
    "ambiguous_passage_ids",
    "context_excerpt",
    "notes",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_id_list(raw: str | None) -> list[str]:
    return [item.strip() for item in str(raw or "").split(";") if item.strip()]


def duplicate_removed_id_groups(
    rows: Sequence[dict[str, str]],
) -> dict[str, list[str]]:
    removed_id_to_rows: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        for removed_id in dict.fromkeys(
            parse_id_list(row.get("removed_evidence_ids"))
        ):
            removed_id_to_rows[removed_id].append(row["source_record_id"])
    return {
        removed_id: item_ids
        for removed_id, item_ids in removed_id_to_rows.items()
        if len(item_ids) > 1
    }


def article_id(passage_id: str) -> str:
    return str(passage_id).split("#", 1)[0]


def parent_sort_key(passage_id: str) -> tuple[str, int]:
    match = re.match(r"^(.*)#(\d+)$", passage_id)
    if match:
        return match.group(1), int(match.group(2))
    return passage_id, -1


def unique_sorted(values: Iterable[str]) -> list[str]:
    return sorted(set(values), key=parent_sort_key)


def load_removed_rows(path: Path = CUSTOM_FINAL) -> list[dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return [row for row in rows if row["category"] == "removed_evidence"]


@dataclass
class CorpusIndex:
    parent_texts: dict[str, str]
    article_to_passages: dict[str, list[str]]
    passage_order: list[str]
    doc_terms: dict[str, frozenset[str]]
    compact_texts: dict[str, str]
    df: Counter[str]
    rare_limit: int


def build_corpus_index(path: Path = CORPUS) -> CorpusIndex:
    parent_texts: dict[str, str] = {}
    article_to_passages: dict[str, list[str]] = defaultdict(list)
    passage_order: list[str] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            passage_id = str(row.get("parent_id") or row["passage_id"])
            text = str(row["text"])
            parent_texts[passage_id] = text
            article_to_passages[article_id(passage_id)].append(passage_id)
            passage_order.append(passage_id)
    for passages in article_to_passages.values():
        passages.sort(key=parent_sort_key)

    doc_terms: dict[str, frozenset[str]] = {}
    compact_texts: dict[str, str] = {}
    df: Counter[str] = Counter()
    for passage_id in passage_order:
        text = parent_texts[passage_id]
        terms = {
            stem_bn(token)
            for token in word_tokens(text)
            if len(stem_bn(token)) >= 2
        }
        doc_terms[passage_id] = frozenset(terms)
        compact_texts[passage_id] = compact(text)
        df.update(terms)
    rare_limit = max(5, math.floor(len(parent_texts) * RARE_DF_RATIO))
    return CorpusIndex(
        parent_texts=parent_texts,
        article_to_passages=dict(article_to_passages),
        passage_order=passage_order,
        doc_terms=doc_terms,
        compact_texts=compact_texts,
        df=df,
        rare_limit=rare_limit,
    )


def rare_terms_for_question(
    question: str,
    df: Counter[str],
    rare_limit: int,
    cap: int = RARE_TERM_CAP,
) -> list[str]:
    terms = [
        term
        for term in question_terms(question)
        if df.get(term, 0) <= rare_limit
    ]
    terms.sort(key=lambda term: (df.get(term, 0), term))
    return terms[:cap]


def answer_plus_rare_passages(
    answer: str,
    rare_terms: Sequence[str],
    passage_order: Sequence[str],
    compact_texts: dict[str, str],
    doc_terms: dict[str, frozenset[str]],
) -> list[str]:
    answer_key = compact(answer)
    rare = set(rare_terms)
    if not answer_key or not rare:
        return []
    return [
        passage_id
        for passage_id in passage_order
        if answer_key in compact_texts[passage_id]
        and doc_terms[passage_id] & rare
    ]


def filter_dense_neighbors(
    candidates: Sequence[tuple[str, float]],
    threshold: float = COSINE_THRESHOLD,
    top_n: int = DENSE_TOP_N,
) -> list[tuple[str, float]]:
    return [
        (passage_id, score)
        for passage_id, score in list(candidates)[:top_n]
        if score >= threshold
    ]


def build_hidden_set(
    item: dict[str, str],
    corpus: CorpusIndex,
    rare_terms: Sequence[str],
    dense_candidates: Sequence[tuple[str, float]],
) -> dict[str, Any]:
    removed_ids = parse_id_list(item.get("removed_evidence_ids"))
    a_gold_ids = list(removed_ids)
    a_passages = unique_sorted(
        passage_id
        for passage_id in removed_ids
        if passage_id in corpus.parent_texts
    )
    b_same_article: list[str] = []
    for removed_id in removed_ids:
        b_same_article.extend(
            corpus.article_to_passages.get(article_id(removed_id), [])
        )
    b_same_article = unique_sorted(b_same_article)
    c_answer_rare = answer_plus_rare_passages(
        item["answer"],
        rare_terms,
        corpus.passage_order,
        corpus.compact_texts,
        corpus.doc_terms,
    )
    d_hidden = filter_dense_neighbors(dense_candidates)
    hidden_ids = unique_sorted(
        list(a_passages)
        + list(b_same_article)
        + list(c_answer_rare)
        + [passage_id for passage_id, _ in d_hidden]
    )
    return {
        "A_original_gold_ids": a_gold_ids,
        "A_passages": a_passages,
        "B_same_article_passages": b_same_article,
        "C_answer_plus_rare_passages": c_answer_rare,
        "D_dense_candidates": [
            {"passage_id": passage_id, "cosine": round(score, 6)}
            for passage_id, score in dense_candidates
        ],
        "D_dense_neighbors": [
            {"passage_id": passage_id, "cosine": round(score, 6)}
            for passage_id, score in d_hidden
        ],
        "rare_terms": list(rare_terms),
        "hidden_passage_ids": hidden_ids,
        "hidden_passage_count": len(hidden_ids),
        "eligible": len(hidden_ids) <= MAX_HIDDEN_PASSAGES,
        "exclusion_reason": (
            ""
            if len(hidden_ids) <= MAX_HIDDEN_PASSAGES
            else f"hidden_passages_gt_{MAX_HIDDEN_PASSAGES}"
        ),
    }


def apply_exclusion(
    ranking: Sequence[str],
    excluded: set[str],
    top_k: int,
) -> tuple[list[str], int, int | None]:
    selected: list[str] = []
    filtered = 0
    first_rank: int | None = None
    for rank, passage_id in enumerate(ranking, start=1):
        if passage_id in excluded:
            filtered += 1
            if first_rank is None:
                first_rank = rank
            continue
        if len(selected) < top_k:
            selected.append(passage_id)
    return selected, filtered, first_rank


def worst_status(statuses: Sequence[str]) -> str:
    for status in STATUS_ORDER:
        if status in statuses:
            return status
    return "clean"


def is_leaked(status: str) -> bool:
    return status in LEAKED_STATUSES


def is_ambiguous(status: str) -> bool:
    return status == "ambiguous"


def evidence_passage_ids(
    item: dict[str, str],
    retrieved_ids: Sequence[str],
    parent_texts: dict[str, str],
    present_terms: Sequence[str],
) -> list[str]:
    gold_norm = normalize_answer(item["answer"])
    terms = [normalize_answer(term) for term in present_terms if term]
    out: list[str] = []
    for passage_id in retrieved_ids:
        text = normalize_answer(parent_texts[passage_id])
        if (gold_norm and gold_norm in text) or any(
            term and term in text for term in terms
        ):
            out.append(passage_id)
    return out


def sentence_excerpt(
    context: str,
    gold_answer: str,
    terms: Sequence[str] = (),
    width: int = 500,
) -> str:
    sentences = split_sentences(context) or [context]
    gold_norm = normalize_answer(gold_answer)
    term_norms = [normalize_answer(term) for term in terms if term]
    for sentence in sentences:
        sentence_norm = normalize_answer(sentence)
        if (gold_norm and gold_norm in sentence_norm) or any(
            term and term in sentence_norm for term in term_norms
        ):
            return sentence[:width]
    return sentences[0][:width]


def build_contexts_for_k(
    passages: Sequence[str],
    qvec: np.ndarray,
    e5: Any,
    o200k: Any,
    k: int,
    budget: int = FINAL_BUDGET,
) -> dict[str, str]:
    top_passages = list(passages[:k])
    contexts = {
        "M0": m0_top_k(top_passages, k),
        "M1": m1_hard_budget(
            top_passages, budget, o200k.count, o200k.truncate
        ),
    }
    candidates = build_candidates(top_passages)
    if not candidates:
        contexts["M2"] = ""
        return contexts
    texts = [candidate.text for candidate in candidates]
    vectors = e5.embed([E5_PASSAGE_PREFIX + text for text in texts])
    scores = vectors @ qvec
    contexts["M2"] = m2_e5(
        candidates,
        scores,
        budget,
        o200k.count,
        o200k.truncate,
    ).context
    return contexts


def dense_candidates_for_gold(
    gold_vector: np.ndarray,
    index: Any,
    pidx: Any,
    excluded_article: str,
    top_n: int = DENSE_TOP_N,
) -> list[tuple[str, float]]:
    scores, indices = index.search(gold_vector.reshape(1, -1), index.ntotal)
    scores = scores[0]
    indices = indices[0]
    parent_scores = np.full(pidx.n_parents, -np.inf, dtype=np.float32)
    np.maximum.at(
        parent_scores,
        pidx.unit_to_parent[indices],
        scores,
    )
    out: list[tuple[str, float]] = []
    for parent_index in np.argsort(parent_scores)[::-1]:
        passage_id = pidx.parent_ids[parent_index]
        if article_id(passage_id) == excluded_article:
            continue
        out.append((passage_id, float(parent_scores[parent_index])))
        if len(out) >= top_n:
            break
    return out


def load_embedders() -> tuple[Any, Any]:
    from phase4_context_compression import E5Encoder, O200k

    return E5Encoder(), O200k()


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def context_status_counts(
    context_rows: Sequence[dict[str, Any]],
    rule: str,
    config: str | None = None,
    k: int | None = None,
) -> dict[str, Any]:
    rows = [
        row
        for row in context_rows
        if row["rule"] == rule
        and (config is None or row["config"] == config)
        and (k is None or row["k"] == k)
    ]
    counts = Counter(row["leakage_status"] for row in rows)
    n = len(rows)
    leaked = sum(counts[status] for status in LEAKED_STATUSES)
    ambiguous = counts["ambiguous"]
    clean = counts["clean"]
    return {
        "contexts": n,
        "clean": clean,
        "leaked": leaked,
        "ambiguous": ambiguous,
        "leakage_rate": round(leaked / n, 6) if n else 0.0,
        "ambiguous_rate": round(ambiguous / n, 6) if n else 0.0,
        "clean_rate": round(clean / n, 6) if n else 0.0,
        "status_counts": dict(sorted(counts.items())),
    }


def item_status_rates(
    item_rows: Sequence[dict[str, Any]],
    status_field: str,
) -> dict[str, Any]:
    eligible = [row for row in item_rows if row["eligible"]]
    n = len(eligible)
    statuses = [row[status_field] for row in eligible]
    leaked = sum(is_leaked(status) for status in statuses)
    ambiguous = sum(is_ambiguous(status) for status in statuses)
    clean = sum(status == "clean" for status in statuses)
    return {
        "eligible_items": n,
        "clean": clean,
        "leaked": leaked,
        "ambiguous": ambiguous,
        "leakage_rate": round(leaked / n, 6) if n else 0.0,
        "ambiguous_rate": round(ambiguous / n, 6) if n else 0.0,
        "clean_rate": round(clean / n, 6) if n else 0.0,
        "status_counts": dict(sorted(Counter(statuses).items())),
    }


def render_leaked_examples(
    context_rows: Sequence[dict[str, Any]],
    limit: int = 10,
) -> str:
    leaked_rows = [
        row for row in context_rows if is_leaked(row["leakage_status"])
    ]
    leaked_rows.sort(
        key=lambda row: (
            0 if row["rule"] == "new" else 1,
            CONFIG_NAMES.index(row["config"]),
            row["item_id"],
        )
    )
    seen: set[tuple[str, str]] = set()
    selected: list[dict[str, Any]] = []
    for row in leaked_rows:
        key = (row["item_id"], row["leaking_passage_ids"])
        if key in seen:
            continue
        seen.add(key)
        selected.append(row)
        if len(selected) >= limit:
            break
    lines = [
        "# Phase 5.1 leaked examples",
        "",
        "Confirmed leakage only; ambiguous cases are in "
        "`phase5_1_ambiguous_review.csv`.",
        "",
    ]
    if not selected:
        lines.append("No confirmed leaked examples were found.")
        return "\n".join(lines) + "\n"
    if len(selected) < limit:
        lines.append(
            f"Only {len(selected)} unique confirmed leaked examples were "
            f"available; no examples were fabricated."
        )
        lines.append("")
    for index, row in enumerate(selected, start=1):
        lines.extend(
            [
                f"## Leaked example {index}",
                "",
                f"- Item: `{row['item_id']}`",
                f"- Rule: `{row['rule']}`",
                f"- Configuration: `{row['config']}`",
                f"- Question: {row['question']}",
                f"- Gold answer: {row['gold_answer']}",
                f"- Passage ID: `{row['leaking_passage_ids']}`",
                f"- Classification: `{row['leakage_status']}`",
                f"- Reason: {row['leakage_notes']}",
                f"- Leaking sentence: {row['context_excerpt']}",
                "",
            ]
        )
    return "\n".join(lines) + "\n"


def render_clean_examples(
    context_rows: Sequence[dict[str, Any]],
    limit: int = 10,
) -> str:
    clean_rows = [
        row
        for row in context_rows
        if row["rule"] == "new"
        and row["leakage_status"] == "clean"
        and row["context"].strip()
    ]
    clean_rows.sort(
        key=lambda row: (
            CONFIG_NAMES.index(row["config"]),
            row["item_id"],
        )
    )
    seen: set[str] = set()
    selected: list[dict[str, Any]] = []
    for row in clean_rows:
        if row["item_id"] in seen:
            continue
        seen.add(row["item_id"])
        selected.append(row)
        if len(selected) >= limit:
            break
    lines = [
        "# Phase 5.1 clean examples",
        "",
        "Clean contexts under the stronger hidden-set exclusion rule.",
        "",
    ]
    if not selected:
        lines.append("No clean examples were found.")
        return "\n".join(lines) + "\n"
    if len(selected) < limit:
        lines.append(
            f"Only {len(selected)} unique clean examples were available; "
            "no examples were fabricated."
        )
        lines.append("")
    for index, row in enumerate(selected, start=1):
        lines.extend(
            [
                f"## Clean example {index}",
                "",
                f"- Item: `{row['item_id']}`",
                f"- Configuration: `{row['config']}`",
                f"- Question: {row['question']}",
                f"- Gold answer: {row['gold_answer']}",
                f"- Passage ID: `{row['retrieved_passage_ids'][:1]}`",
                f"- Classification: `{row['leakage_status']}`",
                f"- Reason: {row['leakage_notes']}",
                f"- Clean-context evidence: {row['context_excerpt']}",
                "",
            ]
        )
    return "\n".join(lines) + "\n"


def render_report(
    *,
    item_rows: Sequence[dict[str, Any]],
    context_rows: Sequence[dict[str, Any]],
    rates: dict[str, Any],
    hidden_sets: dict[str, Any],
    exclusion_rows: Sequence[dict[str, Any]],
    duplicate_groups: dict[str, list[str]],
    cost_payload: dict[str, Any],
) -> str:
    old = rates["rules"]["old"]
    new = rates["rules"]["new"]
    lines = [
        "# Phase 5.1 comprehensive removed-evidence leakage audit",
        "",
        f"- Generated at: `{utc_now()}`",
        f"- Experiment version: `{EXPERIMENT_VERSION}`",
        f"- Removed-evidence rows audited: {len(item_rows)}",
        f"- Unique removed-evidence IDs: {rates['unique_removed_ids']}",
        f"- Eligible items: {rates['eligible_items']}",
        f"- Excluded items (>25 hidden passages): {rates['excluded_items']}",
        f"- Duplicate-ID groups: {len(duplicate_groups)}",
        "",
        "## Method",
        "",
        "- Hidden set A: original `removed_evidence_ids` (article-level gold "
        "references in the frozen dataset).",
        "- Hidden set B: every corpus parent passage sharing the removed "
        "article ID.",
        "- Hidden set C: every parent passage containing the normalized gold "
        "answer plus at least one rare question term.",
        f"- Rare terms: `RARE_DF_RATIO={RARE_DF_RATIO}` with a maximum of "
        f"{RARE_TERM_CAP} terms; corpus DF limit is "
        f"`{hidden_sets['rare_terms']['df_limit']}`.",
        f"- Hidden set D: top-{DENSE_TOP_N} dense neighbors of the gold "
        f"article, keeping cosine >= `{COSINE_THRESHOLD}`.",
        "- Dense score: L2-normalized e5-small embeddings, FAISS inner "
        "product (therefore cosine), parent score is the maximum over its "
        "unit chunks, matching Phase 3 retrieval.",
        f"- Hidden passages are filtered before top-k and before M0/M1/M2 "
        f"context construction. Final compression budget: `{FINAL_BUDGET}` "
        "o200k tokens.",
        "- Contexts are audited with the existing deterministic "
        "`phase5_semantic_audit.semantic_analyze_leakage` implementation; "
        "no paid LLM call or new model answer is used.",
        "",
        "## Leakage classification",
        "",
        "- `direct_leakage`: an original removed ID is in the retrieved "
        "context.",
        "- `alternate_leakage`: the normalized gold answer is present, or all "
        "answer terms (including spelling/numeric variants) are present.",
        "- `ambiguous`: only some answer terms are present; human review "
        "required.",
        "- `clean`: no required answer term or exact gold phrase is present.",
        "",
        "## Hidden-set sizes",
        "",
        f"- Minimum: {hidden_sets['summary']['min']}",
        f"- Median: {hidden_sets['summary']['median']}",
        f"- Maximum: {hidden_sets['summary']['max']}",
        f"- Items over {MAX_HIDDEN_PASSAGES}: {rates['excluded_items']}",
        "",
        "## Old-rule versus new-rule rates",
        "",
        "Both rates use the same eligible-item denominator.",
        "",
        "| Rule | Eligible | Clean | Leaked | Ambiguous | Leakage rate | "
        "Ambiguous rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| old (exact removed IDs) | {old['eligible_items']} | "
        f"{old['clean']} | {old['leaked']} | {old['ambiguous']} | "
        f"{old['leakage_rate']:.4f} | {old['ambiguous_rate']:.4f} |",
        f"| new (hidden set A-D) | {new['eligible_items']} | "
        f"{new['clean']} | {new['leaked']} | {new['ambiguous']} | "
        f"{new['leakage_rate']:.4f} | {new['ambiguous_rate']:.4f} |",
        "",
        "## Configuration-specific leakage rates",
        "",
        "| Rule | Config | Contexts | Clean | Leaked | Ambiguous | "
        "Leakage rate |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for rule in ("old", "new"):
        for config in CONFIG_NAMES:
            row = rates["rules"][rule]["configs"][config]
            lines.append(
                f"| {rule} | {config} | {row['contexts']} | "
                f"{row['clean']} | {row['leaked']} | {row['ambiguous']} | "
                f"{row['leakage_rate']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## Excluded items",
            "",
        ]
    )
    if exclusion_rows:
        for row in exclusion_rows:
            lines.append(
                f"- `{row['item_id']}`: {row['hidden_passage_count']} "
                "hidden passages"
            )
    else:
        lines.append("- None")
    lines.extend(
        [
            "",
            "## Duplicate removed IDs",
            "",
        ]
    )
    if duplicate_groups:
        for removed_id, item_ids in sorted(duplicate_groups.items()):
            lines.append(
                f"- `{removed_id}`: {len(item_ids)} rows "
                f"({', '.join(item_ids)})"
            )
    else:
        lines.append("- None")
    lines.extend(
        [
            "",
            "## Cost discrepancy resolution",
            "",
            f"- `{V2_CONFIG.relative_to(PROJECT_ROOT)}` retains "
            f"`corrected_cost_within_cap.observed = "
            f"{cost_payload['historical_discrepancy']['config_observed']}`.",
            f"- Authoritative source: `{V2_COST.relative_to(PROJECT_ROOT)}` "
            f"`actual.corrected_cost_usd_est = "
            f"{cost_payload['historical_discrepancy']['authoritative_cost']}`.",
            f"- The same value appears in `{V2_STATE.relative_to(PROJECT_ROOT)}` "
            "and the historical semantic audit report.",
            f"- Recomputed fresh-call cost from "
            f"`{V2_RESULTS.relative_to(PROJECT_ROOT)}`: "
            f"{cost_payload['historical_discrepancy']['recomputed_from_results']}.",
            "- Cause: the v2 cost recomputation updated cost/state/report but "
            "left the config data-integrity check's pre-recompute observed "
            "value in place.",
            "- No historical report or config was modified.",
            "",
            "## Cost and LLM use",
            "",
            f"- Paid LLM calls: {cost_payload['paid_llm_calls']}",
            f"- Estimated new spend: ${cost_payload['estimated_cost_usd']:.6f}",
            "- Semantic classification is deterministic; no approval gate was "
            "triggered.",
            "",
            "## Outputs",
            "",
            "- `phase5_1_item_audit.csv`",
            "- `phase5_1_hidden_sets.json`",
            "- `phase5_1_retrieval_audit.csv`",
            "- `phase5_1_context_audit.csv`",
            "- `phase5_1_leakage_rates.json`",
            "- `phase5_1_exclusion_list.csv`",
            "- `phase5_1_reclassification_list.csv`",
            "- `phase5_1_ambiguous_review.csv`",
            "- `phase5_1_leaked_examples.md`",
            "- `phase5_1_clean_examples.md`",
            "- `phase5_1_report.md`",
            "- `phase5_1_cost_estimate.json`",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def recompute_v2_fresh_cost() -> tuple[float, float, int]:
    csv.field_size_limit(sys.maxsize)
    with V2_RESULTS.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    fresh = [row for row in rows if row.get("reuse_mode") == "fresh_api"]
    total = sum(float(row.get("cost_usd_est") or 0.0) for row in fresh)
    cost_payload = json.loads(V2_COST.read_text(encoding="utf-8"))
    authoritative = float(
        cost_payload["actual"]["corrected_cost_usd_est"]
    )
    return round(total, 10), round(authoritative, 10), len(fresh)


def build_cost_estimate() -> dict[str, Any]:
    recomputed, authoritative, fresh_calls = recompute_v2_fresh_cost()
    config = json.loads(V2_CONFIG.read_text(encoding="utf-8"))
    config_observed = None
    for check in config.get("data_integrity", {}).get("checks", []):
        if check.get("check") == "corrected_cost_within_cap":
            config_observed = check.get("observed")
            break
    return {
        "experiment_version": EXPERIMENT_VERSION,
        "generated_at_utc": utc_now(),
        "semantic_classifier": (
            "experiments/phase5_semantic_audit.py::"
            "semantic_analyze_leakage"
        ),
        "semantic_classifier_requires_llm": False,
        "paid_llm_calls": 0,
        "estimated_cost_usd": 0.0,
        "approval_required": False,
        "prompt_saved": False,
        "cache_hit_estimate": None,
        "local_models": [
            "intfloat/multilingual-e5-small (embeddings)",
            "o200k_base (token counting/truncation)",
        ],
        "historical_discrepancy": {
            "config_path": str(V2_CONFIG.relative_to(PROJECT_ROOT)),
            "config_observed": config_observed,
            "authoritative_path": str(V2_COST.relative_to(PROJECT_ROOT)),
            "authoritative_cost": authoritative,
            "report_path": str(V2_REPORT.relative_to(PROJECT_ROOT)),
            "state_path": str(V2_STATE.relative_to(PROJECT_ROOT)),
            "recomputed_from_results": recomputed,
            "fresh_api_calls": fresh_calls,
            "cause": (
                "phase5_corrected_config.json data_integrity check kept the "
                "pre-recompute observed cost after the v2 cost payload was "
                "corrected; cost JSON, state, and report were recomputed."
            ),
            "resolution": (
                "Treat phase5_corrected_cost.json/report/state as "
                "authoritative; no historical file was modified."
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rows = load_removed_rows()
    if args.limit:
        rows = rows[: args.limit]
    print(f"[load] removed rows={len(rows)}")
    corpus = build_corpus_index()
    print(
        f"[corpus] passages={len(corpus.parent_texts)} "
        f"articles={len(corpus.article_to_passages)} "
        f"rare_limit={corpus.rare_limit}"
    )
    e5, o200k = load_embedders()
    print("[models] e5-small and o200k ready")

    duplicate_groups = duplicate_removed_id_groups(rows)

    rare_terms_by_item: dict[str, list[str]] = {}
    gold_texts: list[str] = []
    for row in rows:
        rare_terms = rare_terms_for_question(
            row["question"], corpus.df, corpus.rare_limit
        )
        rare_terms_by_item[row["source_record_id"]] = rare_terms
        removed_ids = parse_id_list(row.get("removed_evidence_ids"))
        passages: list[str] = []
        for removed_id in removed_ids:
            passages.extend(
                corpus.article_to_passages.get(article_id(removed_id), [])
            )
        gold_text = " ".join(
            corpus.parent_texts[passage_id]
            for passage_id in unique_sorted(passages)
        )
        gold_texts.append(E5_PASSAGE_PREFIX + gold_text)
    gold_vectors = e5.embed(gold_texts)
    print(f"[dense] gold vectors={gold_vectors.shape}")

    unit_emb = np.load(UNITS_EMB).astype(np.float32)
    index, _ = build_dense_index()
    _, _, _, pidx = build_units_and_parent_index()

    hidden_sets: dict[str, Any] = {}
    item_rows: list[dict[str, Any]] = []
    exclusion_rows: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        item_id = row["source_record_id"]
        removed_ids = parse_id_list(row.get("removed_evidence_ids"))
        excluded_article = (
            article_id(removed_ids[0]) if removed_ids else ""
        )
        dense_candidates = dense_candidates_for_gold(
            gold_vectors[row_index],
            index,
            pidx,
            excluded_article,
        )
        hidden = build_hidden_set(
            row,
            corpus,
            rare_terms_by_item[item_id],
            dense_candidates,
        )
        hidden_sets[item_id] = {
            "question": row["question"],
            "gold_answer": row["answer"],
            "removed_evidence_ids": removed_ids,
            "duplicate_id_group": (
                removed_ids[0]
                if removed_ids and removed_ids[0] in duplicate_groups
                else ""
            ),
            **hidden,
        }
        item_rows.append(
            {
                "item_id": item_id,
                "question": row["question"],
                "gold_answer": row["answer"],
                "removed_evidence_ids": json.dumps(
                    removed_ids, ensure_ascii=False
                ),
                "duplicate_id_group": hidden_sets[item_id][
                    "duplicate_id_group"
                ],
                "A_gold_id_count": len(hidden["A_original_gold_ids"]),
                "A_passage_count": len(hidden["A_passages"]),
                "B_same_article_count": len(
                    hidden["B_same_article_passages"]
                ),
                "C_answer_rare_count": len(
                    hidden["C_answer_plus_rare_passages"]
                ),
                "D_neighbor_count": len(hidden["D_dense_neighbors"]),
                "hidden_passage_count": hidden["hidden_passage_count"],
                "eligible": hidden["eligible"],
                "exclusion_reason": hidden["exclusion_reason"],
                "old_item_status": "",
                "new_item_status": "",
                "old_top5_status": "",
                "new_top5_status": "",
                "old_top10_status": "",
                "new_top10_status": "",
                "old_leaked_configs": "",
                "new_leaked_configs": "",
                "old_ambiguous_configs": "",
                "new_ambiguous_configs": "",
                "notes": "",
            }
        )
        if not hidden["eligible"]:
            exclusion_rows.append(
                {
                    "item_id": item_id,
                    "question": row["question"],
                    "gold_answer": row["answer"],
                    "removed_evidence_ids": json.dumps(
                        removed_ids, ensure_ascii=False
                    ),
                    "A_count": len(hidden["A_passages"]),
                    "B_count": len(hidden["B_same_article_passages"]),
                    "C_count": len(
                        hidden["C_answer_plus_rare_passages"]
                    ),
                    "D_count": len(hidden["D_dense_neighbors"]),
                    "hidden_passage_count": hidden[
                        "hidden_passage_count"
                    ],
                    "hidden_passage_ids": json.dumps(
                        hidden["hidden_passage_ids"], ensure_ascii=False
                    ),
                    "reason": hidden["exclusion_reason"],
                }
            )
    print(
        f"[hidden] eligible={sum(row['eligible'] for row in item_rows)} "
        f"excluded={len(exclusion_rows)}"
    )

    eligible_rows = [
        row for row in rows
        if hidden_sets[row["source_record_id"]]["eligible"]
    ]
    query_rows = [
        {
            "question_id": row["source_record_id"],
            "question": row["question"],
        }
        for row in eligible_rows
    ]
    query_vectors = e5.embed(
        [E5_QUERY_PREFIX + row["question"] for row in eligible_rows]
    )
    full_rankings = dense_rankings(
        index,
        unit_emb,
        pidx,
        query_vectors,
        query_rows,
        top_k=None,
        full_search=True,
    )
    print(f"[retrieval] full rankings={len(full_rankings)}")

    retrieval_rows: list[dict[str, Any]] = []
    context_rows: list[dict[str, Any]] = []
    item_by_id = {row["source_record_id"]: row for row in rows}
    for row_index, row in enumerate(eligible_rows):
        item_id = row["source_record_id"]
        removed_ids = parse_id_list(row.get("removed_evidence_ids"))
        old_excluded = set(removed_ids)
        new_excluded = set(hidden_sets[item_id]["hidden_passage_ids"])
        ranking = full_rankings[item_id]
        qvec = query_vectors[row_index]
        for rule, excluded in (
            ("old", old_excluded),
            ("new", new_excluded),
        ):
            for k in (5, 10):
                retrieved, filtered_count, first_rank = apply_exclusion(
                    ranking, excluded, k
                )
                hidden_in_topk = sorted(
                    set(retrieved) & new_excluded, key=parent_sort_key
                )
                retrieval_rows.append(
                    {
                        "item_id": item_id,
                        "rule": rule,
                        "k": k,
                        "retrieved_passage_ids": json.dumps(
                            retrieved, ensure_ascii=False
                        ),
                        "filtered_hidden_count": filtered_count,
                        "first_hidden_rank": (
                            "" if first_rank is None else first_rank
                        ),
                        "hidden_ids_in_topk": json.dumps(
                            hidden_in_topk, ensure_ascii=False
                        ),
                        "full_ranking_depth": len(ranking),
                    }
                )
                passages = [
                    corpus.parent_texts[passage_id]
                    for passage_id in retrieved
                ]
                contexts = build_contexts_for_k(
                    passages,
                    qvec,
                    e5,
                    o200k,
                    k,
                    FINAL_BUDGET,
                )
                for config, method, spec_k, budget in CONFIG_SPECS:
                    if spec_k != k:
                        continue
                    context = contexts[method]
                    leakage = semantic_analyze_leakage(
                        "removed_evidence",
                        config,
                        context,
                        row["answer"],
                        row["question"],
                        removed_ids,
                        any(
                            passage_id in removed_ids
                            for passage_id in retrieved
                        ),
                    )
                    present_terms = leakage.get("present_terms", [])
                    leaking_ids = (
                        evidence_passage_ids(
                            row,
                            retrieved,
                            corpus.parent_texts,
                            present_terms,
                        )
                        if leakage["status"] in LEAKED_STATUSES
                        or leakage["status"] == "ambiguous"
                        else []
                    )
                    context_rows.append(
                        {
                            "item_id": item_id,
                            "rule": rule,
                            "config": config,
                            "method": method,
                            "k": k,
                            "budget_o200k": (
                                "" if budget is None else budget
                            ),
                            "question": row["question"],
                            "gold_answer": row["answer"],
                            "retrieved_passage_ids": json.dumps(
                                retrieved, ensure_ascii=False
                            ),
                            "context_tokens_o200k": o200k.count(context),
                            "leakage_status": leakage["status"],
                            "leakage_notes": leakage["notes"],
                            "gold_in_context": leakage["gold_in_context"],
                            "present_terms": json.dumps(
                                present_terms, ensure_ascii=False
                            ),
                            "missing_terms": json.dumps(
                                leakage.get("missing_terms", []),
                                ensure_ascii=False,
                            ),
                            "leaking_passage_ids": json.dumps(
                                leaking_ids, ensure_ascii=False
                            ),
                            "ambiguous_passage_ids": json.dumps(
                                leaking_ids
                                if leakage["status"] == "ambiguous"
                                else [],
                                ensure_ascii=False,
                            ),
                            "hidden_ids_in_topk": json.dumps(
                                hidden_in_topk, ensure_ascii=False
                            ),
                            "removed_ids_in_topk": json.dumps(
                                sorted(
                                    set(retrieved) & set(removed_ids),
                                    key=parent_sort_key,
                                ),
                                ensure_ascii=False,
                            ),
                            "context_excerpt": sentence_excerpt(
                                context,
                                row["answer"],
                                present_terms
                                or hidden_sets[item_id]["rare_terms"],
                            ),
                            "context": context,
                        }
                    )
    print(f"[contexts] rows={len(context_rows)}")

    item_rows_by_id = {row["item_id"]: row for row in item_rows}
    for item_id, item_row in item_rows_by_id.items():
        if not item_row["eligible"]:
            continue
        for rule in ("old", "new"):
            rule_rows = [
                row
                for row in context_rows
                if row["item_id"] == item_id and row["rule"] == rule
            ]
            statuses = [row["leakage_status"] for row in rule_rows]
            item_row[f"{rule}_item_status"] = worst_status(statuses)
            for label, configs in (
                ("top5", TOP5_CONFIGS),
                ("top10", TOP10_CONFIGS),
            ):
                subset = [
                    row["leakage_status"]
                    for row in rule_rows
                    if row["config"] in configs
                ]
                item_row[f"{rule}_{label}_status"] = worst_status(subset)
            item_row[f"{rule}_leaked_configs"] = json.dumps(
                [
                    row["config"]
                    for row in rule_rows
                    if is_leaked(row["leakage_status"])
                ],
                ensure_ascii=False,
            )
            item_row[f"{rule}_ambiguous_configs"] = json.dumps(
                [
                    row["config"]
                    for row in rule_rows
                    if is_ambiguous(row["leakage_status"])
                ],
                ensure_ascii=False,
            )

    item_rows = [item_rows_by_id[row["source_record_id"]] for row in rows]

    old_rates = item_status_rates(item_rows, "old_item_status")
    new_rates = item_status_rates(item_rows, "new_item_status")
    for rule, rates in (("old", old_rates), ("new", new_rates)):
        rates["configs"] = {
            config: context_status_counts(context_rows, rule, config=config)
            for config in CONFIG_NAMES
        }
        rates["top5"] = context_status_counts(
            context_rows, rule, k=5
        )
        rates["top10"] = context_status_counts(
            context_rows, rule, k=10
        )
        rates["top5_configs"] = {
            config: context_status_counts(
                context_rows, rule, config=config, k=5
            )
            for config in TOP5_CONFIGS
        }
        rates["top10_configs"] = {
            config: context_status_counts(
                context_rows, rule, config=config, k=10
            )
            for config in TOP10_CONFIGS
        }

    hidden_counts = [
        item["hidden_passage_count"]
        for item in hidden_sets.values()
    ]
    hidden_summary = {
        "min": min(hidden_counts),
        "median": float(np.median(hidden_counts)),
        "max": max(hidden_counts),
        "mean": round(float(np.mean(hidden_counts)), 4),
        "over_25": sum(
            count > MAX_HIDDEN_PASSAGES for count in hidden_counts
        ),
    }
    hidden_sets_payload = {
        "experiment_version": EXPERIMENT_VERSION,
        "generated_at_utc": utc_now(),
        "cosine_threshold": COSINE_THRESHOLD,
        "cosine_method": (
            "L2-normalized multilingual-e5-small embeddings; FAISS "
            "IndexFlatIP dot product; parent score is max over its units"
        ),
        "dense_top_n": DENSE_TOP_N,
        "max_hidden_passages": MAX_HIDDEN_PASSAGES,
        "rare_terms": {
            "df_ratio": RARE_DF_RATIO,
            "df_limit": corpus.rare_limit,
            "max_terms": RARE_TERM_CAP,
        },
        "summary": hidden_summary,
        "items": hidden_sets,
    }

    rates_payload = {
        "experiment_version": EXPERIMENT_VERSION,
        "generated_at_utc": utc_now(),
        "total_rows": len(item_rows),
        "unique_removed_ids": len(
            {
                removed_id
                for row in rows
                for removed_id in parse_id_list(
                    row.get("removed_evidence_ids")
                )
            }
        ),
        "eligible_items": sum(row["eligible"] for row in item_rows),
        "excluded_items": len(exclusion_rows),
        "excluded_item_ids": [
            row["item_id"] for row in exclusion_rows
        ],
        "duplicate_id_groups": duplicate_groups,
        "denominator_policy": (
            "eligible items only; identical denominator for old and new rules"
        ),
        "rules": {
            "old": old_rates,
            "new": new_rates,
        },
    }

    reclassification_rows: list[dict[str, Any]] = []
    old_by_key = {
        (row["item_id"], row["config"]): row
        for row in context_rows
        if row["rule"] == "old"
    }
    new_by_key = {
        (row["item_id"], row["config"]): row
        for row in context_rows
        if row["rule"] == "new"
    }
    for key in sorted(old_by_key, key=lambda value: (value[0], CONFIG_NAMES.index(value[1]))):
        old_row = old_by_key[key]
        new_row = new_by_key[key]
        if old_row["leakage_status"] == new_row["leakage_status"]:
            continue
        reclassification_rows.append(
            {
                "item_id": old_row["item_id"],
                "config": old_row["config"],
                "old_status": old_row["leakage_status"],
                "new_status": new_row["leakage_status"],
                "change_type": (
                    f"{old_row['leakage_status']}_to_"
                    f"{new_row['leakage_status']}"
                ),
                "old_retrieved_passage_ids": old_row[
                    "retrieved_passage_ids"
                ],
                "new_retrieved_passage_ids": new_row[
                    "retrieved_passage_ids"
                ],
                "reason": new_row["leakage_notes"],
            }
        )

    ambiguous_rows = [
        {
            "review_id": f"ambiguous_{index:04d}",
            "item_id": row["item_id"],
            "config": row["config"],
            "rule": row["rule"],
            "status": row["leakage_status"],
            "question": row["question"],
            "gold_answer": row["gold_answer"],
            "present_terms": row["present_terms"],
            "missing_terms": row["missing_terms"],
            "ambiguous_passage_ids": row["ambiguous_passage_ids"],
            "context_excerpt": row["context_excerpt"],
            "notes": row["leakage_notes"],
        }
        for index, row in enumerate(
            (
                row
                for row in context_rows
                if row["leakage_status"] == "ambiguous"
            ),
            start=1,
        )
    ]

    cost_payload = build_cost_estimate()

    write_csv(RESULTS_DIR / "phase5_1_item_audit.csv", item_rows, ITEM_FIELDS)
    write_json(
        RESULTS_DIR / "phase5_1_hidden_sets.json",
        hidden_sets_payload,
    )
    write_csv(
        RESULTS_DIR / "phase5_1_retrieval_audit.csv",
        retrieval_rows,
        RETRIEVAL_FIELDS,
    )
    write_csv(
        RESULTS_DIR / "phase5_1_context_audit.csv",
        context_rows,
        CONTEXT_FIELDS,
    )
    write_json(
        RESULTS_DIR / "phase5_1_leakage_rates.json",
        rates_payload,
    )
    write_csv(
        RESULTS_DIR / "phase5_1_exclusion_list.csv",
        exclusion_rows,
        EXCLUSION_FIELDS,
    )
    write_csv(
        RESULTS_DIR / "phase5_1_reclassification_list.csv",
        reclassification_rows,
        RECLASSIFICATION_FIELDS,
    )
    write_csv(
        RESULTS_DIR / "phase5_1_ambiguous_review.csv",
        ambiguous_rows,
        AMBIGUOUS_FIELDS,
    )
    (RESULTS_DIR / "phase5_1_leaked_examples.md").write_text(
        render_leaked_examples(context_rows),
        encoding="utf-8",
    )
    (RESULTS_DIR / "phase5_1_clean_examples.md").write_text(
        render_clean_examples(context_rows),
        encoding="utf-8",
    )
    (RESULTS_DIR / "phase5_1_report.md").write_text(
        render_report(
            item_rows=item_rows,
            context_rows=context_rows,
            rates=rates_payload,
            hidden_sets=hidden_sets_payload,
            exclusion_rows=exclusion_rows,
            duplicate_groups=duplicate_groups,
            cost_payload=cost_payload,
        ),
        encoding="utf-8",
    )
    write_json(
        RESULTS_DIR / "phase5_1_cost_estimate.json",
        cost_payload,
    )

    summary = {
        "elapsed_seconds": round(time.time() - started, 2),
        "removed_rows": len(item_rows),
        "unique_removed_ids": rates_payload["unique_removed_ids"],
        "eligible_items": rates_payload["eligible_items"],
        "excluded_items": rates_payload["excluded_items"],
        "duplicate_id_groups": len(duplicate_groups),
        "old_leakage_rate": old_rates["leakage_rate"],
        "new_leakage_rate": new_rates["leakage_rate"],
        "old_leaked": old_rates["leaked"],
        "new_leaked": new_rates["leaked"],
        "old_ambiguous": old_rates["ambiguous"],
        "new_ambiguous": new_rates["ambiguous"],
        "paid_llm_calls": cost_payload["paid_llm_calls"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[done] outputs written to {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
