from __future__ import annotations

from collections import Counter

import experiments.phase5_1_comprehensive_audit as audit


def _corpus(
    parent_texts: dict[str, str],
    article_to_passages: dict[str, list[str]],
    doc_terms: dict[str, frozenset[str]] | None = None,
    compact_texts: dict[str, str] | None = None,
) -> audit.CorpusIndex:
    return audit.CorpusIndex(
        parent_texts=parent_texts,
        article_to_passages=article_to_passages,
        passage_order=list(parent_texts),
        doc_terms=doc_terms or {},
        compact_texts=compact_texts or {},
        df=Counter(),
        rare_limit=509,
    )


def test_hidden_set_includes_same_article_and_dense_neighbors() -> None:
    corpus = _corpus(
        {
            "a#0": "gold zero",
            "a#1": "gold one",
            "b#0": "neighbor",
            "c#0": "other",
        },
        {"a": ["a#0", "a#1"], "b": ["b#0"], "c": ["c#0"]},
    )
    item = {
        "source_record_id": "item-1",
        "answer": "উত্তর",
        "removed_evidence_ids": "a",
    }

    hidden = audit.build_hidden_set(
        item,
        corpus,
        rare_terms=[],
        dense_candidates=[("b#0", 0.99), ("c#0", 0.90)],
    )

    assert hidden["B_same_article_passages"] == ["a#0", "a#1"]
    assert hidden["D_dense_neighbors"] == [
        {"passage_id": "b#0", "cosine": 0.99},
        {"passage_id": "c#0", "cosine": 0.9},
    ]
    assert hidden["hidden_passage_ids"] == ["a#0", "a#1", "b#0", "c#0"]
    assert hidden["eligible"] is True


def test_hidden_set_includes_answer_plus_rare_term() -> None:
    corpus = _corpus(
        {
            "a#0": "gold",
            "b#0": "এখানে উত্তর আছে",
            "b#1": "শুধু বিরল শব্দ",
            "b#2": "উত্তর কিন্তু বিরল শব্দ নেই",
        },
        {"a": ["a#0"], "b": ["b#0", "b#1", "b#2"]},
        doc_terms={
            "a#0": frozenset(),
            "b#0": frozenset({"বিরল"}),
            "b#1": frozenset({"বিরল"}),
            "b#2": frozenset(),
        },
        compact_texts={
            "a#0": audit.compact("gold"),
            "b#0": audit.compact("এখানে উত্তর আছে"),
            "b#1": audit.compact("শুধু বিরল শব্দ"),
            "b#2": audit.compact("উত্তর কিন্তু বিরল শব্দ নেই"),
        },
    )
    item = {
        "source_record_id": "item-2",
        "answer": "উত্তর",
        "removed_evidence_ids": "a",
    }

    hidden = audit.build_hidden_set(
        item,
        corpus,
        rare_terms=["বিরল"],
        dense_candidates=[],
    )

    assert hidden["C_answer_plus_rare_passages"] == ["b#0"]
    assert "b#0" in hidden["hidden_passage_ids"]
    assert "b#1" not in hidden["hidden_passage_ids"]
    assert "b#2" not in hidden["hidden_passage_ids"]


def test_dense_neighbors_respect_threshold_and_top_n() -> None:
    candidates = [
        ("a#0", 0.99),
        ("b#0", 0.90),
        ("c#0", 0.88),
        ("d#0", 0.87),
    ]

    assert audit.filter_dense_neighbors(candidates) == [
        ("a#0", 0.99),
        ("b#0", 0.9),
        ("c#0", 0.88),
    ]
    assert audit.filter_dense_neighbors(candidates, top_n=2) == [
        ("a#0", 0.99),
        ("b#0", 0.9),
    ]


def test_hidden_set_over_25_passages_is_excluded() -> None:
    passages = [f"a#{index}" for index in range(26)]
    corpus = _corpus(
        {passage_id: passage_id for passage_id in passages},
        {"a": passages},
    )
    item = {
        "source_record_id": "item-3",
        "answer": "উত্তর",
        "removed_evidence_ids": "a",
    }

    hidden = audit.build_hidden_set(
        item,
        corpus,
        rare_terms=[],
        dense_candidates=[],
    )

    assert hidden["hidden_passage_count"] == 26
    assert hidden["eligible"] is False
    assert hidden["exclusion_reason"] == "hidden_passages_gt_25"


def test_item_status_rates_use_eligible_denominator_for_both_rules() -> None:
    rows = [
        {"eligible": True, "old_item_status": "alternate_leakage"},
        {"eligible": True, "old_item_status": "ambiguous"},
        {"eligible": True, "old_item_status": "clean"},
        {"eligible": True, "old_item_status": "clean"},
        {"eligible": False, "old_item_status": "alternate_leakage"},
    ]

    old = audit.item_status_rates(rows, "old_item_status")

    assert old["eligible_items"] == 4
    assert old["leaked"] == 1
    assert old["ambiguous"] == 1
    assert old["clean"] == 2
    assert old["leakage_rate"] == 0.25

    for row in rows:
        row["new_item_status"] = (
            "clean" if row["eligible"] else "alternate_leakage"
        )
    new = audit.item_status_rates(rows, "new_item_status")

    assert new["eligible_items"] == old["eligible_items"]
    assert new["leaked"] == 0
    assert new["leakage_rate"] == 0.0


def test_context_status_counts_separates_leaked_ambiguous_and_clean() -> None:
    rows = [
        {
            "rule": "old",
            "config": "C1_top5",
            "k": 5,
            "leakage_status": "alternate_leakage",
        },
        {
            "rule": "old",
            "config": "C1_top5",
            "k": 5,
            "leakage_status": "clean",
        },
        {
            "rule": "old",
            "config": "C2_top5",
            "k": 5,
            "leakage_status": "ambiguous",
        },
        {
            "rule": "new",
            "config": "C1_top5",
            "k": 5,
            "leakage_status": "clean",
        },
    ]

    old_config = audit.context_status_counts(
        rows, "old", config="C1_top5", k=5
    )
    old_top5 = audit.context_status_counts(rows, "old", k=5)

    assert old_config["contexts"] == 2
    assert old_config["leaked"] == 1
    assert old_config["ambiguous"] == 0
    assert old_config["clean"] == 1
    assert old_config["leakage_rate"] == 0.5
    assert old_top5["contexts"] == 3
    assert old_top5["leaked"] == 1
    assert old_top5["ambiguous"] == 1
    assert old_top5["clean"] == 1


def test_duplicate_removed_id_groups() -> None:
    rows = [
        {"source_record_id": "item-1", "removed_evidence_ids": "a"},
        {"source_record_id": "item-2", "removed_evidence_ids": "a"},
        {"source_record_id": "item-3", "removed_evidence_ids": "b"},
        {
            "source_record_id": "item-4",
            "removed_evidence_ids": "c;c",
        },
    ]

    assert audit.duplicate_removed_id_groups(rows) == {
        "a": ["item-1", "item-2"],
    }


def test_semantic_classifier_marks_partial_terms_ambiguous() -> None:
    result = audit.semantic_analyze_leakage(
        "removed_evidence",
        "C1",
        "ইস্ট্রোজেন",
        "ইস্ট্রোজেন ও প্রজেস্টেরন",
        "ডিম্বাশয় থেকে কোন হরমোন নির্গত হয়?",
        ["tydi_ef98a8da82bd368b"],
        False,
    )

    assert result["status"] == "ambiguous"
    assert result["present_terms"] == ["ইস্ট্রোজেন"]
    assert result["missing_terms"] == ["প্রজেস্টেরন"]
