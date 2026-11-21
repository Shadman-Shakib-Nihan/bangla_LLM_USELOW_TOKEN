from __future__ import annotations

import json

from experiments.phase5_corrected import (
    BudgetGuard,
    CorrectedGeminiCallSpec,
    analyze_leakage,
    apply_exclusion,
    build_cost_payload,
    build_label_sheet_and_key,
    clean_removed_items,
    contaminated_removed_items,
    parse_id_list,
    reuse_gate_reason,
    sha256_text,
)


def _spec(**overrides) -> CorrectedGeminiCallSpec:
    values = {
        "model": "gemini-3.1-flash-lite",
        "prompt": "prompt",
        "item_id": "C:item:1",
        "config": "C1",
        "retrieved_ids": ("p1", "p2"),
        "context_hash": sha256_text("context"),
    }
    values.update(overrides)
    return CorrectedGeminiCallSpec(**values)


def test_apply_exclusion_removes_before_top_k() -> None:
    assert apply_exclusion(
        ["removed", "p1", "p2", "p3"], ["removed"], top_k=3
    ) == ["p1", "p2", "p3"]


def test_apply_exclusion_does_not_reintroduce_removed_ids() -> None:
    assert apply_exclusion(
        ["p1", "removed", "p2", "p3"], ["removed"], top_k=5
    ) == ["p1", "p2", "p3"]


def test_parse_id_list_supports_semicolon_and_comma() -> None:
    assert parse_id_list("a; b,c") == ["a", "b", "c"]
    assert parse_id_list("") == []


def test_corrected_cache_key_covers_versions_and_inputs() -> None:
    base = _spec()
    assert base.cache_key() == _spec().cache_key()
    variants = [
        _spec(experiment_version="other"),
        _spec(prompt_version="other"),
        _spec(exclusion_policy_version="other"),
        _spec(prompt="other"),
        _spec(retrieved_ids=("p1", "p3")),
        _spec(context_hash=sha256_text("other")),
        _spec(item_id="C:item:2"),
        _spec(config="C2"),
    ]
    assert all(variant.cache_key() != base.cache_key() for variant in variants)


def test_reuse_gate_accepts_identical_original_call() -> None:
    spec = _spec()
    original_result = {
        "cache_key": spec.base_cache_key(),
        "prompt_hash": sha256_text(spec.prompt),
        "retrieved_passage_ids": json.dumps(list(spec.retrieved_ids)),
        "model": spec.model,
        "temperature": spec.temperature,
        "seed": spec.seed,
        "thinking_budget": spec.thinking_budget,
        "max_output_tokens": spec.max_output_tokens,
        "response_text": "answer",
        "error": "",
    }
    original_context = {"prompt": spec.prompt, "context": "context"}
    original_cache = {"response_text": "answer"}
    assert (
        reuse_gate_reason(
            spec,
            "context",
            original_result,
            original_context,
            original_cache,
        )
        is None
    )


def test_reuse_gate_rejects_changed_context_or_retrieved_ids() -> None:
    spec = _spec()
    original_result = {
        "cache_key": spec.base_cache_key(),
        "prompt_hash": sha256_text(spec.prompt),
        "retrieved_passage_ids": json.dumps(list(spec.retrieved_ids)),
        "model": spec.model,
        "temperature": spec.temperature,
        "seed": spec.seed,
        "thinking_budget": spec.thinking_budget,
        "max_output_tokens": spec.max_output_tokens,
        "response_text": "answer",
        "error": "",
    }
    original_context = {"prompt": spec.prompt, "context": "context"}
    original_cache = {"response_text": "answer"}
    assert (
        reuse_gate_reason(
            spec,
            "different context",
            original_result,
            original_context,
            original_cache,
        )
        == "original_context_mismatch"
    )
    changed = dict(original_result)
    changed["retrieved_passage_ids"] = json.dumps(["p9"])
    assert (
        reuse_gate_reason(
            spec,
            "context",
            changed,
            original_context,
            original_cache,
        )
        == "retrieved_ids_mismatch"
    )


def test_leakage_direct() -> None:
    result = analyze_leakage(
        "removed_evidence",
        "C1",
        "some context",
        "উর্মিয়া হ্রদের শাহি",
        "হালাকু খান কোন দ্বীপে মারা গিয়েছিলেন?",
        ["tydi_6b51bb64c7457c7e"],
        True,
    )
    assert result["status"] == "direct_leakage"


def test_leakage_exact() -> None:
    result = analyze_leakage(
        "removed_evidence",
        "C1",
        "১২৬৫ সালে হালাকু খান উর্মিয়া হ্রদের শাহি দ্বীপে মারা যান।",
        "উর্মিয়া হ্রদের শাহি",
        "হালাকু খান কোন দ্বীপে মারা গিয়েছিলেন?",
        ["tydi_6b51bb64c7457c7e"],
        False,
    )
    assert result["status"] == "exact_answer_leakage"


def test_leakage_semantic_bangla_number_variant() -> None:
    result = analyze_leakage(
        "removed_evidence",
        "C1",
        "ত্রিপুরা বর্তমানে আটটি জেলায় বিভক্ত।",
        "৮টি",
        "ত্রিপুরা রাজ্যের জেলার সংখ্যা কত?",
        ["tydi_71b2f5382061ba09"],
        False,
    )
    assert result["status"] == "semantic_leakage"


def test_leakage_semantic_spelling_variant() -> None:
    result = analyze_leakage(
        "removed_evidence",
        "C1",
        "ডিম্বাশয় থেকে ইস্ট্রোজেন ও প্রজেস্টেরন ক্ষরণ বন্ধ হয়ে যায়।",
        "ইস্ট্রোজেন ও প্রোজেস্টেরন",
        "ডিম্বাশয় থেকে কোন হরমোন নির্গত হয়?",
        ["tydi_ef98a8da82bd368b"],
        False,
    )
    assert result["status"] == "semantic_leakage"


def test_leakage_partial_distinctive_term() -> None:
    result = analyze_leakage(
        "removed_evidence",
        "C1",
        "এ দিনটি জন্মাষ্টমী নামে পরিচিত।",
        "ভাদ্রমাসের কৃষ্ণপক্ষের অষ্টমী (জন্মাষ্টমী) তিথিতে",
        "পুরাণ মতে শ্রীকৃষ্ণের জন্ম কবে হয়?",
        ["tydi_c1d9d356b094d796"],
        False,
    )
    assert result["status"] == "partial_overlap"


def test_leakage_clean_when_answer_term_is_only_a_substring() -> None:
    result = analyze_leakage(
        "removed_evidence",
        "C1",
        "সোরগাগতানি ছিলেন একজন কেরাইত শাহজাদি।",
        "উর্মিয়া হ্রদের শাহি",
        "হালাকু খান কোন দ্বীপে মারা গিয়েছিলেন?",
        ["tydi_6b51bb64c7457c7e"],
        False,
    )
    assert result["status"] == "clean"


def test_leakage_clean_when_only_question_topic_overlaps() -> None:
    result = analyze_leakage(
        "removed_evidence",
        "C1",
        "আইওএস হলো একটি মোবাইল অপারেটিং সিস্টেম।",
        "আইওএস ১২",
        "আই ফোনের সর্বাধুনিক মোবাইল অপারেটিং সিস্টেমটির নাম কী ?",
        ["tydi_64f62b874ed4e161"],
        False,
    )
    assert result["status"] == "clean"


def test_leakage_not_applicable_for_answerable_and_c0() -> None:
    assert (
        analyze_leakage(
            "answerable", "C1", "context", "gold", "question", [], False
        )["status"]
        == "not_applicable_answerable"
    )
    assert (
        analyze_leakage(
            "removed_evidence", "C0", "", "gold", "question", [], False
        )["status"]
        == "not_applicable_no_context"
    )


def test_removed_item_sets_use_corrected_leakage_status() -> None:
    rows = [
        {
            "item_id": "a",
            "config": "C1",
            "category": "removed_evidence",
            "leakage_status": "clean",
        },
        {
            "item_id": "b",
            "config": "C1",
            "category": "removed_evidence",
            "leakage_status": "semantic_leakage",
        },
        {
            "item_id": "a",
            "config": "C0",
            "category": "removed_evidence",
            "leakage_status": "not_applicable_no_context",
        },
    ]
    assert contaminated_removed_items(rows) == {"b"}
    assert clean_removed_items(rows) == {"a"}


def test_label_sheet_contains_context_text_not_hash() -> None:
    items = [
        {
            "source_record_id": "i1",
            "question": "q?",
            "answer": "a",
            "category": "answerable",
        }
    ]
    results = [
        {
            "item_id": "i1",
            "config": "C1",
            "response_text": "a",
            "gold_in_context": True,
            "leakage_status": "not_applicable_answerable",
            "original_leakage_status": "not_applicable_answerable",
            "removed_id_retrieved": False,
            "reuse_mode": "fresh_api",
        }
    ]
    sheet, key = build_label_sheet_and_key(
        items, results, {"i1": {"C0": "", "C1": "actual context"}}
    )
    assert sheet[0]["context_sent"] == "actual context"
    assert key[0]["hidden_gold_answer"] == "a"
    assert "config" not in sheet[0]


def test_cost_payload_counts_billable_changed_calls_even_when_cached() -> None:
    rows = [
        {
            "item_id": "i1",
            "config": "C1",
            "category": "removed_evidence",
            "reuse_mode": "reused_corrected_cache",
            "effective_input_changed": True,
            "prompt_tokens_api": 1000,
            "output_tokens_api": 100,
            "thinking_tokens_api": 0,
            "cost_usd_est": 0.0,
        },
        {
            "item_id": "i2",
            "config": "C1",
            "category": "answerable",
            "reuse_mode": "reused_original_cache",
            "effective_input_changed": False,
            "prompt_tokens_api": 9999,
            "output_tokens_api": 999,
            "thinking_tokens_api": 0,
            "cost_usd_est": 0.0,
        },
    ]
    payload = build_cost_payload(
        rows,
        BudgetGuard(cap=1.0),
        original_cumulative=0.5,
        corrected_cap=0.5,
        cache_count=2,
    )
    assert payload["actual"]["fresh_calls"] == 0
    assert payload["actual"]["billable_calls"] == 1
    assert payload["actual"]["corrected_cost_usd_est"] > 0
    assert payload["actual"]["cumulative_cost_usd_est"] > 0.5
