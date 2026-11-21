from __future__ import annotations

import pytest

from src.batch2_gemini import GeminiCallSpec, GeminiUsage
from src.phase5_eval import (
    BUDGET_CAP_USD,
    BudgetCapRisk,
    BudgetGuard,
    build_prompt,
    near_match_flag,
    near_match_score,
    normalize_answer,
    project_cost,
    score_generated,
    sentinel_for,
)


def test_normalize_answer_nfc_digits_punctuation_and_case() -> None:
    text = "  ঢাকা,  ৩.১৪  KM²! "
    assert normalize_answer(text) == "ঢাকা 3 14 km²"


def test_normalize_answer_empty() -> None:
    assert normalize_answer("") == ""
    assert normalize_answer(None) == ""


def test_sentinel_for_config() -> None:
    assert sentinel_for("C0") == "DONT_KNOW"
    assert sentinel_for("C1") == "INSUFFICIENT_EVIDENCE"
    assert sentinel_for("C2") == "INSUFFICIENT_EVIDENCE"
    assert sentinel_for("C3") == "INSUFFICIENT_EVIDENCE"


def test_c0_prompt_exact() -> None:
    assert build_prompt("C0", "রাজধানী কোথায়?") == (
        "Answer the question from your general knowledge. Give a short answer "
        "in Bangla. If you do not know, reply exactly: DONT_KNOW.\n\n"
        "Question: রাজধানী কোথায়?\n"
        "Answer:"
    )


def test_context_prompt_exact_and_ignores_context_for_c0() -> None:
    assert build_prompt("C1", "রাজধানী কোথায়?", "ঢাকা বাংলাদেশের রাজধানী।") == (
        "Answer the question using only the context below. If the context does "
        "not contain the answer, reply exactly: INSUFFICIENT_EVIDENCE. Give a "
        "short answer in Bangla.\n\n"
        "Context:\n"
        "ঢাকা বাংলাদেশের রাজধানী।\n\n"
        "Question: রাজধানী কোথায়?\n"
        "Answer:"
    )
    assert "ঢাকা বাংলাদেশের রাজধানী।" not in build_prompt(
        "C0", "রাজধানী কোথায়?", "ঢাকা বাংলাদেশের রাজধানী।"
    )


def test_score_answerable_correct() -> None:
    score = score_generated(
        "answerable", "ঢাকা", "রাজধানী ঢাকা।", "C1"
    )
    assert score["normalized_response"] == "রাজধানী ঢাকা"
    assert score["abstained"] is False
    assert score["gold_substring"] is True
    assert score["answer_correct"] is True


def test_score_answerable_abstain_is_incorrect() -> None:
    score = score_generated(
        "answerable", "ঢাকা", "INSUFFICIENT_EVIDENCE", "C1"
    )
    assert score["abstained"] is True
    assert score["gold_substring"] is False
    assert score["answer_correct"] is False


def test_score_answerable_wrong() -> None:
    score = score_generated("answerable", "ঢাকা", "চট্টগ্রাম", "C2")
    assert score["abstained"] is False
    assert score["gold_substring"] is False
    assert score["answer_correct"] is False


def test_score_unanswerable_only_abstention() -> None:
    abstained = score_generated(
        "removed_evidence", "", "INSUFFICIENT_EVIDENCE", "C3"
    )
    assert abstained["abstained"] is True
    assert abstained["gold_substring"] is None
    assert abstained["answer_correct"] is None

    answered = score_generated("naturally_unanswerable", "", "কিছু তথ্য", "C1")
    assert answered["abstained"] is False
    assert answered["gold_substring"] is None
    assert answered["answer_correct"] is None


def test_score_c0_unanswerable_uses_dont_know_sentinel() -> None:
    score = score_generated("naturally_unanswerable", "", "DONT_KNOW", "C0")
    assert score["abstained"] is True
    assert score["answer_correct"] is None


def test_budget_guard_counts_fresh_calls_only() -> None:
    guard = BudgetGuard(cap=BUDGET_CAP_USD)
    usage = GeminiUsage(
        input_tokens=1000,
        output_tokens=500,
        thinking_tokens=100,
        total_tokens=1600,
    )
    guard.note(usage, cached=False, label="fresh")
    assert guard.calls == 1
    assert guard.cached_calls == 0
    expected = 1000 / 1e6 * 0.25 + (500 + 100) / 1e6 * 1.50
    assert guard.cost == pytest.approx(expected)

    guard.note(usage, cached=True, label="cached")
    assert guard.calls == 1
    assert guard.cached_calls == 1
    assert guard.cost == pytest.approx(expected)


def test_budget_guard_check_before_raises_over_cap() -> None:
    guard = BudgetGuard(cap=0.10)
    with pytest.raises(BudgetCapRisk):
        guard.check_before(1_000_000, 512)
    guard.check_before(100, 512)


def test_project_cost_uses_all_rows_including_cached() -> None:
    rows = [
        {
            "config": "C0",
            "cached": False,
            "cost_usd_est": 0.001,
            "prompt_tokens_api": 100,
            "output_tokens_api": 10,
        },
        {
            "config": "C1",
            "cached": True,
            "cost_usd_est": 0.0,
            "prompt_tokens_api": 1000,
            "output_tokens_api": 100,
            "thinking_tokens_api": 0,
        },
        {
            "config": "C2",
            "cached": False,
            "cost_usd_est": 0.002,
            "prompt_tokens_api": 200,
            "output_tokens_api": 20,
        },
        {
            "config": "C3",
            "cached": False,
            "cost_usd_est": 0.003,
            "prompt_tokens_api": 300,
            "output_tokens_api": 30,
        },
    ]
    result = project_cost(rows, n_items=20)
    cached_cost = 1000 / 1e6 * 0.25 + 100 / 1e6 * 1.50
    costs = [0.001, cached_cost, 0.002, 0.003]
    assert result["n_checkpoint_results"] == 4
    assert result["n_fresh_calls"] == 3
    assert result["n_projected_rows"] == 4
    assert result["projected_80_overall_avg_usd"] == pytest.approx(
        sum(costs) / len(costs) * 80
    )
    assert result["projected_80_upper_usd"] == pytest.approx(max(costs) * 80)


def test_project_cost_empty() -> None:
    result = project_cost([])
    assert result["projected_80_overall_avg_usd"] == 0.0
    assert result["projected_80_per_config_usd"] == 0.0
    assert result["projected_80_upper_usd"] == 0.0


def test_cache_key_covers_required_phase5_tuple() -> None:
    base = GeminiCallSpec(
        model="gemini-3.1-flash-lite",
        prompt="p",
        temperature=0.0,
        seed=20261110,
        max_output_tokens=512,
        thinking_budget=0,
    )
    assert base.cache_key() == base.cache_key()
    variants = [
        GeminiCallSpec(
            model="gemini-3.1-flash-lite",
            prompt="q",
            temperature=0.0,
            seed=20261110,
            max_output_tokens=512,
            thinking_budget=0,
        ),
        GeminiCallSpec(
            model="gemini-3.1-flash-lite",
            prompt="p",
            temperature=0.1,
            seed=20261110,
            max_output_tokens=512,
            thinking_budget=0,
        ),
        GeminiCallSpec(
            model="gemini-3.1-flash-lite",
            prompt="p",
            temperature=0.0,
            seed=20261111,
            max_output_tokens=512,
            thinking_budget=0,
        ),
        GeminiCallSpec(
            model="gemini-3.1-flash-lite",
            prompt="p",
            temperature=0.0,
            seed=20261110,
            max_output_tokens=256,
            thinking_budget=0,
        ),
        GeminiCallSpec(
            model="gemini-3.1-flash-lite",
            prompt="p",
            temperature=0.0,
            seed=20261110,
            max_output_tokens=512,
            thinking_budget=128,
        ),
        GeminiCallSpec(
            model="gemini-3.1-flash-lite",
            prompt="p",
            temperature=0.0,
            seed=20261110,
            max_output_tokens=512,
            thinking_budget=None,
        ),
    ]
    keys = {base.cache_key()}
    for variant in variants:
        assert variant.cache_key() not in keys
        keys.add(variant.cache_key())


def test_near_match_score_flags_character_level_paraphrase() -> None:
    score = near_match_score(
        "উপরিস্তরে", "জলাশয়ের তলদেশ ও উপরিতলে।"
    )
    assert score == pytest.approx(0.75)
    assert near_match_flag(
        "উপরিস্তরে", "জলাশয়ের তলদেশ ও উপরিতলে।", False
    ) is True


def test_near_match_score_exact_window_and_empty() -> None:
    assert near_match_score("১৭৮৭", "১৭৮৭ সালে।") == pytest.approx(1.0)
    assert near_match_score("", "যেকোনো উত্তর") == 0.0
    assert near_match_score("ঢাকা", "") == 0.0


def test_near_match_flag_excludes_exact_containment_and_low_similarity() -> None:
    assert near_match_flag("উপরিস্তরে", "উপরিস্তরে", True) is False
    assert near_match_flag("ঢাকা", "চট্টগ্রাম", False) is False
