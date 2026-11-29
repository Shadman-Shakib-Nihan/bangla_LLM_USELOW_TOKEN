from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "results" / "final_run"))

import run_stage3_analysis as analysis
import run_stage3_stage4 as rs34


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_protected_hashes_match_manifest() -> None:
    assert rs34.verify_hashes() == 20


def test_integrity_counts() -> None:
    integrity = load_json(HERE / "integrity.json")
    assert integrity["hashes_before"] == 20
    assert integrity["hashes_after"] == 20
    assert integrity["rows_per_arm"] == {
        "C0": 275,
        "dense_top5_C1": 275,
        "M1_B512": 275,
        "M2_B512": 275,
    }
    assert integrity["duplicate_generation_rows"] == 0
    assert integrity["duplicate_judge_rows"] == 0
    assert integrity["unparseable_judge_outputs"] == 0
    assert integrity["missing_generation_items"] == 0
    assert integrity["missing_judge_items"] == 0


def test_fix_and_gold_typo_have_no_test_impact() -> None:
    integrity = load_json(HERE / "integrity.json")
    assert integrity["fix_rows"]["ids"] == ["A:634496#4:190", "cd_0130", "A:282592#1:31"]
    assert integrity["fix_rows"]["in_test"] == []
    assert integrity["gold_typo"]["item"] == "cd_0058"
    assert integrity["gold_typo"]["in_test"] is False


def test_connected_clusters_are_singletons() -> None:
    test_ids = json.loads((ROOT / "bangla-rag" / "data" / "splits_v3b" / "test.json").read_text(encoding="utf-8"))
    clusters, sizes = analysis.connected_clusters(test_ids)
    assert len(test_ids) == 275
    assert len(set(clusters.values())) == 275
    assert sizes == {1: 275}


def test_bootstrap_is_deterministic() -> None:
    items = [f"item-{index}" for index in range(12)]
    clusters = {item: f"cluster-{index // 2}" for index, item in enumerate(items)}
    values = np.arange(12, dtype=float)
    first = analysis.boot_mean_ci(items, clusters, values)
    second = analysis.boot_mean_ci(items, clusters, values)
    assert first == second
    assert first[0] <= values.mean() <= first[1]


def test_audit_agreement_matches_expected_counts() -> None:
    audits = load_json(HERE / "audit_agreement.json")
    assert audits["correct_exact"]["successes"] == 55
    assert audits["correct_exact"]["total"] == 60
    assert audits["correct_lenient_yes_partly"]["successes"] == 56
    assert audits["supported_exact"]["successes"] == 56
    assert audits["abstain_exact"]["successes"] == 60
    assert audits["correct_exact"]["ci_low"] == pytest.approx(0.8193, abs=0.0001)


def test_metric_table_shape_and_finite_values() -> None:
    rows = load_csv(HERE / "per_arm_metrics.csv")
    assert len(rows) == 112
    assert {row["subset"] for row in rows} == {"all_275", "human_reviewed"}
    assert {row["arm"] for row in rows} == set(analysis.ARMS)
    assert len({row["metric_key"] for row in rows}) == len(analysis.METRIC_SPECS)
    for row in rows:
        estimate = float(row["estimate"])
        low = float(row["ci_low"])
        high = float(row["ci_high"])
        assert math.isfinite(estimate)
        assert math.isfinite(low)
        assert math.isfinite(high)
        assert low <= estimate <= high


def test_answerable_and_unanswerable_denominators() -> None:
    rows = load_csv(HERE / "per_arm_metrics.csv")
    answerable = [
        row
        for row in rows
        if row["metric_key"] == "judge_correct_yes_answerable" and row["arm"] == "dense_top5_C1"
    ]
    assert {row["subset"]: int(row["n_denominator"]) for row in answerable} == {
        "all_275": 224,
        "human_reviewed": 99,
    }
    hand_written = [
        row
        for row in rows
        if row["metric_key"] == "correct_abstention_hand_written" and row["arm"] == "dense_top5_C1"
    ]
    assert {row["subset"]: int(row["n_denominator"]) for row in hand_written} == {
        "all_275": 15,
        "human_reviewed": 15,
    }
    removal_based = [
        row
        for row in rows
        if row["metric_key"] == "correct_abstention_removal_based" and row["arm"] == "dense_top5_C1"
    ]
    assert {row["subset"]: int(row["n_denominator"]) for row in removal_based} == {
        "all_275": 36,
        "human_reviewed": 36,
    }


def test_paired_differences_include_required_pairs() -> None:
    rows = load_csv(HERE / "paired_differences.csv")
    assert len(rows) == 24
    strict = [
        row
        for row in rows
        if row["metric_key"] == "judge_correct_yes_answerable" and row["subset"] == "all_275"
    ]
    assert {row["comparison"] for row in strict} == {
        "dense_top5_C1 - M1_B512",
        "dense_top5_C1 - M2_B512",
        "M1_B512 - M2_B512",
        "dense_top5_C1 - C0",
        "M1_B512 - C0",
        "M2_B512 - C0",
    }
    dense_m1 = next(row for row in strict if row["comparison"] == "dense_top5_C1 - M1_B512")
    assert dense_m1["significant"] == "False"
    assert float(dense_m1["ci_low"]) <= 0 <= float(dense_m1["ci_high"])


def test_token_savings_rows_are_positive() -> None:
    rows = load_csv(HERE / "token_savings.csv")
    assert len(rows) == 4
    assert {row["subset"] for row in rows} == {"all_275", "human_reviewed"}
    for row in rows:
        assert row["comparison"] in {"M1_B512 vs dense_top5_C1", "M2_B512 vs dense_top5_C1"}
        assert float(row["prompt_token_reduction_pct"]) > 0
        assert float(row["ci_low"]) <= float(row["prompt_token_reduction_pct"]) <= float(row["ci_high"])


def test_gold_typo_sensitivity_matches_main() -> None:
    main_rows = load_csv(HERE / "per_arm_metrics.csv")
    typo_rows = load_csv(HERE / "sensitivity_gold_typo.csv")
    main_lookup = {(row["subset"], row["metric_key"], row["arm"]): row["estimate"] for row in main_rows}
    typo_lookup = {(row["subset"], row["metric_key"], row["arm"]): row["estimate"] for row in typo_rows}
    assert typo_lookup == main_lookup


def test_leakage_sensitivity_excludes_18_test_items() -> None:
    summary = load_json(HERE / "stage3_analysis.json")
    test_ids = set(json.loads((ROOT / "bangla-rag" / "data" / "splits_v3b" / "test.json").read_text(encoding="utf-8")))
    excluded = set(summary["excluded_leakage_test_items"])
    assert len(excluded) == 18
    assert excluded <= test_ids


def test_error_examples_have_ten_per_category() -> None:
    examples = load_json(HERE / "error_examples.json")
    expected = {
        "retrieval_miss",
        "compression_dropped_answer",
        "ignored_context",
        "wrong_abstention",
        "hallucination_unanswerable",
    }
    assert set(examples) == expected
    for category in expected:
        assert len(examples[category]) == 10
        for example in examples[category]:
            assert set(("item_id", "arm", "question", "gold", "answer", "context_snippet")) <= set(example)


def test_plots_exist_and_are_nonempty() -> None:
    for name in (
        "accuracy_vs_prompt_tokens.png",
        "accuracy_vs_prompt_tokens.pdf",
        "phase4_retrieval_recall_curve.png",
        "phase4_retrieval_recall_curve.pdf",
    ):
        path = HERE / name
        assert path.exists()
        assert path.stat().st_size > 1000
