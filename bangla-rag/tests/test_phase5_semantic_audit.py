from __future__ import annotations

import csv
import json

import experiments.phase5_semantic_audit as audit


def test_worst_status_maps_v1_and_v2_statuses() -> None:
    assert audit._worst_status(["clean", "semantic_leakage"]) == (
        "semantic_leakage"
    )
    assert audit._worst_status(["clean", "partial_overlap"]) == (
        "partial_overlap"
    )
    assert audit._worst_status(["clean", "alternate_leakage"]) == (
        "alternate_leakage"
    )
    assert audit._worst_status(["clean", "ambiguous"]) == "ambiguous"


def test_exclusion_ids_include_removed_and_confirmed_alternate() -> None:
    item = {
        "source_record_id": "C:tydi_71b2f5382061ba09:98",
        "removed_evidence_ids": "tydi_71b2f5382061ba09",
    }
    assert audit._exclusion_ids(item) == [
        "tydi_71b2f5382061ba09",
        "473235#0",
    ]


def test_semantic_classifier_alternate_and_numeric_absent_clean() -> None:
    alternate = audit.semantic_analyze_leakage(
        "removed_evidence",
        "C1",
        "ডিম্বাশয় থেকে ইস্ট্রোজেন ও প্রজেস্টেরন ক্ষরণ হয়।",
        "ইস্ট্রোজেন ও প্রজেস্টেরন",
        "ডিম্বাশয় থেকে কোন হরমোন নির্গত হয়?",
        ["tydi_ef98a8da82bd368b"],
        False,
    )
    assert alternate["status"] == "alternate_leakage"

    clean = audit.semantic_analyze_leakage(
        "removed_evidence",
        "C1",
        "ত্রিপুরা একটি রাজ্য।",
        "৮টি",
        "ত্রিপুরা রাজ্যের জেলার সংখ্যা কত?",
        ["tydi_71b2f5382061ba09"],
        False,
    )
    assert clean["status"] == "clean"


def test_cost_repair_counts_only_fresh_calls(
    tmp_path, monkeypatch
) -> None:
    results_path = tmp_path / "results.csv"
    cost_path = tmp_path / "cost.json"
    fields = [
        "item_id",
        "config",
        "category",
        "reuse_mode",
        "cost_usd_est",
        "prompt_tokens_api",
        "output_tokens_api",
        "thinking_tokens_api",
    ]
    rows = [
        {
            "item_id": "a",
            "config": "C1",
            "category": "answerable",
            "reuse_mode": "fresh_api",
            "cost_usd_est": "0.5",
            "prompt_tokens_api": "100",
            "output_tokens_api": "10",
            "thinking_tokens_api": "0",
        },
        {
            "item_id": "b",
            "config": "C1",
            "category": "answerable",
            "reuse_mode": "reused_corrected_cache",
            "cost_usd_est": "0",
            "prompt_tokens_api": "80",
            "output_tokens_api": "8",
            "thinking_tokens_api": "0",
        },
        {
            "item_id": "c",
            "config": "C0",
            "category": "answerable",
            "reuse_mode": "reused_original_cache",
            "cost_usd_est": "0",
            "prompt_tokens_api": "0",
            "output_tokens_api": "0",
            "thinking_tokens_api": "0",
        },
    ]
    with results_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    cost_path.write_text(
        json.dumps(
            {
                "cap_usd": 10.0,
                "actual": {
                    "original_cumulative_cost_usd_est": 1.0,
                    "billable_calls": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(audit.base, "CSV_PATH", results_path)
    monkeypatch.setattr(audit.base, "COST_PATH", cost_path)
    monkeypatch.setattr(audit.base, "STATE_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(audit.base, "CONFIG_PATH", tmp_path / "missing.json")

    payload = audit._recompute_cost_payload_from_results()
    actual = payload["actual"]
    assert actual["fresh_calls"] == 1
    assert actual["billable_calls"] == 1
    assert actual["corrected_cost_usd_est"] == 0.5
    assert actual["cumulative_cost_usd_est"] == 1.5
    assert actual["remaining_cap_usd"] == 8.5
    assert actual["by_config"]["C1"]["billable_calls"] == 1
    assert actual["by_config"]["C0"]["billable_calls"] == 0
