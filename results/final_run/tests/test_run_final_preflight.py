from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FINAL_RUN = ROOT / "results" / "final_run"
sys.path.insert(0, str(FINAL_RUN))

import run_final  # noqa: E402


def test_frozen_final_plan_hashes_match() -> None:
    manifest = json.loads((ROOT / "results" / "final_plan" / "freeze_manifest.json").read_text(encoding="utf-8"))
    for rel_path, expected in manifest["paths"].items():
        actual = hashlib.sha256((ROOT / rel_path).read_bytes()).hexdigest()
        assert actual == expected, rel_path


def test_canary_is_seeded_stratified_and_ordered() -> None:
    config = run_final.load_config()
    rows = run_final.load_source_rows()
    items = run_final.select_canary(rows, int(config["split"]["seed"]))
    assert len(items) == 25
    assert sum(item["category"] == "answerable" for item in items) == 18
    assert sum(item["unanswerable_type"] == "removed_evidence" for item in items) == 3
    assert sum(item["unanswerable_type"] == "hand_written_naturally_unanswerable" for item in items) == 4
    test_ids = json.loads((ROOT / "bangla-rag" / "data" / "splits_v3b" / "test.json").read_text(encoding="utf-8"))
    positions = {rid: i for i, rid in enumerate(test_ids)}
    assert [positions[item["item_id"]] for item in items] == sorted(
        positions[item["item_id"]] for item in items
    )


def test_generation_prompts_match_frozen_prompt_file() -> None:
    text = (ROOT / "bangla-rag" / "results" / "phase5_v3" / "prompts.md").read_text(encoding="utf-8")
    assert run_final.C0_PROMPT in text
    assert run_final.CONTEXT_PROMPT in text
    assert run_final.build_prompt("C0", "প্রশ্ন") == run_final.C0_PROMPT.format(question="প্রশ্ন")
    assert run_final.build_prompt("M2_B256", "প্রশ্ন", "প্রসঙ্গ") == run_final.CONTEXT_PROMPT.format(
        question="প্রশ্ন", context="প্রসঙ্গ"
    )


def test_caches_are_isolated_and_populated() -> None:
    for path in (FINAL_RUN / "state" / "generation_cache.sqlite", FINAL_RUN / "state" / "judge_cache.sqlite"):
        assert path.exists()
        conn = sqlite3.connect(path)
        count = int(conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0])
        conn.close()
        assert count > 0


def test_judge_input_audit_blocks_config_and_score_fields() -> None:
    config = run_final.load_config()
    template = (ROOT / "results" / "judge_validation" / "model_judge_v1" / "judge_prompt_FROZEN.md").read_text(
        encoding="utf-8"
    )
    clean = template.format(question="q", gold_answer="a", context="c", model_answer="m")
    dirty = clean + "\nConfig: M2_B256\nScore: 1"
    assert run_final.judge_leak_check(template, clean, config)["ok"] is True
    assert run_final.judge_leak_check(template, dirty, config)["ok"] is False


def test_judge_schema_parser_accepts_valid_and_rejects_invalid() -> None:
    valid = json.dumps(
        {
            "correct": "yes",
            "supported": "partly",
            "abstain_appropriate": "n/a",
            "reason": "visible evidence only",
        }
    )
    labels, error = run_final.parse_judge(valid)
    assert error == ""
    assert labels["correct"] == "yes"
    _, error = run_final.parse_judge('{"correct": "maybe"}')
    assert error


def test_api_key_is_not_present_in_final_run_artifacts() -> None:
    assert run_final.api_key_exposure_check()["ok"] is True
