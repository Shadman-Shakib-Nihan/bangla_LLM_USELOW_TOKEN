from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
RELEASE = REPO / "release"
sys.path.insert(0, str(RELEASE))
import rebuild_analysis as rebuild

DATASET = REPO / "bangla-rag/data/custom_final_v3.csv"
DATASET_SHA256 = "1849ac09a775d155e68d57dfa24820ef89a270c8dfe566205a49d2045a07c083"
EXPECTED = RELEASE / "expected_output_hashes.json"
REPORT = RELEASE / "reproduction_report.json"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def manifest() -> dict:
    return load_json(EXPECTED)


def test_expected_manifest_is_present_and_complete(manifest: dict) -> None:
    assert manifest["schema_version"] == rebuild.SCHEMA_VERSION
    assert manifest["protected_hash_count"] == 20
    assert len(manifest["protected"]) == 20
    assert len(manifest["reproducible_outputs"]) == 70
    assert len(manifest["frozen_artifacts"]) == 2
    assert set(manifest["reproducible_outputs"]) == set(rebuild.REPRODUCIBLE_OUTPUTS)
    assert set(manifest["frozen_artifacts"]) == set(rebuild.FROZEN_ARTIFACTS)


def test_current_workspace_matches_every_expected_hash(manifest: dict) -> None:
    mismatches = rebuild.verify_source_snapshot(REPO, manifest)
    assert mismatches == []


def test_frozen_followup4_label_counts(manifest: dict) -> None:
    assert manifest["followup4_label_counts"] == {
        "human_supported": {"no": 2, "partly": 2, "yes": 60},
        "human_correct": {"no": 12, "partly": 20, "yes": 32},
    }
    counts = rebuild.sheet_label_counts(REPO)
    assert counts == manifest["followup4_label_counts"]
    with (REPO / "results/final_analysis/followup4/labeling_sheet.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 64
    assert all(row["human_supported"] for row in rows)
    assert all(row["human_correct"] for row in rows)


def test_rebuild_report_records_successful_zero_api_run() -> None:
    report = load_json(REPORT)
    assert report["status"] == "ok"
    assert report["api_calls_made"] == 0
    assert report["protected_hashes"] == {
        "before_source": 20,
        "before_clean_copy": 20,
        "after_clean_copy": 20,
        "after_source": 20,
    }
    assert report["reproduced_outputs"] == 70
    assert report["frozen_artifacts_checked"] == 2
    assert report["elapsed_seconds"] > 0
    assert report["clean_copy"] is None
    assert [step["script"] for step in report["steps"]] == [script for _, script in rebuild.SCRIPT_STEPS]


def test_protected_runner_reports_twenty() -> None:
    python = REPO / "bangla-rag/.venv/bin/python"
    if not python.exists():
        pytest.skip("frozen venv is unavailable")
    env = dict(os.environ)
    env.pop("GEMINI_API_KEY", None)
    env.pop("GOOGLE_API_KEY", None)
    result = subprocess.run(
        [
            str(python),
            "-c",
            "import sys; sys.path.insert(0, 'results/final_run'); "
            "import run_stage3_stage4 as rs; print(rs.verify_hashes())",
        ],
        cwd=REPO,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert int(lines[-1]) == 20


def test_dataset_identity_and_release_card() -> None:
    actual = hashlib.sha256(DATASET.read_bytes()).hexdigest()
    assert actual == DATASET_SHA256
    card = (RELEASE / "DATACARD.md").read_text(encoding="utf-8")
    assert DATASET_SHA256 in card
    assert "418" in card
    assert "275" in card


def test_release_documents_and_runner_exist() -> None:
    required = [
        "README.md",
        "DATACARD.md",
        "EXCLUSIONS.md",
        "LICENSE_DECISION.md",
        "rebuild_analysis.py",
        "expected_output_hashes.json",
        "reproduction_report.json",
        "run_offline_tests.sh",
    ]
    for name in required:
        path = RELEASE / name
        assert path.is_file(), name
        assert path.stat().st_size > 0, name
    assert os.access(RELEASE / "run_offline_tests.sh", os.X_OK)
    readme = (RELEASE / "README.md").read_text(encoding="utf-8")
    assert "70" in readme and "20" in readme
    assert "api_calls_made: 0" in readme
    exclusions = (RELEASE / "EXCLUSIONS.md").read_text(encoding="utf-8")
    for needle in (".env", "cache.sqlite", "papers/", "human_review"):
        assert needle in exclusions, needle
    decision = (RELEASE / "LICENSE_DECISION.md").read_text(encoding="utf-8")
    assert "Status: finalized" in decision
    assert "MIT" in decision
    assert "CC BY-SA 4.0" in decision
    assert "Apache-2.0" in decision
    assert "FLORES-200" in decision
    assert (REPO / "LICENSE").is_file()
    assert (REPO / "DATA_LICENSE.md").is_file()


def test_no_credentials_or_cache_files_in_release() -> None:
    forbidden_names = {"cache.sqlite", "judge_cache.sqlite", ".env"}
    text_suffixes = {".md", ".py", ".sh", ".json"}
    api_key = re.compile(r"AIza[0-9A-Za-z_\-]{35}")
    private_key = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")
    for path in RELEASE.rglob("*"):
        assert path.name not in forbidden_names, path
        if path.is_file() and path.suffix in text_suffixes:
            text = path.read_text(encoding="utf-8", errors="ignore")
            assert not api_key.search(text), path
            assert not private_key.search(text), path


def test_clean_copy_policy_excludes_local_state() -> None:
    for name in (".git", ".venv", "papers", "release", "__pycache__", ".env"):
        kept = rebuild.ignore_copy(str(REPO), [name])
        if name == ".env":
            assert kept == [name]
        else:
            assert kept == [name]


def test_followup5_frozen_artifact_is_present(manifest: dict) -> None:
    path = REPO / "results/final_analysis/followup5/descriptive_counts.md"
    assert path.is_file()
    rel = "results/final_analysis/followup5/descriptive_counts.md"
    assert manifest["frozen_artifacts"][rel]["sha256"] == rebuild.sha256_file(path)
