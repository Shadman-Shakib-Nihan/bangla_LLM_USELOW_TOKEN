from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE_DIR))

import analyze_judge  # noqa: E402
import prepare  # noqa: E402
import run_judge  # noqa: E402
import scorer_normalization as sn  # noqa: E402


def read_json(name: str):
    return json.loads((HERE_DIR / name).read_text(encoding="utf-8"))


def test_split_reproducibility():
    rows, validation = prepare.validate()
    recomputed = prepare.make_split(rows)
    saved = read_json("split.json")
    assert validation["status"] == "pass"
    assert recomputed["split_hash"] == saved["split_hash"]
    assert recomputed["tune_items"] == saved["tune_items"]
    assert recomputed["report_items"] == saved["report_items"]
    assert recomputed["tune_n_rows"] == saved["tune_n_rows"] == 51
    assert recomputed["report_n_rows"] == saved["report_n_rows"] == 89


def test_item_separation_and_coverage():
    saved = read_json("split.json")
    tune = set(saved["tune_items"])
    report = set(saved["report_items"])
    assert not tune & report
    assert tune | report == set(saved["tune_items"]) | set(saved["report_items"])
    assert len(tune) == 21 and len(report) == 32


def test_joined_rows_unique_ids_and_labels():
    with (HERE_DIR / "joined_rows.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    ids = [r["qualified_row_id"] for r in rows]
    assert len(ids) == len(set(ids)) == 140
    allowed = {
        "human_correct": {"yes", "partly", "no", "abstained"},
        "human_supported": {"yes", "partly", "no", "n/a"},
        "abstain_appropriate": {"yes", "no", "n/a"},
    }
    for row in rows:
        for column, values in allowed.items():
            assert row[column] in values, (row["qualified_row_id"], column)
        assert row["item_id"]
        assert row["split"] in {"tune", "report"}


def test_prompt_template_guard():
    template = (HERE_DIR / "judge_prompt_v1.md").read_text(encoding="utf-8")
    for token in run_judge.FORBIDDEN_TEMPLATE:
        assert token not in template
    for placeholder in ("{question}", "{gold_answer}", "{context}", "{model_answer}"):
        assert placeholder in template


def test_kappa_known_values():
    assert run_judge.cohen_kappa(["yes", "yes", "no", "no"], ["yes", "yes", "no", "no"]) == 1.0
    k = run_judge.cohen_kappa(["yes", "yes", "no", "no"], ["no", "no", "no", "yes"])
    assert k == pytest.approx(-0.5, abs=1e-6)
    assert run_judge.cohen_kappa(["yes", "no", "yes", "no"], ["yes", "yes", "no", "no"]) == 0.0
    assert run_judge.cohen_kappa([], []) == 0.0


def test_confusion_matrix_shape():
    cm = analyze_judge.confusion(["yes", "no", "yes"], ["yes", "yes", "no"])
    assert cm["labels"] == ["no", "yes"]
    assert cm["matrix"] == [[0, 1], [1, 1]]
    assert sum(map(sum, cm["matrix"])) == 3


def test_scorer_normalization_is_deterministic_and_label_free():
    row = {
        "category": "answerable",
        "gold_answer": "ক্যালকুলাস",
        "model_answer": "ক্যালকুলাস, অভিকর্ষ",
        "config": "C1",
    }
    first = sn.score_row(row, "baseline", "substring", None)
    second = sn.score_row(row, "baseline", "substring", None)
    assert first == second
    assert first["label"] == "yes"
    with_human_field = dict(row, human_correct="no", human_supported="no")
    assert sn.score_row(with_human_field, "baseline", "substring", None) == first


def test_normalization_fit_uses_tune_only_if_present():
    path = HERE_DIR / "normalization.json"
    if not path.exists():
        pytest.skip("normalization not fitted yet")
    fit = read_json("normalization.json")
    saved = read_json("split.json")
    assert fit["fit_split"] == "tune"
    assert set(fit["fit_item_ids"]) == set(saved["tune_items"])
    assert not set(fit["fit_item_ids"]) & set(saved["report_items"])


def test_no_tune_report_leakage_in_judge_outputs():
    tune_files = sorted(HERE_DIR.glob("judge_*_tune.jsonl"))
    if not tune_files:
        pytest.skip("no tune judge output yet")
    report_files = sorted(HERE_DIR.glob("judge_*_report.jsonl"))
    if not report_files:
        pytest.skip("no report judge output yet")
    tune_items: set[str] = set()
    report_items: set[str] = set()
    for path in tune_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                tune_items.add(json.loads(line)["item_id"])
    for path in report_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                report_items.add(json.loads(line)["item_id"])
    assert not tune_items & report_items


def test_frozen_prompt_hash_if_present():
    path = HERE_DIR / "frozen_prompt.json"
    if not path.exists():
        pytest.skip("prompt not frozen yet")
    frozen = read_json("frozen_prompt.json")
    content = (HERE_DIR / frozen["frozen_prompt_file"]).read_text(encoding="utf-8")
    assert hashlib.sha256(content.encode("utf-8")).hexdigest() == frozen["prompt_sha256"]
    assert frozen["version"] in [v["version"] for v in read_json("prompt_revisions.json")["versions"]]
