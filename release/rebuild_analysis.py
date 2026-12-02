#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

RELEASE_DIR = Path(__file__).resolve().parent
DEFAULT_REPO = RELEASE_DIR.parent
EXPECTED_PATH = RELEASE_DIR / "expected_output_hashes.json"
DEFAULT_REPORT = RELEASE_DIR / "reproduction_report.json"
SCHEMA_VERSION = 1
PROTECTED_HASH_COUNT = 20
EXTRA_PROTECTED_HASHES = {
    "bangla-rag/results/phase5_v3/cache.sqlite": "13f6cda0fe32c89106b9b7abaccdd043e785d04a94c8662bfe2f96002a83c97d",
    "results/judge_validation/model_judge_v1/judge_cache.sqlite": "5c8eb5bd7de90df9314818e8e301db5bd0e0c265ada76ac4151ccd005d08e32a",
}

STAGE3_OUTPUTS = (
    "results/final_analysis/integrity.csv",
    "results/final_analysis/per_arm_metrics.csv",
    "results/final_analysis/paired_differences.csv",
    "results/final_analysis/token_savings.csv",
    "results/final_analysis/sensitivity_leakage_excluded.csv",
    "results/final_analysis/sensitivity_gold_typo.csv",
    "results/final_analysis/audit_agreement.json",
    "results/final_analysis/error_counts.json",
    "results/final_analysis/error_examples.json",
    "results/final_analysis/accuracy_vs_prompt_tokens.png",
    "results/final_analysis/accuracy_vs_prompt_tokens.pdf",
    "results/final_analysis/phase4_retrieval_recall_curve.png",
    "results/final_analysis/phase4_retrieval_recall_curve.pdf",
    "results/final_analysis/error_analysis.md",
    "results/final_analysis/integrity.json",
    "results/final_analysis/stage3_analysis.md",
    "results/final_analysis/stage3_analysis.json",
)

FOLLOWUP_OUTPUTS = (
    "results/final_analysis/followup/per_arm_plain.csv",
    "results/final_analysis/followup/paired_differences_with_discordance.csv",
    "results/final_analysis/followup/token_savings_plain.csv",
    "results/final_analysis/followup/leakage_sensitivity_plain.csv",
    "results/final_analysis/followup/error_rules_counts.csv",
    "results/final_analysis/followup/retrieval_miss_split.csv",
    "results/final_analysis/followup/wrong_abstention_split.csv",
    "results/final_analysis/followup/unanswerable_breakdown.csv",
    "results/final_analysis/followup/faithfulness_breakdown.csv",
    "results/final_analysis/followup/followup_tables.md",
    "results/final_analysis/followup/followup_integrity.json",
)

FOLLOWUP2_OUTPUTS = (
    "results/final_analysis/followup2/removal_gold_analysis.csv",
    "results/final_analysis/followup2/interval_revisions.csv",
    "results/final_analysis/followup2/abstention_answerable_intervals.csv",
    "results/final_analysis/followup2/judge_correct_gold_absent.csv",
    "results/final_analysis/followup2/multiplicity_paired_tests.csv",
    "results/final_analysis/followup2/m2_failure_detail.csv",
    "results/final_analysis/followup2/m2_failure_summary.csv",
    "results/final_analysis/followup2/m1_m2_recall_by_group.csv",
    "results/final_analysis/followup2/context_budget_512.csv",
    "results/final_analysis/followup2/cost_table.csv",
    "results/final_analysis/followup2/judge_validation_denominators.csv",
    "results/final_analysis/followup2/followup2_tables.md",
    "results/final_analysis/followup2/followup2_integrity.json",
)

FOLLOWUP3_OUTPUTS = (
    "results/final_analysis/followup3/holm_paired_tests.csv",
    "results/final_analysis/followup3/parity_files.csv",
    "results/final_analysis/followup3/parity_checks.csv",
    "results/final_analysis/followup3/phase4_tydi_parity_recall.csv",
    "results/final_analysis/followup3/phase4_tydi_parity_summary.csv",
    "results/final_analysis/followup3/phase4_tydi_parity_detail.csv",
    "results/final_analysis/followup3/judge_sensitivity_definitions.csv",
    "results/final_analysis/followup3/judge_sensitivity_summary.csv",
    "results/final_analysis/followup3/judge_confusion_counts.csv",
    "results/final_analysis/followup3/judge_sensitivity_row_ids.csv",
    "results/final_analysis/followup3/judge_sensitivity_rows.csv",
    "results/final_analysis/followup3/labeling_sheet.csv",
    "results/final_analysis/followup3/followup3_tables.md",
    "results/final_analysis/followup3/followup3_integrity.json",
)

FOLLOWUP4_OUTPUTS = (
    "results/final_analysis/followup4/holm_paired_tests.csv",
    "results/final_analysis/followup4/normalization_audit.csv",
    "results/final_analysis/followup4/unsupported_summary.csv",
    "results/final_analysis/followup4/unsupported_rows.csv",
    "results/final_analysis/followup4/supported_agreement.csv",
    "results/final_analysis/followup4/supported_with_context_confusion.csv",
    "results/final_analysis/followup4/phase4_reproduction_summary.csv",
    "results/final_analysis/followup4/phase4_reproduction_detail.csv",
    "results/final_analysis/followup4/phase4_reproduction_item_differences.csv",
    "results/final_analysis/followup4/paired_m1_m2_recall.csv",
    "results/final_analysis/followup4/labeling_sheet_selection.csv",
    "results/final_analysis/followup4/labeling_sheet_key.csv",
    "results/final_analysis/followup4/labeling_sheet.csv",
    "results/final_analysis/followup4/followup4_tables.md",
    "results/final_analysis/followup4/followup4_integrity.json",
)

REPRODUCIBLE_OUTPUTS = STAGE3_OUTPUTS + FOLLOWUP_OUTPUTS + FOLLOWUP2_OUTPUTS + FOLLOWUP3_OUTPUTS + FOLLOWUP4_OUTPUTS
OUTPUT_MODES = {
    "results/final_analysis/accuracy_vs_prompt_tokens.pdf": "pdf_without_creation_date",
    "results/final_analysis/phase4_retrieval_recall_curve.pdf": "pdf_without_creation_date",
    "results/final_analysis/stage3_analysis.json": "stage3_json_without_outputs",
    "results/final_analysis/followup4/labeling_sheet.csv": "followup4_sheet_structure",
}
FROZEN_ARTIFACTS = (
    "results/final_analysis/followup4/labeling_sheet.csv",
    "results/final_analysis/followup5/descriptive_counts.md",
)

SCRIPT_STEPS = (
    ("stage3_analysis", "results/final_analysis/run_stage3_analysis.py"),
    ("followup_1", "results/final_analysis/followup/run_followup.py"),
    ("followup_2", "results/final_analysis/followup2/run_followup2.py"),
    ("followup_3", "results/final_analysis/followup3/run_followup3.py"),
    ("followup_4", "results/final_analysis/followup4/run_followup4.py"),
)

IGNORE_NAMES = {
    ".git",
    ".venv",
    "papers",
    "release",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".DS_Store",
}
IGNORE_SUFFIXES = (".pyc", ".pyo")
SHEET_FIELDS = ["sheet_row_id", "question", "gold_answer", "context_sent", "model_answer"]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def normalize_pdf(data: bytes) -> bytes:
    data = re.sub(rb"/CreationDate \(D:[^)]*\)", b"/CreationDate (D:REDACTED)", data)
    data = re.sub(rb"/ModDate \(D:[^)]*\)", b"/ModDate (D:REDACTED)", data)
    return data


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def stage3_json_hash(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("outputs", None)
    return sha256_bytes(canonical_json(payload))


def sheet_structure_bytes(path: Path) -> bytes:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=SHEET_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: row.get(key, "") for key in SHEET_FIELDS})
    return buffer.getvalue().encode("utf-8")


def mode_hash(path: Path, mode: str) -> str:
    if mode == "exact":
        return sha256_file(path)
    if mode == "pdf_without_creation_date":
        return sha256_bytes(normalize_pdf(path.read_bytes()))
    if mode == "stage3_json_without_outputs":
        return stage3_json_hash(path)
    if mode == "followup4_sheet_structure":
        return sha256_bytes(sheet_structure_bytes(path))
    raise ValueError(f"unknown hash mode: {mode}")


def mode_for(rel_path: str) -> str:
    return OUTPUT_MODES.get(rel_path, "exact")


def load_protected_expected(repo: Path) -> dict[str, str]:
    manifest = json.loads((repo / "results/final_plan/freeze_manifest.json").read_text(encoding="utf-8"))
    expected = dict(manifest["paths"])
    expected.update(EXTRA_PROTECTED_HASHES)
    return dict(sorted(expected.items()))


def sheet_label_counts(repo: Path) -> dict[str, dict[str, int]]:
    path = repo / "results/final_analysis/followup4/labeling_sheet.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result: dict[str, dict[str, int]] = {}
    for field in ("human_supported", "human_correct"):
        counts: dict[str, int] = {}
        for row in rows:
            value = row[field]
            counts[value] = counts.get(value, 0) + 1
        result[field] = dict(sorted(counts.items()))
    return result


def build_expected(repo: Path) -> dict[str, Any]:
    protected = load_protected_expected(repo)
    if len(protected) != PROTECTED_HASH_COUNT:
        raise RuntimeError(f"expected {PROTECTED_HASH_COUNT} protected hashes, found {len(protected)}")
    outputs: dict[str, dict[str, str]] = {}
    for rel_path in REPRODUCIBLE_OUTPUTS:
        path = repo / rel_path
        mode = mode_for(rel_path)
        outputs[rel_path] = {"mode": mode, "sha256": mode_hash(path, mode)}
    frozen: dict[str, dict[str, str]] = {}
    for rel_path in FROZEN_ARTIFACTS:
        frozen[rel_path] = {"mode": "exact", "sha256": sha256_file(repo / rel_path)}
    return {
        "schema_version": SCHEMA_VERSION,
        "protected_hash_count": len(protected),
        "protected": protected,
        "reproducible_outputs": dict(sorted(outputs.items())),
        "frozen_artifacts": dict(sorted(frozen.items())),
        "followup4_label_counts": sheet_label_counts(repo),
    }


def write_expected(repo: Path, manifest: dict[str, Any]) -> None:
    EXPECTED_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_expected() -> dict[str, Any]:
    return json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))


def verify_protected_files(repo: Path, expected: dict[str, str]) -> list[dict[str, str]]:
    mismatches: list[dict[str, str]] = []
    for rel_path, expected_hash in expected.items():
        path = repo / rel_path
        actual = sha256_file(path) if path.exists() else "MISSING"
        if actual != expected_hash:
            mismatches.append({"path": rel_path, "expected": expected_hash, "actual": actual})
    return mismatches


def verify_source_snapshot(repo: Path, manifest: dict[str, Any]) -> list[dict[str, str]]:
    mismatches = verify_protected_files(repo, manifest["protected"])
    for rel_path, spec in manifest["reproducible_outputs"].items():
        path = repo / rel_path
        actual = mode_hash(path, spec["mode"]) if path.exists() else "MISSING"
        if actual != spec["sha256"]:
            mismatches.append({"path": rel_path, "expected": spec["sha256"], "actual": actual})
    for rel_path, spec in manifest["frozen_artifacts"].items():
        path = repo / rel_path
        actual = sha256_file(path) if path.exists() else "MISSING"
        if actual != spec["sha256"]:
            mismatches.append({"path": rel_path, "expected": spec["sha256"], "actual": actual})
    actual_counts = sheet_label_counts(repo)
    expected_counts = manifest["followup4_label_counts"]
    if actual_counts != expected_counts:
        mismatches.append(
            {
                "path": "results/final_analysis/followup4/labeling_sheet.csv#label_counts",
                "expected": json.dumps(expected_counts, ensure_ascii=False, sort_keys=True),
                "actual": json.dumps(actual_counts, ensure_ascii=False, sort_keys=True),
            }
        )
    return mismatches


def verify_protected_runner(python: Path, repo: Path, env: dict[str, str]) -> int:
    command = [
        str(python),
        "-c",
        "import sys; sys.path.insert(0, 'results/final_run'); import run_stage3_stage4 as rs; print(rs.verify_hashes())",
    ]
    result = subprocess.run(command, cwd=repo, env=env, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"protected hash verifier failed in {repo}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"protected hash verifier produced no output in {repo}")
    return int(lines[-1])


def ignore_copy(directory: str, names: list[str]) -> list[str]:
    ignored: list[str] = []
    for name in names:
        if name in IGNORE_NAMES or name.endswith(IGNORE_SUFFIXES):
            ignored.append(name)
        elif name.startswith(".env") and name != ".env.example":
            ignored.append(name)
    return ignored


def make_clean_copy(repo: Path, root: Path) -> Path:
    clean = root / "repo"
    shutil.copytree(repo, clean, ignore=ignore_copy, symlinks=True)
    return clean


def subprocess_env(repo: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("GEMINI_API_KEY", None)
    env.pop("GOOGLE_API_KEY", None)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HOME"] = str(repo / "bangla-rag/data/cache/huggingface")
    env["TIKTOKEN_CACHE_DIR"] = str(repo / "bangla-rag/data/cache/tiktoken")
    env["MPLBACKEND"] = "Agg"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_step(python: Path, clean_repo: Path, script: str, env: dict[str, str], timeout: int) -> dict[str, Any]:
    started = time.time()
    command = [str(python), str(clean_repo / script)]
    result = subprocess.run(command, cwd=clean_repo, env=env, text=True, capture_output=True, timeout=timeout)
    elapsed = round(time.time() - started, 3)
    if result.returncode != 0:
        raise RuntimeError(
            f"rebuild step failed: {script}\nstdout tail:\n{result.stdout[-4000:]}\nstderr tail:\n{result.stderr[-4000:]}"
        )
    return {
        "script": script,
        "elapsed_seconds": elapsed,
        "stdout_tail": result.stdout[-1200:],
        "stderr_tail": result.stderr[-1200:],
    }


def compare_generated(clean_repo: Path, manifest: dict[str, Any]) -> list[dict[str, str]]:
    mismatches: list[dict[str, str]] = []
    for rel_path, spec in manifest["reproducible_outputs"].items():
        path = clean_repo / rel_path
        actual = mode_hash(path, spec["mode"]) if path.exists() else "MISSING"
        if actual != spec["sha256"]:
            mismatches.append({"path": rel_path, "expected": spec["sha256"], "actual": actual})
    sheet_path = clean_repo / "results/final_analysis/followup4/labeling_sheet.csv"
    with sheet_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    filled = [
        row.get("sheet_row_id", "")
        for row in rows
        if row.get("human_supported", "") or row.get("human_correct", "")
    ]
    if filled:
        mismatches.append(
            {
                "path": "results/final_analysis/followup4/labeling_sheet.csv#blank_labels",
                "expected": "all label cells blank",
                "actual": f"{len(filled)} rows with labels",
            }
        )
    return mismatches


def write_report(report_path: Path, payload: dict[str, Any]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--python", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--keep-temp", action="store_true")
    parser.add_argument("--write-expected", action="store_true")
    args = parser.parse_args()

    repo = args.repo.resolve()
    python = args.python.resolve() if args.python else repo / "bangla-rag/.venv/bin/python"
    if not python.exists():
        raise SystemExit(f"python not found: {python}")

    if args.write_expected:
        manifest = build_expected(repo)
        write_expected(repo, manifest)
        print(json.dumps({"status": "expected_manifest_written", "path": str(EXPECTED_PATH)}, indent=2))
        return 0

    manifest = load_expected()
    source_mismatches = verify_source_snapshot(repo, manifest)
    if source_mismatches:
        raise SystemExit(json.dumps({"status": "source_snapshot_mismatch", "mismatches": source_mismatches}, indent=2))

    started = time.time()
    before_runner = verify_protected_runner(python, repo, subprocess_env(repo))
    temp_root = Path(tempfile.mkdtemp(prefix="bangla_llm_release_rebuild_"))
    clean_repo = make_clean_copy(repo, temp_root)
    steps: list[dict[str, Any]] = []
    try:
        before_clean_runner = verify_protected_runner(python, clean_repo, subprocess_env(clean_repo))
        for _name, script in SCRIPT_STEPS:
            steps.append(run_step(python, clean_repo, script, subprocess_env(clean_repo), args.timeout))
        after_clean_runner = verify_protected_runner(python, clean_repo, subprocess_env(clean_repo))
        rebuild_mismatches = compare_generated(clean_repo, manifest)
        after_runner = verify_protected_runner(python, repo, subprocess_env(repo))
        after_source_mismatches = verify_source_snapshot(repo, manifest)
        if rebuild_mismatches:
            raise SystemExit(json.dumps({"status": "rebuild_mismatch", "mismatches": rebuild_mismatches}, indent=2))
        if after_source_mismatches:
            raise SystemExit(json.dumps({"status": "source_changed_after_rebuild", "mismatches": after_source_mismatches}, indent=2))
        elapsed = round(time.time() - started, 3)
        report = {
            "status": "ok",
            "api_calls_made": 0,
            "protected_hashes": {
                "before_source": before_runner,
                "before_clean_copy": before_clean_runner,
                "after_clean_copy": after_clean_runner,
                "after_source": after_runner,
            },
            "reproduced_outputs": len(manifest["reproducible_outputs"]),
            "frozen_artifacts_checked": len(manifest["frozen_artifacts"]),
            "followup4_label_counts": manifest["followup4_label_counts"],
            "steps": steps,
            "elapsed_seconds": elapsed,
            "clean_copy": str(clean_repo) if args.keep_temp else None,
        }
        write_report(args.report, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    finally:
        if args.keep_temp:
            print(f"kept clean copy: {clean_repo}", file=sys.stderr)
        else:
            shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
