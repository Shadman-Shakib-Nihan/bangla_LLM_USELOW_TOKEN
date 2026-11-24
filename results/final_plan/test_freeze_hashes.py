from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "results/final_plan/freeze_manifest.json"
CONFIG_PATH = ROOT / "results/final_plan/final_run_config.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def hash_mismatches() -> list[dict[str, str]]:
    manifest = load_manifest()
    mismatches = []
    for rel_path, expected in manifest["paths"].items():
        path = ROOT / rel_path
        actual = sha256_file(path) if path.exists() else "MISSING"
        if actual != expected:
            mismatches.append({"path": rel_path, "expected": expected, "actual": actual})
    return mismatches


def verify_manifest() -> None:
    mismatches = hash_mismatches()
    if mismatches:
        raise AssertionError(json.dumps(mismatches, ensure_ascii=False, indent=2))


def test_manifest_hashes_match() -> None:
    verify_manifest()


def test_final_config_is_frozen() -> None:
    config = load_config()
    assert config["billing"]["free_tier_only"] is True
    assert config["billing"]["billing_changes_enabled"] is False
    assert config["billing"]["paid_route_enabled"] is False
    assert config["billing"]["usd_hard_cap"] == 2.0
    assert config["network_policy"]["stop_immediately_on_429"] is True
    assert config["network_policy"]["max_503_retries"] == 2
    assert [arm["arm_id"] for arm in config["arms"]] == [
        "C0",
        "dense_top5_C1",
        "M1_B256",
        "M1_B512",
        "M1_B1024",
        "M2_B256",
        "M2_B512",
        "hybrid_M2_B1024",
    ]
    assert config["budget_totals"]["total_calls"] == 4400
    assert config["budget_totals"]["estimated_paid_usd"] < 2.0
    assert config["budget_totals"]["under_usd_hard_cap"] is True


def test_no_api_key_material_in_final_plan_artifacts() -> None:
    key = os.environ.get("GEMINI_API_KEY") or ""
    if not key:
        return
    for path in (ROOT / "results/final_plan").rglob("*"):
        if not path.is_file() or path.suffix == ".sqlite":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert key not in text
