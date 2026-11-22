from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

BUILD = Path(__file__).resolve().parents[1]
ROOT = BUILD.parents[1]
FREEZE_MANIFEST = BUILD / "freeze_manifest.json"
EXPECTED_CHOSEN_IDS_SHA256 = "89e7dc6731544cc5a53f4b62c0d13d6e7433f11d6682322337c296fb730853c9"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def test_frozen_hashes_unchanged() -> None:
    manifest = json.loads(FREEZE_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["chosen_ids_sha256"] == EXPECTED_CHOSEN_IDS_SHA256
    assert manifest["hash_algorithm"] == "sha256"
    assert set(manifest["files"]) == {
        "data/custom_final_v3.csv",
        "data/splits_v3b/dev.json",
        "data/splits_v3b/manifest.json",
        "data/splits_v3b/pilot.json",
        "data/splits_v3b/test.json",
    }
    for relative, record in manifest["files"].items():
        path = ROOT / relative
        assert path.exists(), relative
        assert sha256_file(path) == record["sha256"], relative
        assert os.stat(path).st_mode & 0o222 == 0, relative
        assert record["mode"] == "0o444", relative
