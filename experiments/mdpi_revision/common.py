"""Shared utilities for the MDPI revision experiments."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
BANGLA_ROOT = ROOT / "bangla-rag"
OUT_ROOT = ROOT / "results" / "mdpi_revision"
RAW_CACHE = OUT_ROOT / "raw_cache"
CHECKPOINTS = OUT_ROOT / "checkpoints"
FROZEN_HASHES = OUT_ROOT / "frozen_hashes_before.json"
FROZEN_CONFIG_PATH = ROOT / "results" / "final_plan" / "final_run_config.json"
TEST_SPLIT_PATH = BANGLA_ROOT / "data" / "splits_v3b" / "test.json"
SOURCE_CSV_PATH = BANGLA_ROOT / "data" / "custom_final_v3.csv"
CONTEXTS_PATH = OUT_ROOT / "contexts.jsonl"
GATE_PATH = OUT_ROOT / "context_reproduction_gate.json"

sys.path.insert(0, str(BANGLA_ROOT))
sys.path.insert(0, str(BANGLA_ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "results" / "final_run"))

GEMINI_KEY_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
GROQ_KEY_NAMES = ("GROQ_API_KEY",)
SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]+"),
    re.compile(r"gsk_[0-9A-Za-z_\-]+"),
)


class FrozenHashMismatch(RuntimeError):
    pass


@dataclass
class CallResult:
    text: str
    raw: Any = None
    model: str | None = None
    latency_ms: float | None = None
    had_think_block: bool = False
    reasoning_tokens: int | None = None


@dataclass
class CallFailure(Exception):
    error: str
    raw: Any = None
    retryable: bool = False

    def __post_init__(self) -> None:
        super().__init__(self.error)


class DailyQuotaExceeded(Exception):
    pass


class ConfigurationError(Exception):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def utc_day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def batched(rows: Iterable[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    rows = list(rows)
    return [rows[index:index + size] for index in range(0, len(rows), size)]


def load_frozen_config() -> dict[str, Any]:
    return read_json(FROZEN_CONFIG_PATH)


def item_rows() -> list[dict[str, Any]]:
    import csv

    csv.field_size_limit(sys.maxsize)
    test_ids = read_json(TEST_SPLIT_PATH)
    with SOURCE_CSV_PATH.open(encoding="utf-8-sig", newline="") as fh:
        source = {row["source_record_id"]: row for row in csv.DictReader(fh)}
    rows = []
    for item_id in test_ids:
        row = source[item_id]
        if row["category"] == "answerable":
            unanswerable_type = "answerable"
        elif row["category"] == "naturally_unanswerable":
            unanswerable_type = "hand_written_naturally_unanswerable"
        elif row["category"] == "removed_evidence":
            unanswerable_type = "removed_evidence"
        else:
            raise SystemExit(f"[stop] unknown category: {row['category']}")
        rows.append(
            {
                "item_id": item_id,
                "category": row["category"],
                "unanswerable_type": unanswerable_type,
                "question": row["question"],
                "gold_answer": row["answer"],
            }
        )
    if len(rows) != 275:
        raise SystemExit(f"[stop] expected 275 test items, found {len(rows)}")
    return rows


def answerable_rows() -> list[dict[str, Any]]:
    rows = [row for row in item_rows() if row["category"] == "answerable"]
    if len(rows) != 224:
        raise SystemExit(f"[stop] expected 224 answerable items, found {len(rows)}")
    return rows


def secret_values() -> list[str]:
    values = []
    for name in GEMINI_KEY_NAMES + GROQ_KEY_NAMES:
        value = os.environ.get(name)
        if value:
            values.append(value)
    return values


def sanitize(text: str) -> str:
    value = str(text or "")
    for secret in secret_values():
        value = value.replace(secret, "[REDACTED]")
    for pattern in SECRET_PATTERNS:
        value = pattern.sub("[REDACTED]", value)
    return value


def assert_no_secrets_in_outputs() -> dict[str, Any]:
    found = []
    suffixes = {".json", ".jsonl", ".md", ".txt", ".csv", ".log"}
    for path in OUT_ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in suffixes:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(secret in text for secret in secret_values()):
            found.append(str(path.relative_to(ROOT)))
            continue
        if any(pattern.search(text) for pattern in SECRET_PATTERNS):
            found.append(str(path.relative_to(ROOT)))
    if found:
        raise SystemExit(f"[stop] secret-like value found in outputs: {found}")
    return {"ok": True, "scanned_root": str(OUT_ROOT.relative_to(ROOT))}


def verify_frozen_hashes(label: str) -> dict[str, Any]:
    if not FROZEN_HASHES.exists():
        raise SystemExit("[stop] frozen_hashes_before.json is missing")
    payload = read_json(FROZEN_HASHES)
    if isinstance(payload, dict) and "files" in payload:
        expected = payload["files"]
    elif isinstance(payload, dict) and "paths" in payload:
        expected = payload["paths"]
    else:
        expected = payload
    mismatches = []
    checked = 0
    for path_text, want in sorted(expected.items()):
        path = ROOT / path_text
        got = sha256_path(path) if path.exists() else "MISSING"
        checked += 1
        if got != want:
            mismatches.append(
                {"path": path_text, "expected": want, "actual": got}
            )
    result = {
        "label": label,
        "checked_at_utc": utc_now(),
        "n_checked": checked,
        "ok": not mismatches,
        "mismatches": mismatches,
    }
    write_json(OUT_ROOT / f"hash_verification_{label}.json", result)
    if mismatches:
        raise FrozenHashMismatch(
            f"[stop] frozen hash mismatch in {len(mismatches)} files; see "
            f"results/mdpi_revision/hash_verification_{label}.json"
        )
    return result
