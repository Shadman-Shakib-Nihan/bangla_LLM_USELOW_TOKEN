from __future__ import annotations

import csv
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CSV_FIELD_LIMIT = sys.maxsize

SHEETS = {
    "removal": {
        "allowed": {"keep", "exclude"},
        "aliases": {"accept": "keep", "reject": "exclude", "keep": "keep", "exclude": "exclude"},
    },
    "answerable": {
        "allowed": {"keep", "fix", "reject"},
        "aliases": {"keep": "keep", "fix": "fix", "reject": "reject"},
    },
    "unanswerable": {
        "allowed": {"keep", "reject"},
        "aliases": {"keep": "keep", "reject": "reject"},
    },
}

REMOVAL_MAPPING = {"Accept": "keep", "Reject": "exclude"}
ANSWERABLE_MAPPING = {"keep": "keep", "Keep": "keep", "fix": "fix", "Fix": "fix", "reject": "reject", "Reject": "reject"}
UNANSWERABLE_MAPPING = {"Keep": "keep", "keep": "keep", "Reject": "reject", "reject": "reject"}


@dataclass
class ValidationReport:
    sheet: str
    path: str
    row_count: int
    blanks: list[int]
    invalids: list[tuple[int, str]]
    duplicate_ids: dict[str, list[int]]
    normalized: dict[str, str]

    @property
    def ok(self) -> bool:
        return not self.blanks and not self.invalids and not self.duplicate_ids


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    csv.field_size_limit(CSV_FIELD_LIMIT)
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    return fields, rows


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    csv.field_size_limit(CSV_FIELD_LIMIT)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def normalize_decision(raw: str | None, sheet: str) -> str | None:
    spec = SHEETS[sheet]
    key = (raw or "").strip().lower()
    if not key:
        return None
    return spec["aliases"].get(key) if key in spec["aliases"] else None


def validate_sheet(path: Path, sheet: str) -> ValidationReport:
    _, rows = read_csv(path)
    spec = SHEETS[sheet]
    blanks: list[int] = []
    invalids: list[tuple[int, str]] = []
    duplicate_ids: dict[str, list[int]] = {}
    normalized: dict[str, str] = {}
    seen: dict[str, list[int]] = {}
    for offset, row in enumerate(rows, start=2):
        raw = row.get("my_decision")
        value = normalize_decision(raw, sheet)
        if value is None:
            if (raw or "").strip():
                invalids.append((offset, raw or ""))
            else:
                blanks.append(offset)
        elif value not in spec["allowed"]:
            invalids.append((offset, raw or ""))
        else:
            normalized[row.get("id", "")] = value
        record_id = row.get("id", "")
        if record_id:
            seen.setdefault(record_id, []).append(offset)
    duplicate_ids = {key: rows for key, rows in seen.items() if len(rows) > 1}
    return ValidationReport(
        sheet=sheet,
        path=str(path),
        row_count=len(rows),
        blanks=blanks,
        invalids=invalids,
        duplicate_ids=duplicate_ids,
        normalized=normalized,
    )


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def rate_record(k: int, n: int, label: str | None = None) -> dict[str, Any]:
    lower, upper = wilson(k, n)
    record: dict[str, Any] = {
        "k": k,
        "n": n,
        "rate": round(k / n, 6) if n else None,
        "wilson_95_low": round(lower, 6),
        "wilson_95_high": round(upper, 6),
    }
    if label:
        record["label"] = label
    return record


def report_as_dict(report: ValidationReport) -> dict[str, Any]:
    return {
        "sheet": report.sheet,
        "path": report.path,
        "row_count": report.row_count,
        "blank_rows": report.blanks,
        "invalid_rows": [
            {"row": row, "value": value} for row, value in report.invalids
        ],
        "duplicate_ids": report.duplicate_ids,
        "normalized_counts": _counts(report.normalized.values()),
        "ok": report.ok,
    }


def _counts(values: Any) -> dict[str, int]:
    from collections import Counter

    return dict(sorted(Counter(values).items()))


YEAR_RE = re.compile(r"(?:\d{4}|[০-৯]{4})")


def has_explicit_year(question: str) -> bool:
    return YEAR_RE.search(question or "") is not None
