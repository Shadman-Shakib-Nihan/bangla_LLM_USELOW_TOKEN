"""Rebuild full evidence passage texts for a review CSV without altering it.

The input CSV is read-only. A new CSV is written next to it with the suffix
``_with_context.csv`` and exactly three appended columns:

* ``evidence_passage_text`` - full parent passage for the primary evidence ID
* ``alternate_evidence_texts`` - full parent passages for alternate IDs
* ``removed_evidence_texts`` - audit-only reference texts for removed IDs

Resolution rule (documented, deterministic):

* Regular IDs are resolved through the parent index built from
  ``data/processed/corpus_chunks.jsonl`` (``parent_id``). Because chunk rows
  only contain chunk text, the *full* parent text is read from
  ``data/processed/corpus.jsonl`` (``passage_id``), where one record exists per
  parent. When several chunk rows share a parent ID, the parent-level text is
  used once; chunks are never concatenated.
* IDs beginning with ``tydi_`` are resolved from the actual TyDi QA GoldP
  parquet contexts (``data/raw/tydiqa_goldp/*.parquet``) using the same
  ``tydi_passage_id`` hash as ``src.corpus``. The regular corpus is not used as
  a substitute for TyDi contexts.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "results/independent_final_review/combined_final_accepted.csv"
DEFAULT_CORPUS = PROJECT_ROOT / "data/processed/corpus.jsonl"
DEFAULT_CHUNKS = PROJECT_ROOT / "data/processed/corpus_chunks.jsonl"
DEFAULT_TYDI = {
    "train": PROJECT_ROOT / "data/raw/tydiqa_goldp/train.parquet",
    "validation": PROJECT_ROOT / "data/raw/tydiqa_goldp/validation.parquet",
}

NEW_COLUMNS = ("evidence_passage_text", "alternate_evidence_texts", "removed_evidence_texts")
ALT_SEP = "\n--- ALTERNATE PASSAGE ---\n"
REM_SEP = "\n--- REMOVED PASSAGE ---\n"
OUTPUT_SUFFIX = "_with_context.csv"

PRIMARY_ID_CANDIDATES = ("evidence_passage_id", "passage_id")
ANSWER_CANDIDATES = ("gold_answer", "answer")
ALT_ID_CANDIDATES = ("alternate_evidence_ids",)
REMOVED_ID_CANDIDATES = ("removed_evidence_ids",)
EXISTING_TEXT_COLUMN = "passage_text"


def _pick(
    fieldnames: Sequence[str],
    candidates: Sequence[str],
    label: str,
    *,
    required: bool = True,
) -> str | None:
    for name in candidates:
        if name in fieldnames:
            return name
    if required:
        raise ValueError(f"input CSV has no {label} column (looked for {list(candidates)})")
    return None


def read_csv(path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    csv.field_size_limit(sys.maxsize)
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    return fieldnames, rows


def load_parent_texts(path: str | Path = DEFAULT_CORPUS) -> dict[str, str]:
    """Map parent passage ID -> full parent text from the parent-level corpus."""
    out: dict[str, str] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[str(rec["passage_id"])] = str(rec["text"])
    return out


def load_parent_chunk_counts(path: str | Path = DEFAULT_CHUNKS) -> dict[str, int]:
    """Count chunk rows per parent ID to detect parents that were split."""
    counts: Counter[str] = Counter()
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            counts[str(rec["parent_id"])] += 1
    return dict(counts)


def load_tydi_contexts(
    paths: Mapping[str, str | Path] | None = None,
) -> dict[str, str]:
    """Map ``tydi_`` ID -> full context from the real TyDi parquet source."""
    from src.corpus import iter_tydi_bengali, tydi_passage_id

    selected = paths or DEFAULT_TYDI
    out: dict[str, str] = {}
    for path in selected.values():
        for rec in iter_tydi_bengali(Path(path)):
            out.setdefault(tydi_passage_id(rec["context"]), rec["context"])
    return out


def parse_ids(value: Any) -> list[str]:
    """Parse an ID-list cell; supports empty, ``a;b`` and JSON-list forms."""
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
        if isinstance(parsed, str):
            text = parsed.strip()
            if not text:
                return []
    return [part.strip() for part in text.split(";") if part.strip()]


def resolve_id(
    passage_id: str,
    parents: Mapping[str, str],
    tydi: Mapping[str, str],
) -> tuple[str | None, str]:
    if passage_id.startswith("tydi_"):
        return tydi.get(passage_id), "tydi"
    return parents.get(passage_id), "regular"


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def build_rows(
    rows: Sequence[Mapping[str, str]],
    parents: Mapping[str, str],
    tydi: Mapping[str, str],
    *,
    parent_chunk_counts: Mapping[str, int] | None = None,
    id_column: str = "passage_id",
    answer_column: str = "answer",
    alt_column: str | None = "alternate_evidence_ids",
    removed_column: str | None = "removed_evidence_ids",
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Return copied rows with three appended text columns plus a report."""
    out_rows: list[dict[str, str]] = []
    primary_missing: list[dict[str, str]] = []
    alternate_missing: list[dict[str, str]] = []
    removed_missing: list[dict[str, str]] = []
    nfc_not_found: list[dict[str, str]] = []
    nfc_empty_answer: list[str] = []
    existing_mismatches: list[dict[str, Any]] = []
    chunked_used: set[str] = set()
    tydi_lookups = 0
    regular_lookups = 0
    primary_found = 0
    alternate_ids = 0
    removed_ids = 0
    nfc_checked = 0
    nfc_unchecked_missing_primary = 0

    def _resolve(pid: str) -> str | None:
        nonlocal tydi_lookups, regular_lookups
        text, source = resolve_id(pid, parents, tydi)
        if source == "tydi":
            tydi_lookups += 1
        else:
            regular_lookups += 1
        return text

    def _note_chunked(pid: str) -> None:
        if (
            parent_chunk_counts
            and pid
            and not pid.startswith("tydi_")
            and parent_chunk_counts.get(pid, 0) > 1
        ):
            chunked_used.add(pid)

    for row in rows:
        record_id = str(row.get("source_record_id", ""))
        primary_id = str(row.get(id_column, "")).strip()
        primary_text = _resolve(primary_id) if primary_id else None
        if primary_text is not None:
            primary_found += 1
        else:
            primary_missing.append({"source_record_id": record_id, "passage_id": primary_id})
        _note_chunked(primary_id)

        alt_texts: list[str] = []
        for alt_id in parse_ids(row.get(alt_column) if alt_column else None):
            alternate_ids += 1
            _note_chunked(alt_id)
            text = _resolve(alt_id)
            if text is None:
                alternate_missing.append(
                    {"source_record_id": record_id, "evidence_id": alt_id}
                )
            else:
                alt_texts.append(text)

        removed_texts: list[str] = []
        for removed_id in parse_ids(row.get(removed_column) if removed_column else None):
            removed_ids += 1
            _note_chunked(removed_id)
            text = _resolve(removed_id)
            if text is None:
                removed_missing.append(
                    {"source_record_id": record_id, "evidence_id": removed_id}
                )
            else:
                removed_texts.append(text)

        answer = str(row.get(answer_column, ""))
        if not nfc(answer).strip():
            nfc_empty_answer.append(record_id)
        elif primary_text is None:
            nfc_unchecked_missing_primary += 1
        else:
            nfc_checked += 1
            if nfc(answer) not in nfc(primary_text):
                nfc_not_found.append({"source_record_id": record_id, "answer": answer})

        existing_text = row.get(EXISTING_TEXT_COLUMN)
        if existing_text and primary_text is not None and existing_text != primary_text:
            existing_mismatches.append(
                {
                    "source_record_id": record_id,
                    "passage_id": primary_id,
                    "existing_len": len(existing_text),
                    "rebuilt_len": len(primary_text),
                }
            )

        copied = dict(row)
        copied["evidence_passage_text"] = primary_text or ""
        copied["alternate_evidence_texts"] = ALT_SEP.join(alt_texts)
        copied["removed_evidence_texts"] = REM_SEP.join(removed_texts)
        out_rows.append(copied)

    report: dict[str, Any] = {
        "input_rows": len(rows),
        "output_rows": len(out_rows),
        "primary_found": primary_found,
        "primary_missing": primary_missing,
        "alternate_ids": alternate_ids,
        "alternate_missing": alternate_missing,
        "removed_ids": removed_ids,
        "removed_missing": removed_missing,
        "tydi_lookups": tydi_lookups,
        "regular_lookups": regular_lookups,
        "nfc_checked": nfc_checked,
        "nfc_not_found": nfc_not_found,
        "nfc_empty_answer": nfc_empty_answer,
        "nfc_unchecked_missing_primary": nfc_unchecked_missing_primary,
        "existing_text_mismatches": existing_mismatches,
        "chunked_parent_ids_used": sorted(chunked_used),
    }
    return out_rows, report


def _select_samples(rows: Sequence[Mapping[str, str]], limit: int = 5) -> list[dict[str, str]]:
    picks: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = (
            str(row.get("category", "")),
            "tydi" if str(row.get("passage_id", "")).startswith("tydi_") else "regular",
        )
        if key in seen:
            continue
        seen.add(key)
        picks.append(dict(row))
        if len(picks) >= limit:
            break
    for row in rows:
        if len(picks) >= limit:
            break
        if row not in picks:
            picks.append(dict(row))
    return picks


def _assert_preserved(
    original: Sequence[Mapping[str, str]],
    rebuilt: Sequence[Mapping[str, str]],
    fieldnames: Sequence[str],
) -> None:
    if len(original) != len(rebuilt):
        raise AssertionError("row count changed during rebuild")
    for index, (old, new) in enumerate(zip(original, rebuilt)):
        for column in fieldnames:
            if new.get(column) != old.get(column):
                raise AssertionError(
                    f"original value changed at row {index}, column {column!r}"
                )


def rebuild_csv(
    input_path: str | Path = DEFAULT_INPUT,
    output_path: str | Path | None = None,
    *,
    parents: Mapping[str, str] | None = None,
    tydi: Mapping[str, str] | None = None,
    parent_chunk_counts: Mapping[str, int] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Write ``<input>_with_context.csv``; never modify the input file."""
    source = Path(input_path)
    target = (
        Path(output_path)
        if output_path is not None
        else source.with_name(source.stem + OUTPUT_SUFFIX)
    )
    if target.resolve() == source.resolve():
        raise ValueError("output path must differ from the input path")

    fieldnames, rows = read_csv(source)
    if not fieldnames:
        raise ValueError("input CSV has no header row")
    id_column = _pick(fieldnames, PRIMARY_ID_CANDIDATES, "evidence passage id")
    answer_column = _pick(fieldnames, ANSWER_CANDIDATES, "gold answer")
    alt_column = _pick(fieldnames, ALT_ID_CANDIDATES, "alternate evidence ids", required=False)
    removed_column = _pick(
        fieldnames, REMOVED_ID_CANDIDATES, "removed evidence ids", required=False
    )
    assert id_column is not None and answer_column is not None

    existing_new_values = {
        column: sum(1 for row in rows if (row.get(column) or "").strip())
        for column in NEW_COLUMNS
        if column in fieldnames
    }
    nonempty = {column: count for column, count in existing_new_values.items() if count}
    if nonempty and not force:
        raise ValueError(
            "input already contains non-empty values in "
            f"{nonempty}; rerun with force=True after approval"
        )

    if parents is None:
        parents = load_parent_texts()
        if parent_chunk_counts is None:
            parent_chunk_counts = load_parent_chunk_counts()
    if tydi is None:
        tydi = load_tydi_contexts()

    out_rows, report = build_rows(
        rows,
        parents,
        tydi,
        parent_chunk_counts=parent_chunk_counts,
        id_column=id_column,
        answer_column=answer_column,
        alt_column=alt_column,
        removed_column=removed_column,
    )
    _assert_preserved(
        rows,
        out_rows,
        [column for column in fieldnames if column not in NEW_COLUMNS],
    )

    out_fields = list(fieldnames) + [
        column for column in NEW_COLUMNS if column not in fieldnames
    ]
    csv.field_size_limit(sys.maxsize)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=out_fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(out_rows)

    report.update(
        {
            "input_path": str(source),
            "output_path": str(target),
            "output_columns": out_fields,
            "existing_new_column_values": existing_new_values,
            "samples": _select_samples(out_rows),
        }
    )
    return report


def print_report(report: Mapping[str, Any]) -> None:
    print(f"1. Total input rows: {report['input_rows']}")
    print(f"2. Total output rows: {report['output_rows']}")
    print(f"3. Rows with primary evidence passage found: {report['primary_found']}")
    print(f"4. Rows with missing primary passage IDs: {len(report['primary_missing'])}")
    print("5. Missing primary passage IDs and affected record IDs:")
    if report["primary_missing"]:
        for item in report["primary_missing"]:
            print(f"   - {item['passage_id']!r} (record {item['source_record_id']})")
    else:
        print("   none")
    print(
        f"6. Missing alternate evidence IDs: {len(report['alternate_missing'])} "
        f"(of {report['alternate_ids']} alternate IDs)"
    )
    for item in report["alternate_missing"]:
        print(f"   - {item['evidence_id']!r} (record {item['source_record_id']})")
    print(
        f"7. Missing removed evidence IDs: {len(report['removed_missing'])} "
        f"(of {report['removed_ids']} removed IDs)"
    )
    for item in report["removed_missing"]:
        print(f"   - {item['evidence_id']!r} (record {item['source_record_id']})")
    print(
        "8. Rows where NFC-normalized gold answer is NOT found in "
        f"evidence_passage_text: {len(report['nfc_not_found'])}"
    )
    for item in report["nfc_not_found"]:
        print(f"   - {item['source_record_id']}: {item['answer']!r}")
    print(
        f"   (NFC checked: {report['nfc_checked']}; empty gold answer: "
        f"{len(report['nfc_empty_answer'])}; skipped due to missing primary: "
        f"{report['nfc_unchecked_missing_primary']})"
    )
    print(
        f"9. Lookups: TyDi={report['tydi_lookups']}, regular={report['regular_lookups']} "
        "(primary + alternate + removed)"
    )
    print(
        "   Existing passage_text values differing from rebuilt parent text: "
        f"{len(report['existing_text_mismatches'])} (left unchanged)"
    )
    for item in report["existing_text_mismatches"]:
        print(
            f"   - {item['source_record_id']} ({item['passage_id']}): "
            f"existing {item['existing_len']} chars vs rebuilt {item['rebuilt_len']}"
        )
    print(
        "   Parents referenced by any evidence ID that had multiple chunk rows "
        f"(resolved to one full parent text): {len(report['chunked_parent_ids_used'])}"
    )
    print(f"13. Output file: {report['output_path']}")
    print("14. Sample output rows:")
    for row in report["samples"]:
        print(
            "   - "
            f"{row.get('source_record_id', '')} | {row.get('category', '')} | "
            f"{row.get('passage_id', '')} | answer={row.get('answer', '')!r} | "
            f"evidence={row.get('evidence_passage_text', '')[:80]!r} | "
            f"alternates={len(row.get('alternate_evidence_texts', ''))} chars | "
            f"removed={len(row.get('removed_evidence_texts', ''))} chars"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow replacing non-empty values in existing new columns",
    )
    args = parser.parse_args(argv)
    report = rebuild_csv(args.input, args.output, force=args.force)
    print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
