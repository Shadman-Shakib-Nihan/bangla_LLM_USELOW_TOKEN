from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src import rebuild_context as rc
from src.corpus import tydi_passage_id

COLUMNS = [
    "source_record_id",
    "answer",
    "passage_id",
    "passage_text",
    "alternate_evidence_ids",
    "removed_evidence_ids",
    "category",
]


def _row(**overrides: str) -> dict[str, str]:
    base = {
        "source_record_id": "r1",
        "answer": "উত্তর",
        "passage_id": "p1",
        "passage_text": "পুরো অনুচ্ছেদ",
        "alternate_evidence_ids": "",
        "removed_evidence_ids": "",
        "category": "answerable",
    }
    base.update(overrides)
    return base


def _write_csv(path: Path, rows: list[dict[str, str]], columns: list[str] = COLUMNS) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def test_regular_parent_lookup_uses_full_parent_text() -> None:
    parents = {"p1": "FULL PARENT TEXT"}
    out, report = rc.build_rows([_row()], parents, {})
    assert out[0]["evidence_passage_text"] == "FULL PARENT TEXT"
    assert report["primary_found"] == 1
    assert report["regular_lookups"] == 1
    assert report["tydi_lookups"] == 0


def test_tydi_lookup_uses_parquet_source(tmp_path: Path) -> None:
    import pandas as pd

    context = "টাইডি প্রসঙ্গের সম্পূর্ণ লেখা"
    frame = pd.DataFrame(
        [
            {
                "id": "bengali-test-1",
                "title": "শিরোনাম",
                "context": context,
                "question": "প্রশ্ন?",
                "answers": {"text": ["টাইডি"], "answer_start": [0]},
            }
        ]
    )
    parquet = tmp_path / "train.parquet"
    frame.to_parquet(parquet, index=False)

    tydi = rc.load_tydi_contexts({"train": parquet})
    passage_id = tydi_passage_id(context)
    assert tydi[passage_id] == context

    out, report = rc.build_rows(
        [_row(passage_id=passage_id, passage_text=context, answer="টাইডি")], {}, tydi
    )
    assert out[0]["evidence_passage_text"] == context
    assert report["tydi_lookups"] == 1
    assert report["regular_lookups"] == 0


def test_missing_primary_is_reported_and_left_empty() -> None:
    out, report = rc.build_rows(
        [_row(source_record_id="r9", passage_id="does-not-exist")], {}, {}
    )
    assert out[0]["evidence_passage_text"] == ""
    assert report["primary_found"] == 0
    assert report["primary_missing"] == [
        {"source_record_id": "r9", "passage_id": "does-not-exist"}
    ]


def test_multiple_alternate_ids_keep_order_and_separator() -> None:
    parents = {"p1": "P", "a1": "ALT ONE", "a2": "ALT TWO"}
    out, report = rc.build_rows(
        [_row(alternate_evidence_ids="a1;a2")], parents, {}
    )
    assert out[0]["alternate_evidence_texts"] == "ALT ONE" + rc.ALT_SEP + "ALT TWO"
    assert report["alternate_ids"] == 2
    assert report["alternate_missing"] == []


def test_multiple_removed_ids_keep_order_and_separator() -> None:
    parents = {"p1": "P", "x1": "REM ONE", "x2": "REM TWO"}
    out, report = rc.build_rows([_row(removed_evidence_ids="x1;x2")], parents, {})
    assert out[0]["removed_evidence_texts"] == "REM ONE" + rc.REM_SEP + "REM TWO"
    assert report["removed_ids"] == 2
    assert report["removed_missing"] == []


def test_empty_evidence_fields_produce_empty_texts() -> None:
    out, report = rc.build_rows(
        [_row(alternate_evidence_ids="", removed_evidence_ids="")], {"p1": "P"}, {}
    )
    assert out[0]["alternate_evidence_texts"] == ""
    assert out[0]["removed_evidence_texts"] == ""
    assert report["alternate_ids"] == 0
    assert report["removed_ids"] == 0
    assert report["alternate_missing"] == []
    assert report["removed_missing"] == []


def test_alternate_missing_is_reported_but_found_texts_kept() -> None:
    parents = {"p1": "P", "a1": "ALT"}
    out, report = rc.build_rows(
        [_row(source_record_id="r3", alternate_evidence_ids="a1;missing")], parents, {}
    )
    assert out[0]["alternate_evidence_texts"] == "ALT"
    assert report["alternate_missing"] == [
        {"source_record_id": "r3", "evidence_id": "missing"}
    ]


def test_nfc_matching_normalizes_answer_and_passage() -> None:
    # Answer in NFD, passage in NFC.
    out, report = rc.build_rows(
        [_row(answer="cafe\u0301", passage_id="p1")],
        {"p1": "un café noir"},
        {},
    )
    assert report["nfc_not_found"] == []
    # Answer in NFC, passage in NFD.
    out, report = rc.build_rows(
        [_row(answer="café", passage_id="p1")],
        {"p1": "un cafe\u0301 noir"},
        {},
    )
    assert report["nfc_not_found"] == []


def test_answer_not_found_is_reported() -> None:
    out, report = rc.build_rows(
        [_row(source_record_id="r4", answer="absent", passage_id="p1")],
        {"p1": "completely different text"},
        {},
    )
    assert report["nfc_not_found"] == [{"source_record_id": "r4", "answer": "absent"}]


def test_empty_answer_is_not_treated_as_a_match() -> None:
    out, report = rc.build_rows(
        [_row(source_record_id="r5", answer="", passage_id="p1")], {"p1": "text"}, {}
    )
    assert report["nfc_empty_answer"] == ["r5"]
    assert report["nfc_not_found"] == []


def test_duplicate_parent_ids_resolve_to_one_full_parent_text() -> None:
    parents = {"dup": "FULL PARENT TEXT"}
    out, report = rc.build_rows(
        [_row(passage_id="dup")], parents, {}, parent_chunk_counts={"dup": 3}
    )
    assert out[0]["evidence_passage_text"] == "FULL PARENT TEXT"
    assert report["chunked_parent_ids_used"] == ["dup"]


def test_load_parent_texts_and_chunk_counts(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        json.dumps({"passage_id": "p1", "parent_id": "p1", "text": "ONE"}, ensure_ascii=False)
        + "\n"
        + json.dumps({"passage_id": "p2", "parent_id": "p2", "text": "TWO"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text(
        "\n".join(
            json.dumps({"passage_id": f"p1::c{i}", "parent_id": "p1", "text": f"C{i}"})
            for i in range(3)
        )
        + "\n"
        + json.dumps({"passage_id": "p2", "parent_id": "p2", "text": "TWO"})
        + "\n",
        encoding="utf-8",
    )
    assert rc.load_parent_texts(corpus) == {"p1": "ONE", "p2": "TWO"}
    assert rc.load_parent_chunk_counts(chunks) == {"p1": 3, "p2": 1}


def test_rebuild_csv_preserves_original_columns_values_and_order(tmp_path: Path) -> None:
    rows = [
        _row(source_record_id="r1", passage_id="p1", answer="উত্তর"),
        _row(source_record_id="r2", passage_id="p2", answer="দুই", category="removed_evidence"),
        _row(source_record_id="r3", passage_id="tydi_abc", answer="তিন", category="naturally_unanswerable"),
    ]
    source = tmp_path / "input.csv"
    _write_csv(source, rows)
    target = tmp_path / "input_with_context.csv"
    before = source.read_bytes()

    report = rc.rebuild_csv(
        source,
        target,
        parents={"p1": "P ONE", "p2": "P TWO"},
        tydi={"tydi_abc": "T THREE"},
    )

    fields, out = _read_csv(target)
    assert fields == COLUMNS + list(rc.NEW_COLUMNS)
    assert [r["source_record_id"] for r in out] == ["r1", "r2", "r3"]
    for original, rebuilt in zip(rows, out):
        for column in COLUMNS:
            assert rebuilt[column] == original[column]
    assert out[0]["evidence_passage_text"] == "P ONE"
    assert out[2]["evidence_passage_text"] == "T THREE"
    assert report["output_rows"] == 3
    assert report["output_path"] == str(target)
    assert source.read_bytes() == before


def test_rebuild_csv_refuses_nonempty_existing_new_columns_without_force(
    tmp_path: Path,
) -> None:
    columns = COLUMNS + ["evidence_passage_text"]
    rows = [dict(_row(), evidence_passage_text="existing value")]
    source = tmp_path / "input.csv"
    _write_csv(source, rows, columns)
    target = tmp_path / "out.csv"

    with pytest.raises(ValueError, match="non-empty values"):
        rc.rebuild_csv(source, target, parents={"p1": "P"}, tydi={})

    report = rc.rebuild_csv(
        source, target, parents={"p1": "P"}, tydi={}, force=True
    )
    assert report["output_rows"] == 1
    _, out = _read_csv(target)
    assert out[0]["evidence_passage_text"] == "P"


def test_rebuild_csv_rejects_output_equal_to_input(tmp_path: Path) -> None:
    source = tmp_path / "input.csv"
    _write_csv(source, [_row()])
    with pytest.raises(ValueError, match="must differ"):
        rc.rebuild_csv(source, source, parents={"p1": "P"}, tydi={})


def test_parse_ids_handles_empty_semicolon_and_json_forms() -> None:
    assert rc.parse_ids("") == []
    assert rc.parse_ids(None) == []
    assert rc.parse_ids("a; b ;;c") == ["a", "b", "c"]
    assert rc.parse_ids('["a", "b"]') == ["a", "b"]
