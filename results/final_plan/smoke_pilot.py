from __future__ import annotations

import csv
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "results/final_plan"
sys.path.insert(0, str(PLAN))
sys.path.insert(0, str(ROOT / "bangla-rag"))

from test_freeze_hashes import hash_mismatches, load_config, load_manifest, verify_manifest  # noqa: E402

from src.batch2_gemini import (  # noqa: E402
    GeminiCallSpec,
    GeminiClient,
    SQLiteGeminiCache,
    parse_json_text,
)


GENERATION_CALLS = ROOT / "bangla-rag/results/phase5_v3/calls.jsonl"
GENERATION_CACHE = ROOT / "bangla-rag/results/phase5_v3/cache.sqlite"
JUDGE_ROWS = ROOT / "results/judge_validation/model_judge_v1/joined_rows.csv"
JUDGE_CACHE = ROOT / "results/judge_validation/model_judge_v1/judge_cache.sqlite"
JUDGE_REPORTS = [
    ROOT / "results/judge_validation/model_judge_v1/judge_v3_report.jsonl",
    ROOT / "results/judge_validation/model_judge_v1/judge_v3_tune.jsonl",
]
JUDGE_CONFIG = ROOT / "results/judge_validation/model_judge_v1/judge_config.json"
JUDGE_PROMPT = ROOT / "results/judge_validation/model_judge_v1/judge_prompt_FROZEN.md"
SMOKE_DIR = PLAN / "smoke"
RESUME_PATH = SMOKE_DIR / "generation_resume.jsonl"
JUDGE_OUT = SMOKE_DIR / "judge_records.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def sqlite_count(path: Path) -> int:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return int(con.execute("SELECT COUNT(*) FROM responses").fetchone()[0])
    finally:
        con.close()


def collect_hashes() -> dict[str, str]:
    import hashlib

    manifest = load_manifest()
    result = {}
    for rel_path in manifest["paths"]:
        path = ROOT / rel_path
        result[rel_path] = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "MISSING"
    return result


def generation_answer_cache() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    calls = read_jsonl(GENERATION_CALLS)
    sqlite_hashes = set()
    con = sqlite3.connect(f"file:{GENERATION_CACHE}?mode=ro", uri=True)
    try:
        sqlite_hashes = {row[0] for row in con.execute("SELECT prompt_hash FROM responses")}
    finally:
        con.close()
    cache: dict[str, dict[str, Any]] = {}
    duplicate_keys = 0
    for row in calls:
        key = f"{row['model']}|{json.dumps(row['thinking_setting'], sort_keys=True)}|{row['prompt_hash']}"
        if key in cache:
            duplicate_keys += 1
        cache[key] = row
    stats = {
        "calls_rows": len(calls),
        "unique_answer_cache_keys": len(cache),
        "duplicate_keys": duplicate_keys,
        "sqlite_generation_cache_rows": len(sqlite_hashes),
        "calls_prompt_hashes_present_in_sqlite": sum(
            1 for row in calls if row["prompt_hash"] in sqlite_hashes
        ),
        "note": "Pilot generation smoke uses the recorded pilot answer cache; the recorded prompt hashes are present in the SQLite generation cache and no API call is attempted.",
    }
    return cache, stats


def resume_generation(cache: dict[str, dict[str, Any]], reset: bool = False) -> dict[str, Any]:
    if reset or not RESUME_PATH.exists():
        write_jsonl(RESUME_PATH, [])
    existing = read_jsonl(RESUME_PATH)
    done = {row["key"] for row in existing}
    pending = [key for key in cache if key not in done]
    appended = []
    for key in sorted(pending):
        appended.append(
            {
                "key": key,
                "cache_hit": True,
                "new_call": False,
                "source": "pilot_answer_cache",
            }
        )
    with RESUME_PATH.open("a", encoding="utf-8") as fh:
        for record in appended:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    all_records = read_jsonl(RESUME_PATH)
    return {
        "rows_before": len(existing),
        "rows_appended": len(appended),
        "rows_after": len(all_records),
        "new_calls": sum(1 for row in appended if row.get("new_call")),
        "cache_hits": sum(1 for row in appended if row.get("cache_hit")),
    }


def read_judge_rows() -> list[dict[str, str]]:
    with JUDGE_ROWS.open(encoding="utf-8", newline="") as fh:
        return [row for row in csv.DictReader(fh) if row["split"] in {"tune", "report"} and row["source"] == "pilot"]


def make_spec(row: dict[str, str], config: dict[str, Any], template: str) -> GeminiCallSpec:
    prompt = template.format(
        question=row["question"],
        gold_answer=row["gold_answer"],
        context=row["context_sent"] or "NO CONTEXT",
        model_answer=row["model_answer"],
    )
    return GeminiCallSpec(
        model=config["model_accepted"],
        prompt=prompt,
        temperature=config["temperature"],
        seed=config["api_seed"],
        max_output_tokens=config["max_output_tokens"],
        response_schema=config["response_schema"],
        thinking_budget=config["thinking_budget"],
    )


def judge_smoke() -> dict[str, Any]:
    config = json.loads(JUDGE_CONFIG.read_text(encoding="utf-8"))
    template = JUDGE_PROMPT.read_text(encoding="utf-8")
    rows = read_judge_rows()
    specs = [(row, make_spec(row, config, template)) for row in rows]
    cache_before = sqlite_count(JUDGE_CACHE)
    con = sqlite3.connect(f"file:{JUDGE_CACHE}?mode=ro", uri=True)
    try:
        cached_keys = {row[0] for row in con.execute("SELECT cache_key FROM responses")}
    finally:
        con.close()
    missing = [
        row["qualified_row_id"]
        for row, spec in specs
        if spec.cache_key() not in cached_keys
    ]
    if missing:
        raise SystemExit(f"[stop] {len(missing)} pilot judge prompts are not cached; no API call attempted")

    judge_cache = SQLiteGeminiCache(JUDGE_CACHE)
    client = GeminiClient(api_key="", cache=judge_cache, timeout=1)

    def forbidden_request(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("API call attempted during smoke test")

    client._request = forbidden_request
    prior = {
        record["qualified_row_id"]: record
        for path in JUDGE_REPORTS
        for record in read_jsonl(path)
    }
    records = []
    mismatches = []
    try:
        for row, spec in specs:
            result = client.generate(spec, use_cache=True)
            if not result.cached:
                raise AssertionError("uncached judge result during smoke test")
            parsed = parse_json_text(result.text)
            expected = prior.get(row["qualified_row_id"], {})
            for key in ("correct", "supported", "abstain_appropriate"):
                if parsed.get(key) != expected.get(f"judge_{key}"):
                    mismatches.append({"qualified_row_id": row["qualified_row_id"], "field": key})
            records.append(
                {
                    "qualified_row_id": row["qualified_row_id"],
                    "source": row["source"],
                    "split": row["split"],
                    "config": row["config"],
                    "cache_key": result.cache_key,
                    "cache_hit": result.cached,
                    "new_call": False,
                    "judge_correct": parsed.get("correct"),
                    "judge_supported": parsed.get("supported"),
                    "judge_abstain_appropriate": parsed.get("abstain_appropriate"),
                }
            )
    finally:
        judge_cache.conn.close()
    write_jsonl(JUDGE_OUT, records)
    cache_after = sqlite_count(JUDGE_CACHE)
    return {
        "pilot_judge_rows": len(rows),
        "cache_hits": sum(1 for record in records if record["cache_hit"]),
        "new_calls": 0,
        "cache_rows_before": cache_before,
        "cache_rows_after": cache_after,
        "cache_rows_changed": cache_after - cache_before,
        "label_mismatches_vs_frozen_report": mismatches,
    }


def main() -> int:
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    config = load_config()
    verify_manifest()
    before = collect_hashes()
    write_json(PLAN / "protected_before.json", before)

    generation_cache, generation_stats = generation_answer_cache()
    first = resume_generation(generation_cache, reset=True)
    second = resume_generation(generation_cache, reset=False)
    judge_stats = judge_smoke()

    verify_manifest()
    after = collect_hashes()
    write_json(PLAN / "protected_after.json", after)
    mismatches = hash_mismatches()
    report = {
        "status": "complete_zero_new_api_calls" if not mismatches else "stopped_hash_mismatch",
        "config_status": config["status"],
        "usd_hard_cap": config["billing"]["usd_hard_cap"],
        "estimated_fresh_calls": 0,
        "estimated_cost_usd": 0.0,
        "under_usd_hard_cap": 0.0 < config["billing"]["usd_hard_cap"],
        "generation": generation_stats,
        "generation_resume": {
            "first_pass": first,
            "second_pass": second,
            "resume_verified": second["rows_appended"] == 0 and second["new_calls"] == 0,
            "zero_new_calls": first["new_calls"] == 0 and second["new_calls"] == 0,
        },
        "judge": judge_stats,
        "judge_execution_verified": judge_stats["new_calls"] == 0
        and judge_stats["cache_hits"] == judge_stats["pilot_judge_rows"]
        and judge_stats["cache_rows_changed"] == 0
        and not judge_stats["label_mismatches_vs_frozen_report"],
        "protected_hash_mismatches": mismatches,
        "protected_hashes_equal": before == after and not mismatches,
        "api_calls_attempted": 0,
        "api_key_printed": False,
        "billing_changed": False,
        "outputs": {
            "generation_resume": str(RESUME_PATH.relative_to(ROOT)),
            "judge_records": str(JUDGE_OUT.relative_to(ROOT)),
        },
    }
    write_json(PLAN / "smoke_pilot_report.json", report)
    print(json.dumps({
        "status": report["status"],
        "generation_zero_new_calls": report["generation_resume"]["zero_new_calls"],
        "judge_execution_verified": report["judge_execution_verified"],
        "protected_hashes_equal": report["protected_hashes_equal"],
        "api_calls_attempted": report["api_calls_attempted"],
    }, indent=2))
    return 0 if report["status"] == "complete_zero_new_api_calls" else 3


if __name__ == "__main__":
    raise SystemExit(main())
