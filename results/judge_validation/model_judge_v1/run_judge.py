from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROJECT_ROOT = ROOT / "bangla-rag"
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")
from src.batch2_gemini import (  # noqa: E402
    GeminiAPIError,
    GeminiCallSpec,
    GeminiClient,
    SQLiteGeminiCache,
    parse_json_text,
)

EXPECTED = {
    "correct": {"yes", "partly", "no", "abstained"},
    "supported": {"yes", "partly", "no", "n/a"},
    "abstain_appropriate": {"yes", "no", "n/a"},
}
FORBIDDEN_TEMPLATE = ("{config}", "answer_correct", "human_correct", "human_supported", "bucket_hint")
LEDGER_PATH = HERE / "cost_ledger.json"
COST_ESTIMATE_PATH = HERE / "cost_estimate.json"
CALL_LOG_PATH = HERE / "judge_call_log.jsonl"
OTHER_MODELS = HERE / "other_models"
MIN_CALL_INTERVAL_S = 4.3
_last_request_time = 0.0


def sanitize(text: Any) -> str:
    value = str(text or "")
    key = os.environ.get("GEMINI_API_KEY") or ""
    if key:
        value = value.replace(key, "[REDACTED_KEY]")
    return re.sub(r"AIza[0-9A-Za-z_\-]{10,}", "[REDACTED_KEY]", value)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_rows() -> list[dict[str, str]]:
    with (HERE / "joined_rows.csv").open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def render(template: str, row: dict[str, str]) -> str:
    return template.format(
        question=row["question"],
        gold_answer=row["gold_answer"],
        context=row["context_sent"] or "NO CONTEXT",
        model_answer=row["model_answer"],
    )


def cohen_kappa(a: list[str], b: list[str]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    labels = sorted(set(a) | set(b))
    po = sum(1 for x, y in zip(a, b) if x == y) / len(a)
    pa = Counter(a)
    pb = Counter(b)
    pe = sum((pa[label] / len(a)) * (pb[label] / len(b)) for label in labels)
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return (po - pe) / (1 - pe)


def agreement_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"n": len(rows), "columns": {}}
    for column in EXPECTED:
        human = [str(r.get("human_" + column, "")) for r in rows]
        judge = [str(r.get("judge_" + column, "")) for r in rows]
        agree = sum(1 for x, y in zip(human, judge) if x == y)
        result["columns"][column] = {
            "n": len(rows),
            "agreement": round(agree / len(rows), 6) if rows else 0.0,
            "kappa": round(cohen_kappa(human, judge), 6),
            "agreed": agree,
        }
    return result


def markdown_summary(version: str, split: str, summary: dict[str, Any], status: str) -> str:
    lines = [
        f"# Judge agreement: {version} on {split}", "",
        f"status: **{status}**", "",
        f"n = **{summary['n']}**", "",
        "| column | agreement | kappa | agreed | n |",
        "|---|---:|---:|---:|---:|",
    ]
    for column, values in summary["columns"].items():
        lines.append(
            f"| {column} | {values['agreement']:.4f} | {values['kappa']:.4f} | "
            f"{values['agreed']} | {values['n']} |"
        )
    return "\n".join(lines) + "\n"


def log_requests_today() -> int:
    if not CALL_LOG_PATH.exists():
        return 0
    day = time.strftime("%Y-%m-%d", time.gmtime())
    total = 0
    for line in CALL_LOG_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("date") == day and not record.get("cached"):
            total += 1
    return total


def log_call(entry: dict[str, Any]) -> None:
    entry["date"] = time.strftime("%Y-%m-%d", time.gmtime())
    fresh_so_far = log_requests_today()
    entry["requests_today"] = fresh_so_far + (1 if not entry.get("cached") else 0)
    with CALL_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def call_with_retry(
    client: GeminiClient, spec: GeminiCallSpec, qualified_row_id: str, min_interval: float
) -> tuple[Any, dict[str, Any]]:
    """429 stops immediately; 503 gets at most two attempts with a wait."""
    global _last_request_time
    for attempt in range(2):
        wait = min_interval - (time.monotonic() - _last_request_time)
        if wait > 0:
            time.sleep(wait)
        _last_request_time = time.monotonic()
        started = time.time()
        try:
            result = client.generate(spec, use_cache=True)
            meta = {
                "qualified_row_id": qualified_row_id,
                "model": spec.model,
                "http_status": 200,
                "latency_s": round(time.time() - started, 3),
                "attempt": attempt + 1,
                "cached": result.cached,
            }
            log_call(meta)
            return result, meta
        except GeminiAPIError as exc:
            meta = {
                "qualified_row_id": qualified_row_id,
                "model": spec.model,
                "http_status": exc.status,
                "latency_s": round(time.time() - started, 3),
                "attempt": attempt + 1,
                "cached": False,
                "error": sanitize(exc.body)[:200],
            }
            log_call(meta)
            if exc.status == 429 or not exc.is_transient or attempt == 1:
                raise
            time.sleep(2)
    raise RuntimeError("unreachable")


def load_ledger() -> dict[str, Any]:
    if LEDGER_PATH.exists():
        return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    return {"fresh_calls": 0, "cached_calls": 0, "cost_usd_est": 0.0, "runs": []}


def load_resume(out_path: Path, version: str, split: str, prompt_hash: str) -> list[dict[str, Any]]:
    if not out_path.exists():
        return []
    records: list[dict[str, Any]] = []
    stale = False
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            stale = True
            continue
        if (rec.get("version"), rec.get("split"), rec.get("prompt_sha256")) != (
            version, split, prompt_hash
        ):
            stale = True
            continue
        records.append(rec)
    if stale:
        backup = out_path.with_suffix(out_path.suffix + ".stale.bak")
        out_path.replace(backup)
        return []
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--split", choices=("tune", "report"), required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--limit", type=int, default=0, help="process at most N pending rows (0 = all)")
    parser.add_argument("--min-interval", type=float, default=MIN_CALL_INTERVAL_S)
    args = parser.parse_args()

    config = json.loads((HERE / "judge_config.json").read_text(encoding="utf-8"))
    template = (HERE / args.prompt).read_text(encoding="utf-8")
    template_hash = sha256_text(template)
    if any(token in template for token in FORBIDDEN_TEMPLATE):
        raise SystemExit("[stop] prompt template contains forbidden field")
    for placeholder in ("{question}", "{gold_answer}", "{context}", "{model_answer}"):
        if placeholder not in template:
            raise SystemExit(f"[stop] prompt template missing {placeholder}")

    estimate = json.loads(COST_ESTIMATE_PATH.read_text(encoding="utf-8"))
    per_call_cap = (
        estimate["mean_input_tokens_per_row"] / 1e6 * config["pricing"]["input_per_m_usd"]
        + estimate["assumed_output_tokens_per_row"] / 1e6 * config["pricing"]["output_per_m_usd"]
    )
    cost_cap = float(estimate["projected_worst_usd"])

    rows = [r for r in load_rows() if r["split"] == args.split]
    rows.sort(key=lambda r: (r["source"], r["row_id"]))
    out_path = HERE / f"judge_{args.version}_{args.split}.jsonl"
    records = load_resume(out_path, args.version, args.split, template_hash)
    done_ids = {r["qualified_row_id"] for r in records}
    pending = [r for r in rows if r["qualified_row_id"] not in done_ids]
    if args.limit > 0:
        pending = pending[: args.limit]

    cache = SQLiteGeminiCache(HERE / "judge_cache.sqlite")
    client = GeminiClient(cache=cache, timeout=90)
    fresh = 0
    cached = 0
    invalid = 0
    total_cost = 0.0
    error: dict[str, Any] | None = None
    status = "complete"

    started = est_started = json.dumps({
        "version": args.version,
        "split": args.split,
        "prompt_file": args.prompt,
        "prompt_sha256": template_hash,
        "resumed_records": len(records),
        "pending_rows": len(pending),
        "row_limit": args.limit,
        "cost_cap_usd": cost_cap,
    }, ensure_ascii=False)

    for row in pending:
        prompt = render(template, row)
        if any(token in prompt for token in ("Config:", "Human label:", "Scorer output:")):
            raise SystemExit("[stop] rendered prompt contains a forbidden field")
        ledger = load_ledger()
        if ledger["cost_usd_est"] + total_cost + per_call_cap > cost_cap:
            status = "stopped_cost_cap"
            error = {"reason": "approved cost estimate would be exceeded", "cost_cap_usd": cost_cap}
            break
        spec = GeminiCallSpec(
            model=config["model_accepted"],
            prompt=prompt,
            temperature=config["temperature"],
            seed=config["api_seed"],
            max_output_tokens=config["max_output_tokens"],
            response_schema=config["response_schema"],
            thinking_budget=config["thinking_budget"],
        )
        try:
            result, call_meta = call_with_retry(client, spec, row["qualified_row_id"], args.min_interval)
        except GeminiAPIError as exc:
            status = "stopped_api_error"
            error = {"http_status": exc.status, "message": sanitize(exc.body)[:500]}
            break
        except Exception as exc:
            status = "stopped_error"
            error = {"type": type(exc).__name__, "message": sanitize(str(exc))[:300]}
            break

        parsed: Any = None
        parse_error = ""
        try:
            parsed = parse_json_text(result.text)
            if not isinstance(parsed, dict):
                raise ValueError("judge output is not a JSON object")
            for key, allowed in EXPECTED.items():
                if parsed.get(key) not in allowed:
                    raise ValueError(f"invalid {key}={parsed.get(key)!r}")
            if not isinstance(parsed.get("reason"), str) or not parsed["reason"].strip():
                raise ValueError("missing reason")
        except Exception as exc:
            invalid += 1
            parse_error = sanitize(str(exc))[:200]
            parsed = {"correct": "", "supported": "", "abstain_appropriate": "", "reason": ""}

        if result.cached:
            cached += 1
            cost = 0.0
        else:
            fresh += 1
            usage = result.usage
            in_tokens = int(usage.input_tokens or 0)
            out_tokens = int(usage.output_tokens or 0) + int(usage.thinking_tokens or 0)
            cost = (
                in_tokens / 1e6 * config["pricing"]["input_per_m_usd"]
                + out_tokens / 1e6 * config["pricing"]["output_per_m_usd"]
            )
        total_cost += cost
        record = {
            "version": args.version,
            "split": args.split,
            "source": row["source"],
            "row_id": row["row_id"],
            "qualified_row_id": row["qualified_row_id"],
            "item_id": row["item_id"],
            "category": row["category"],
            "gold_typo": row["gold_typo"] == "True",
            "prompt_sha256": template_hash,
            "model": config["model_accepted"],
            "model_returned": config["model_returned"],
            "http_status": call_meta["http_status"],
            "latency_s": call_meta["latency_s"],
            "requests_today": log_requests_today(),
            "cache_key": result.cache_key,
            "cache_hit": result.cached,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "thinking_tokens": usage.thinking_tokens,
            "cost_usd_est": round(cost, 10),
            "raw_judge_text": result.text,
            "parse_error": parse_error,
            "judge_correct": parsed["correct"],
            "judge_supported": parsed["supported"],
            "judge_abstain_appropriate": parsed["abstain_appropriate"],
            "judge_reason": " ".join(str(parsed["reason"]).split()),
            "human_correct": row["human_correct"],
            "human_supported": row["human_supported"],
            "human_abstain_appropriate": row["abstain_appropriate"],
            "human_notes": row["notes"],
        }
        records.append(record)
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = agreement_summary(records)
    summary.update({
        "version": args.version,
        "split": args.split,
        "status": status,
        "prompt_file": args.prompt,
        "prompt_sha256": template_hash,
        "model": config["model_accepted"],
        "fresh_calls": fresh,
        "cached_calls": cached,
        "cost_usd_est": round(total_cost, 8),
        "invalid_outputs": invalid,
        "error": error,
    })
    write_json(HERE / f"agreement_{args.version}_{args.split}.json", summary)
    (HERE / f"agreement_{args.version}_{args.split}.md").write_text(
        markdown_summary(args.version, args.split, summary, status), encoding="utf-8"
    )

    ledger = load_ledger()
    ledger["fresh_calls"] += fresh
    ledger["cached_calls"] += cached
    ledger["cost_usd_est"] = round(ledger["cost_usd_est"] + total_cost, 8)
    ledger["runs"].append({
        "version": args.version, "split": args.split, "status": status,
        "fresh_calls": fresh, "cached_calls": cached,
        "cost_usd_est": round(total_cost, 8),
        "prompt_sha256": template_hash, "started": started,
    })
    write_json(LEDGER_PATH, ledger)

    print(json.dumps({
        "version": args.version, "split": args.split, "status": status,
        "n": summary["n"],
        "agreement": {k: v["agreement"] for k, v in summary["columns"].items()},
        "kappa": {k: v["kappa"] for k, v in summary["columns"].items()},
        "fresh": fresh, "cached": cached, "cost_usd_est": summary["cost_usd_est"],
        "invalid_outputs": invalid, "ledger_cost_usd_est": ledger["cost_usd_est"],
        "error": error,
    }, indent=2))
    if status != "complete":
        return 3
    return 0 if invalid == 0 else 4


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GeminiAPIError as exc:
        print(f"[stop] Gemini API error status={exc.status}; details in agreement file; no key shown")
        raise SystemExit(3)
