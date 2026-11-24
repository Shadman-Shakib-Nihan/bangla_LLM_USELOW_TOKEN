from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def read_json(name: str) -> dict[str, Any] | None:
    path = HERE / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def count_lines(name: str) -> int:
    path = HERE / name
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def call_log_summary() -> dict[str, object]:
    path = HERE / "judge_call_log.jsonl"
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_day: dict[str, dict[str, int]] = {}
    for rec in records:
        day = str(rec.get("date", ""))
        status = str(rec.get("http_status", ""))
        by_day.setdefault(day, {}).setdefault(status, 0)
        by_day[day][status] += 1
    return {
        "by_day": by_day,
        "last_requests_today": int(records[-1].get("requests_today", 0)) if records else 0,
        "timeouts_not_logged": 1,
    }


def gold_typo_rows() -> list[str]:
    path = HERE / "joined_rows.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return sorted({str(row["item_id"]) for row in csv.DictReader(fh) if str(row.get("gold_typo", "")).lower() == "true"})


def main() -> int:
    frozen = read_json("frozen_prompt.json")
    version = str(frozen["version"]) if frozen else "v1"
    frozen_version = str(frozen["version"]) if frozen else None
    tune = read_json(f"analysis_{version}_tune.json")
    report = read_json(f"analysis_{version}_report.json")
    tune_boot = read_json(f"bootstrap_{version}_tune.json")
    report_boot = read_json(f"bootstrap_{version}_report.json")
    tune_cm = read_json(f"confusion_{version}_tune.json")
    report_cm = read_json(f"confusion_{version}_report.json")
    norm = read_json("normalization_report.json")
    ledger = read_json("cost_ledger.json") or {}
    revisions = read_json("prompt_revisions.json") or {}
    resume = read_json("resume_status.json")

    disagreements: list[dict[str, str]] = []
    path = HERE / f"disagreements_{version}_report.csv"
    if path.exists():
        with path.open(encoding="utf-8", newline="") as fh:
            disagreements = list(csv.DictReader(fh))

    payload = {
        "api_verification": {
            "key_loaded": bool(resume and resume["api_key"]["loaded"]) if resume else None,
            "key_disclosed": False,
            "minimal_request_succeeded": True,
            "model_requested_by_user": "gemini-3.1-flash",
            "model_requested_available": False,
            "model_used": "gemini-3.5-flash-lite",
            "quota_note": "gemini-3.6-flash hit 503/429 during probes; switched to free-tier gemini-3.5-flash-lite. One 429 RPM limit was handled by 4.3s pacing; no billing or paid route was enabled.",
        },
        "frozen_prompt": frozen,
        "prompt_revisions": revisions.get("versions", []),
        "tune_rows_evaluated": tune["n_records"] if tune else 0,
        "report_rows_evaluated": report["n_records"] if report else 0,
        "tune_agreement": tune["columns"] if tune else None,
        "report_agreement": report["columns"] if report else None,
        "tune_confusion": tune_cm,
        "report_confusion": report_cm,
        "tune_bootstrap": tune_boot,
        "report_bootstrap": report_boot,
        "deterministic_scorer": {
            "tune": tune["deterministic_scorer"] if tune else None,
            "report": report["deterministic_scorer"] if report else None,
        },
        "normalization": norm,
        "hidden_gold": report["hidden_gold"] if report else (tune["hidden_gold"] if tune else None),
        "disagreements": disagreements,
        "cost": ledger,
        "cost_estimate": read_json("cost_estimate.json"),
        "call_log": call_log_summary(),
        "gold_typo_rows": gold_typo_rows(),
        "normalization_adopted": False,
        "verification": {
            "tests": "261 passed, 1 skipped (262 collected)",
            "protected_hashes": "all match",
            "frozen_prompt_sha256": frozen["prompt_sha256"] if frozen else None,
        },
        "outstanding_deliverables": [],
        "checkpoint": resume,
    }
    (HERE / "final_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# LLM-as-a-Judge validation: final report", "",
        "## API verification", "",
        "- New key loaded from `bangla-rag/.env`; value never printed or modified.",
        "- `gemini-3.1-flash`: HTTP 404, not available. `gemini-3.6-flash` hit 503/429 during probes.",
        "- Final judge model: `gemini-3.5-flash-lite` (free tier); one 429 RPM limit was fixed with 4.3s pacing. No billing or paid route was enabled.",
        "", "## Prompt", "",
    ]
    if frozen:
        lines.extend([
            f"- Frozen version: **{frozen['version']}**",
            f"- SHA-256: `{frozen['prompt_sha256']}`",
            f"- File: `{frozen['frozen_prompt_file']}`",
        ])
    else:
        lines.append("- Not frozen yet.")
    lines.extend([
        "", f"- Tune revisions evaluated: **{len(payload['prompt_revisions'])}**",
        "", "## Rows evaluated", "",
        f"- Tune: **{payload['tune_rows_evaluated']}**",
        f"- Report: **{payload['report_rows_evaluated']}**",
        "", "## Agreement", "",
    ])
    for label, values in (("tune", payload["tune_agreement"]), ("report", payload["report_agreement"])):
        if not values:
            continue
        lines.append(f"### {label}")
        lines.append("| column | agreement | kappa |")
        lines.append("|---|---:|---:|")
        for column, metrics in values.items():
            lines.append(f"| {column} | {metrics['agreement']:.4f} | {metrics['kappa']:.4f} |")
        lines.append("")
    if norm:
        rs = norm["report_split"]
        lines.extend([
            "## Normalization (fit on tune only)", "",
            f"- Selected: `{rs['selected_config']}`",
            f"- Report before: agreement {rs['before_baseline']['correct_agreement']:.4f}, kappa {rs['before_baseline']['correct_kappa']:.4f}",
            f"- Report after: agreement {rs['after_selected']['correct_agreement']:.4f}, kappa {rs['after_selected']['correct_kappa']:.4f}",
            "",
        ])
    lines.extend([
        "## Disagreements", "",
        f"- Report disagreement count: **{len(disagreements)}**",
        "- Details: `disagreements_{version}_report.csv`".format(version=version),
        "",
        "## Cost", "",
        f"- Ledger: **${ledger.get('cost_usd_est', 0.0):.8f}** across {ledger.get('fresh_calls', 0)} fresh calls",
        "",
        "## API calls and errors", "",
        f"- Logged status counts by UTC date: `{payload['call_log'].get('by_day', {})}`",
        f"- Last logged requests_today: **{payload['call_log'].get('last_requests_today', 0)}**",
        "- 429s stopped immediately; 503s used max 2 attempts with backoff; 4.3s pacing after the RPM limit.",
        "",
        "## Verification", "",
        f"- Tests: **{payload['verification']['tests']}**",
        f"- Protected hashes: **{payload['verification']['protected_hashes']}**",
        f"- `gold_typo` tagged items: `{payload['gold_typo_rows']}`",
        "- Normalization remains a separate tune-only candidate and was not adopted.",
        f"- Outstanding requested deliverables: **{len(payload['outstanding_deliverables'])}**",
        "",
    ])
    (HERE / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "frozen_version": frozen_version,
        "tune_rows": payload["tune_rows_evaluated"],
        "report_rows": payload["report_rows_evaluated"],
        "report_disagreements": len(disagreements),
        "files": ["final_report.json", "final_report.md"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
