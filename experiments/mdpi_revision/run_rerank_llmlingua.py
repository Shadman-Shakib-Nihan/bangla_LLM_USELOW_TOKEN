"""Run Gemini generation and frozen judging for M3/M4 baselines."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
load_dotenv(REPO_ROOT / "bangla-rag" / ".env")

from clients import GeminiCaller, RawCache  # noqa: E402
from common import (  # noqa: E402
    OUT_ROOT,
    ROOT,
    DailyQuotaExceeded,
    assert_no_secrets_in_outputs,
    item_rows,
    read_json,
    read_jsonl,
    sanitize,
    sha256_text,
    utc_now,
    write_json,
)
from rerank_llmlingua_metrics import DEFAULT_OUTPUT_PATH, build_metrics  # noqa: E402
from run_experiments import (  # noqa: E402
    EXP4_ARMS,
    EXP4_NAME,
    FINAL_RUN_CONFIG_PATH,
    GEN_MAX_OUTPUT_TOKENS,
    GEN_MODEL,
    GENERATION_PATH,
    JUDGE_CONFIG_PATH,
    JUDGE_MAX_OUTPUT_TOKENS,
    JUDGE_MODEL,
    JUDGE_PATH,
    JUDGE_PROMPT_PATH,
    JUDGE_SEED,
    MAX_ROW_ATTEMPTS,
    Pacer,
    call_id_for,
    latest_rows,
    load_contexts,
    run_generation,
    run_judge,
    verify_prompt_hashes,
)

RUN_REPORT_PATH = OUT_ROOT / "rerank_llmlingua_run.json"
RESUME_COMMAND = (
    "bangla-rag/.venv/bin/python "
    "experiments/mdpi_revision/run_rerank_llmlingua.py --confirm-run"
)


def _status_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "rows": len(rows),
        "ok": sum(1 for row in rows if row.get("status") == "ok"),
        "failed": sum(1 for row in rows if row.get("status") == "failed"),
    }


def _prompt_guard(path: Path) -> tuple[str, dict[str, str]]:
    template = path.read_text(encoding="utf-8")
    final_config = read_json(FINAL_RUN_CONFIG_PATH)
    frozen_sha = final_config["judge"]["prompt_sha256"]
    if sha256_text(template) != frozen_sha:
        raise SystemExit("[stop] judge prompt does not match the frozen prompt")
    return template, verify_prompt_hashes(template)


def _plan(
    items: list[dict[str, Any]],
    contexts: dict[tuple[str, str], dict[str, Any]],
    existing_gen: dict[str, dict[str, Any]],
    existing_judge: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    cells: list[dict[str, Any]] = []
    missing: list[str] = []
    reused_gen = 0
    reused_judge = 0
    for item in items:
        for arm_id in EXP4_ARMS:
            key = (arm_id, item["item_id"])
            context_row = contexts.get(key)
            if context_row is None:
                missing.append(f"{arm_id}|{item['item_id']}")
            gen_id = call_id_for(EXP4_NAME, arm_id, item["item_id"], "generation")
            judge_id = call_id_for(EXP4_NAME, arm_id, item["item_id"], "judge")
            generation = existing_gen.get(gen_id)
            gen_ok = bool(
                generation
                and generation.get("status") == "ok"
                and str(generation.get("text") or "").strip()
            )
            judge = existing_judge.get(judge_id)
            judge_ok = bool(judge and judge.get("status") == "ok")
            reused_gen += int(gen_ok)
            reused_judge += int(judge_ok)
            cells.append(
                {
                    "item": item,
                    "arm_id": arm_id,
                    "context_row": context_row,
                    "generation": generation if gen_ok else None,
                    "judge": judge if judge_ok else None,
                    "needs_generation": not gen_ok,
                    "needs_judge": not judge_ok,
                }
            )
    if missing:
        raise SystemExit(
            f"[stop] missing {len(missing)} contexts: {', '.join(missing[:5])}"
        )
    counts = {
        "cells": len(cells),
        "reused_generations": reused_gen,
        "new_generations": len(cells) - reused_gen,
        "reused_judgments": reused_judge,
        "new_judgments": len(cells) - reused_judge,
    }
    return cells, counts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument("--confirm-run", action="store_true")
    parser.add_argument("--limit-new", type=int, default=0)
    parser.add_argument("--max-attempts", type=int, default=MAX_ROW_ATTEMPTS)
    parser.add_argument("--gemini-interval", type=float, default=4.3)
    parser.add_argument("--judge-prompt", type=Path, default=JUDGE_PROMPT_PATH)
    parser.add_argument("--resamples", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--skip-metrics", action="store_true")
    args = parser.parse_args()

    if args.metrics_only:
        metrics = build_metrics(resamples=args.resamples or 10000)
        write_json(args.output, metrics)
        print(f"[metrics] complete={metrics['complete']} wrote {args.output}")
        return 0

    items = item_rows()
    contexts = load_contexts()
    existing_gen = {
        str(row["call_id"]): row
        for row in latest_rows(read_jsonl(GENERATION_PATH))
        if row.get("call_id")
    }
    existing_judge = {
        str(row["call_id"]): row
        for row in latest_rows(read_jsonl(JUDGE_PATH))
        if row.get("call_id")
    }
    cells, counts = _plan(items, contexts, existing_gen, existing_judge)
    print(
        "[scope] "
        f"items={len(items)} arms={len(EXP4_ARMS)} cells={counts['cells']} "
        f"reused_generations={counts['reused_generations']} "
        f"new_generations={counts['new_generations']} "
        f"reused_judgments={counts['reused_judgments']} "
        f"new_judgments={counts['new_judgments']}"
    )
    if args.plan_only or not args.confirm_run:
        if not args.confirm_run and not args.plan_only:
            print("[stop] pass --confirm-run to make API calls")
        print("[plan-only] no API calls made")
        return 0

    judge_template, prompt_hashes = _prompt_guard(args.judge_prompt)
    judge_config = read_json(JUDGE_CONFIG_PATH)
    generator_config = read_json(ROOT / "bangla-rag" / "results" / "phase5_v3" / "config.json")
    schema = judge_config["response_schema"]
    gen_max_output_tokens = int(
        generator_config.get("max_output_tokens") or GEN_MAX_OUTPUT_TOKENS
    )
    judge_seed = int(judge_config.get("api_seed") or JUDGE_SEED)
    judge_max_output_tokens = int(
        judge_config.get("max_output_tokens") or JUDGE_MAX_OUTPUT_TOKENS
    )

    cache = RawCache()
    gen_caller = GeminiCaller(
        model=generator_config.get("model_requested", GEN_MODEL),
        raw_cache=cache,
        seed=int(generator_config.get("api_seed") or 20261110),
    )
    judge_caller = GeminiCaller(
        model=judge_config.get("model_accepted", JUDGE_MODEL),
        raw_cache=cache,
        seed=judge_seed,
        thinking_budget=judge_config.get("thinking_budget"),
        max_attempts=6,
    )
    pacer = Pacer(args.gemini_interval)
    started_at = utc_now()
    quota_stop: dict[str, Any] | None = None
    processed = 0
    generation_rows_before = len(read_jsonl(GENERATION_PATH))
    judge_rows_before = len(read_jsonl(JUDGE_PATH))

    try:
        for cell in cells:
            if args.limit_new and processed >= args.limit_new:
                print(f"[limit] reached {args.limit_new} cells")
                break
            item = cell["item"]
            arm_id = str(cell["arm_id"])
            context_row = cell["context_row"]
            generation = cell["generation"]
            if generation is None:
                generation = run_generation(
                    experiment=EXP4_NAME,
                    arm_id=arm_id,
                    item=item,
                    context_row=context_row,
                    caller=gen_caller,
                    provider="gemini",
                    pacer=pacer,
                    existing=existing_gen,
                    path=GENERATION_PATH,
                    seed=gen_caller.seed,
                    max_output_tokens=gen_max_output_tokens,
                    max_row_attempts=args.max_attempts,
                )
                processed += 1
                if generation.get("status") != "ok" or not str(
                    generation.get("text") or ""
                ).strip():
                    continue
            if cell["judge"] is None:
                run_judge(
                    experiment=EXP4_NAME,
                    arm_id=arm_id,
                    item=item,
                    context_row=context_row,
                    generation_row=generation,
                    caller=judge_caller,
                    pacer=pacer,
                    existing=existing_judge,
                    path=JUDGE_PATH,
                    template=judge_template,
                    template_hash=prompt_hashes["judge_prompt"],
                    schema=schema,
                    seed=judge_caller.seed,
                    max_output_tokens=judge_max_output_tokens,
                    max_row_attempts=args.max_attempts,
                )
                processed += 1
    except DailyQuotaExceeded as exc:
        quota_stop = {"at_utc": utc_now(), "message": sanitize(str(exc))}
        print("\n[quota] daily quota reached; stopping cleanly")
        print(f"[quota] {quota_stop['message']}")
    except KeyboardInterrupt:
        quota_stop = {"at_utc": utc_now(), "message": "keyboard interrupt"}
        print("\n[stop] interrupted; checkpointed rows are resumable")

    generation_rows_after = read_jsonl(GENERATION_PATH)
    judge_rows_after = read_jsonl(JUDGE_PATH)
    new_generations = generation_rows_after[generation_rows_before:]
    new_judgments = judge_rows_after[judge_rows_before:]
    total_generations = [
        row for row in generation_rows_after if row.get("experiment") == EXP4_NAME
    ]
    total_judgments = [
        row for row in judge_rows_after if row.get("experiment") == EXP4_NAME
    ]
    try:
        secret_scan = assert_no_secrets_in_outputs()
    except SystemExit as exc:
        secret_scan = {"ok": False, "error": sanitize(str(exc))}

    cells_after, counts_after = _plan(
        items,
        contexts,
        {
            str(row["call_id"]): row
            for row in latest_rows(generation_rows_after)
            if row.get("call_id")
        },
        {
            str(row["call_id"]): row
            for row in latest_rows(judge_rows_after)
            if row.get("call_id")
        },
    )
    complete = (
        counts_after["new_generations"] == 0
        and counts_after["new_judgments"] == 0
    )
    report = {
        "experiment": EXP4_NAME,
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
        "scope": {"n_items": len(items), "arms": list(EXP4_ARMS), "cells": len(cells)},
        "judge": {
            "prompt_path": str(args.judge_prompt),
            "prompt_sha256": prompt_hashes["judge_prompt"],
            "model": judge_caller.model,
            "seed": judge_seed,
            "max_output_tokens": judge_max_output_tokens,
        },
        "generator": {
            "model": gen_caller.model,
            "seed": gen_caller.seed,
            "max_output_tokens": gen_max_output_tokens,
        },
        "plan": counts,
        "progress": counts_after,
        "execution": {
            "processed_api_cells": processed,
            "new_generations": _status_counts(new_generations),
            "new_judgments": _status_counts(new_judgments),
            "total_generations": _status_counts(total_generations),
            "total_judgments": _status_counts(total_judgments),
            "quota_stop": quota_stop,
            "secret_scan": secret_scan,
        },
        "complete": complete,
        "resume_command": None if complete else RESUME_COMMAND,
    }
    write_json(RUN_REPORT_PATH, report)
    print(f"[report] wrote {RUN_REPORT_PATH}")

    if not args.skip_metrics:
        metrics = build_metrics(resamples=args.resamples or 10000)
        write_json(args.output, metrics)
        print(
            f"[metrics] complete={metrics['complete']} wrote {args.output}"
        )
    if quota_stop is not None:
        print(f"[stop] resume with: {RESUME_COMMAND}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
