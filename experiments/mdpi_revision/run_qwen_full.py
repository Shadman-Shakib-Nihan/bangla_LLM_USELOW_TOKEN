"""Expand Qwen to all 275 test items across the four main arms."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
load_dotenv(REPO_ROOT / "bangla-rag" / ".env")

from clients import GeminiCaller, GroqCaller, RawCache  # noqa: E402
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
from qwen_full_metrics import DEFAULT_OUTPUT_PATH, build_metrics  # noqa: E402
from run_experiments import (  # noqa: E402
    FINAL_RUN_CONFIG_PATH,
    GEN_MAX_OUTPUT_TOKENS,
    GENERATION_PATH,
    JUDGE_CONFIG_PATH,
    JUDGE_MAX_OUTPUT_TOKENS,
    JUDGE_PATH,
    JUDGE_PROMPT_PATH,
    JUDGE_SEED,
    EXP3_ARMS,
    Pacer,
    load_contexts,
    run_generation,
    run_judge,
    verify_prompt_hashes,
)

EXP_NAME = "exp3_groq_full275"
RUN_REPORT_PATH = OUT_ROOT / "qwen_full_275_run.json"
RESUME_COMMAND = (
    "bangla-rag/.venv/bin/python "
    "experiments/mdpi_revision/run_qwen_full.py --confirm-run"
)


def _latest_by_call_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        call_id = row.get("call_id")
        if call_id:
            latest[str(call_id)] = row
    return latest


def load_reusable() -> tuple[
    dict[tuple[str, str], dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    generation_rows = read_jsonl(GENERATION_PATH)
    judge_rows = read_jsonl(JUDGE_PATH)
    reusable_generations: dict[tuple[str, str], dict[str, Any]] = {}
    for row in _latest_by_call_id(generation_rows).values():
        if row.get("provider") != "groq":
            continue
        if row.get("status") != "ok":
            continue
        if not str(row.get("text") or "").strip():
            continue
        if row.get("arm_id") not in EXP3_ARMS:
            continue
        key = (str(row.get("arm_id")), str(row.get("item_id")))
        previous = reusable_generations.get(key)
        if previous is None or row.get("experiment") == EXP_NAME:
            reusable_generations[key] = row

    reusable_judges: dict[str, dict[str, Any]] = {}
    for row in _latest_by_call_id(judge_rows).values():
        if row.get("status") != "ok":
            continue
        if not row.get("judge_parse_ok"):
            continue
        generation_call_id = row.get("generation_call_id")
        if generation_call_id:
            reusable_judges[str(generation_call_id)] = row
    return reusable_generations, reusable_judges


def build_plan(
    items: list[dict[str, Any]],
    contexts: dict[tuple[str, str], dict[str, Any]],
    reusable_generations: dict[tuple[str, str], dict[str, Any]],
    reusable_judges: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    missing_contexts: list[str] = []
    for item in items:
        for arm_id in EXP3_ARMS:
            key = (arm_id, item["item_id"])
            context_row = contexts.get(key)
            if context_row is None:
                missing_contexts.append(f"{arm_id}|{item['item_id']}")
            generation = reusable_generations.get(key)
            judge = (
                reusable_judges.get(str(generation.get("call_id")))
                if generation
                else None
            )
            plan.append(
                {
                    "item": item,
                    "arm_id": arm_id,
                    "context_row": context_row,
                    "reuse_generation": generation,
                    "reuse_judge": judge,
                    "needs_generation": generation is None,
                    "needs_judge": judge is None,
                }
            )
    if missing_contexts:
        preview = ", ".join(missing_contexts[:5])
        raise SystemExit(
            f"[stop] missing {len(missing_contexts)} context rows: {preview}"
        )
    return plan


def plan_counts(plan: list[dict[str, Any]]) -> dict[str, int]:
    cells = len(plan)
    reused_generations = sum(1 for cell in plan if cell["reuse_generation"])
    new_generations = cells - reused_generations
    reused_judges = sum(1 for cell in plan if cell["reuse_judge"])
    new_judges = sum(1 for cell in plan if cell["needs_judge"])
    return {
        "cells": cells,
        "reused_generations": reused_generations,
        "new_generations": new_generations,
        "reused_judgments": reused_judges,
        "new_judgments": new_judges,
        "api_cells": sum(
            1 for cell in plan if cell["needs_generation"] or cell["needs_judge"]
        ),
    }


def _prompt_guard(
    judge_prompt_path: Path, *, allow_nonfrozen: bool
) -> tuple[str, dict[str, str]]:
    final_config = read_json(FINAL_RUN_CONFIG_PATH)
    frozen_sha = final_config["judge"]["prompt_sha256"]
    frozen_path = ROOT / str(final_config["judge"]["prompt_file"])
    template = judge_prompt_path.read_text(encoding="utf-8")
    actual_sha = sha256_text(template)
    if actual_sha != frozen_sha:
        print("[stop] judge prompt does not match the frozen judge prompt")
        print(f"  requested : {judge_prompt_path}")
        print(f"  sha256    : {actual_sha}")
        print(f"  frozen    : {frozen_path} sha256={frozen_sha}")
        if judge_prompt_path.name == "judge_prompt_v2.md":
            print(
                "  judge_prompt_v2.md uses different label rules and is not "
                "the prompt behind the existing Gemini or Qwen labels."
            )
        if not allow_nonfrozen:
            raise SystemExit(
                "[stop] refusing to mix judge definitions; pass "
                "--allow-nonfrozen-judge only if you intend a separate analysis"
            )
        print("[warn] --allow-nonfrozen-judge set; labels will not be comparable")
        return template, {"judge_prompt": actual_sha}
    hashes = verify_prompt_hashes(template)
    return template, hashes


def _status_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "rows": len(rows),
        "ok": sum(1 for row in rows if row.get("status") == "ok"),
        "failed": sum(1 for row in rows if row.get("status") == "failed"),
        "other": sum(
            1 for row in rows if row.get("status") not in {"ok", "failed"}
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument("--confirm-run", action="store_true")
    parser.add_argument("--limit-new", type=int, default=0)
    parser.add_argument("--max-attempts", type=int, default=6)
    parser.add_argument("--rpm-limit", type=int, default=30)
    parser.add_argument("--tpm-limit", type=int, default=6500)
    parser.add_argument("--tpd-limit", type=int, default=185000)
    parser.add_argument("--gemini-interval", type=float, default=4.3)
    parser.add_argument("--judge-prompt", type=Path, default=JUDGE_PROMPT_PATH)
    parser.add_argument("--allow-nonfrozen-judge", action="store_true")
    parser.add_argument("--resamples", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--skip-metrics", action="store_true")
    parser.add_argument("--generation-only", action="store_true")
    parser.add_argument("--judge-only", action="store_true")
    args = parser.parse_args()

    if args.generation_only and args.judge_only:
        raise SystemExit("[stop] choose only one of --generation-only or --judge-only")

    if args.metrics_only:
        metrics = build_metrics(
            resamples=args.resamples or 10000
        )
        write_json(args.output, metrics)
        print(
            f"[metrics] complete={metrics['complete']} "
            f"wrote {args.output}"
        )
        return 0

    items = item_rows()
    contexts = load_contexts()
    reusable_generations, reusable_judges = load_reusable()
    plan = build_plan(items, contexts, reusable_generations, reusable_judges)
    counts = plan_counts(plan)

    print(
        "[scope] "
        f"items={len(items)} arms={len(EXP3_ARMS)} cells={counts['cells']} "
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

    judge_template, prompt_hashes = _prompt_guard(
        args.judge_prompt, allow_nonfrozen=args.allow_nonfrozen_judge
    )
    judge_config = read_json(JUDGE_CONFIG_PATH)
    schema = judge_config["response_schema"]
    judge_seed = int(judge_config.get("api_seed") or JUDGE_SEED)
    judge_max_output_tokens = int(
        judge_config.get("max_output_tokens") or JUDGE_MAX_OUTPUT_TOKENS
    )

    cache = RawCache()
    groq_caller = None
    judge_caller = None
    pacer = Pacer(args.gemini_interval)

    if not args.judge_only:
        groq_caller = GroqCaller(
            raw_cache=cache,
            tpm_limit=args.tpm_limit,
            tpd_limit=args.tpd_limit,
            rpm_limit=args.rpm_limit,
            max_attempts=args.max_attempts,
        )
    if not args.generation_only:
        judge_caller = GeminiCaller(
            model=judge_config.get("model_accepted", "gemini-3.5-flash-lite"),
            raw_cache=cache,
            seed=judge_seed,
            thinking_budget=judge_config.get("thinking_budget"),
            max_attempts=6,
        )

    if counts["new_generations"] > 0 and groq_caller is not None:
        verification = groq_caller.verify_model()
        print(
            "[groq] verified "
            f"{verification['configured_model']} "
            f"available={verification['model_available']}"
        )
    else:
        verification = {"skipped": "no new generations" if not args.judge_only else "judge-only"}

    print(
        "[limits] "
        f"tpm={args.tpm_limit} tpd={args.tpd_limit} rpm={args.rpm_limit} "
        f"gemini_interval={args.gemini_interval}s"
    )
    print(
        "[judge] "
        f"prompt_sha256={prompt_hashes['judge_prompt']} "
        f"model={(judge_caller.model if judge_caller else 'skipped')} seed={judge_seed}"
    )
    print(
        "[mode] "
        f"generation_only={args.generation_only} judge_only={args.judge_only}"
    )

    generation_rows_before = read_jsonl(GENERATION_PATH)
    judge_rows_before = read_jsonl(JUDGE_PATH)
    existing_generations = {
        row["call_id"]: row
        for row in generation_rows_before
        if row.get("call_id")
    }
    existing_judges = {
        row["call_id"]: row
        for row in judge_rows_before
        if row.get("call_id")
    }

    started_at = utc_now()
    quota_stop: dict[str, Any] | None = None
    processed_api_cells = 0
    new_generations_started = 0
    try:
        for cell in plan:
            needs_generation = cell["needs_generation"] and not args.judge_only
            needs_judge = cell["needs_judge"] and not args.generation_only
            if not needs_generation and not needs_judge:
                continue
            if needs_generation:
                if (
                    args.limit_new
                    and new_generations_started >= args.limit_new
                ):
                    continue
                new_generations_started += 1
            processed_api_cells += 1

            item = cell["item"]
            arm_id = str(cell["arm_id"])
            context_row = cell["context_row"]

            if needs_generation:
                generation = run_generation(
                    experiment=EXP_NAME,
                    arm_id=arm_id,
                    item=item,
                    context_row=context_row,
                    caller=groq_caller,
                    provider="groq",
                    pacer=None,
                    existing=existing_generations,
                    path=GENERATION_PATH,
                    seed=groq_caller.seed,
                    max_output_tokens=GEN_MAX_OUTPUT_TOKENS,
                    max_row_attempts=args.max_attempts,
                )
            else:
                generation = cell.get("reuse_generation")

            if not needs_judge:
                continue

            if generation is None or generation.get("status") != "ok" or not str(
                generation.get("text") or ""
            ).strip():
                print(
                    f"[skip] judge for {arm_id}|{item['item_id']}: "
                    "generation not ok"
                )
                continue

            run_judge(
                experiment=EXP_NAME,
                arm_id=arm_id,
                item=item,
                context_row=context_row,
                generation_row=generation,
                caller=judge_caller,
                pacer=pacer,
                existing=existing_judges,
                path=JUDGE_PATH,
                template=judge_template,
                template_hash=prompt_hashes["judge_prompt"],
                schema=schema,
                seed=judge_caller.seed,
                max_output_tokens=judge_max_output_tokens,
                max_row_attempts=args.max_attempts,
            )
    except DailyQuotaExceeded as exc:
        quota_stop = {"at_utc": utc_now(), "message": sanitize(str(exc))}
        print("\n[quota] daily quota reached; stopping cleanly")
        print(f"[quota] {quota_stop['message']}")
    except KeyboardInterrupt:
        quota_stop = {"at_utc": utc_now(), "message": "keyboard interrupt"}
        print("\n[stop] interrupted; checkpointed rows are resumable")

    generation_rows_after = read_jsonl(GENERATION_PATH)
    judge_rows_after = read_jsonl(JUDGE_PATH)
    new_generation_rows = generation_rows_after[len(generation_rows_before):]
    new_judge_rows = judge_rows_after[len(judge_rows_before):]
    total_generation_rows = [
        row for row in generation_rows_after if row.get("experiment") == EXP_NAME
    ]
    total_judge_rows = [
        row for row in judge_rows_after if row.get("experiment") == EXP_NAME
    ]

    try:
        secret_scan = assert_no_secrets_in_outputs()
    except SystemExit as exc:
        secret_scan = {"ok": False, "error": sanitize(str(exc))}

    report = {
        "experiment": EXP_NAME,
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
        "scope": {
            "n_items": len(items),
            "arms": list(EXP3_ARMS),
            "cells": counts["cells"],
        },
        "judge": {
            "prompt_path": str(args.judge_prompt),
            "prompt_sha256": prompt_hashes["judge_prompt"],
            "model": judge_caller.model if judge_caller else None,
            "skipped": args.generation_only,
            "seed": judge_seed,
            "max_output_tokens": judge_max_output_tokens,
        },
        "groq": {
            "model": groq_caller.model if groq_caller else None,
            "skipped": args.judge_only,
            "tpm_limit": args.tpm_limit,
            "tpd_limit": args.tpd_limit,
            "rpm_limit": args.rpm_limit,
            "max_attempts": args.max_attempts,
            "verification": verification,
        },
        "plan": counts,
        "execution": {
            "processed_api_cells": processed_api_cells,
            "new_generations": _status_counts(new_generation_rows),
            "new_judgments": _status_counts(new_judge_rows),
            "total_full275_generations": _status_counts(total_generation_rows),
            "total_full275_judgments": _status_counts(total_judge_rows),
            "quota_stop": quota_stop,
            "secret_scan": secret_scan,
        },
        "resume_command": RESUME_COMMAND,
    }
    write_json(RUN_REPORT_PATH, report)
    print(f"\n[report] wrote {RUN_REPORT_PATH}")

    complete = False
    if not args.skip_metrics:
        metrics = build_metrics(resamples=args.resamples or 10000)
        complete = bool(metrics["complete"])
        write_json(args.output, metrics)
        print(
            "[metrics] "
            f"complete={metrics['complete']} "
            f"qwen_generations={metrics['counts']['qwen']['generations']}/"
            f"{metrics['scope']['expected_arm_item_pairs']} "
            f"qwen_judgments={metrics['counts']['qwen']['judgments']} "
            f"wrote {args.output}"
        )

    if quota_stop is not None:
        print(f"\n[stop] resume with: {RESUME_COMMAND}")
    elif complete:
        print("\n[done] Qwen full-275 generations and judgments are complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
