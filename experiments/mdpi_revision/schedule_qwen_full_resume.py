"""Resume the full-275 Qwen run across Groq TPD resets, then finalize metrics."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
OUT = ROOT / "results" / "mdpi_revision"
LOG_DIR = SCRIPT_DIR / "logs"

PYTHON = ROOT / "bangla-rag" / ".venv" / "bin" / "python"
RUNNER = SCRIPT_DIR / "run_qwen_full.py"
METRICS = SCRIPT_DIR / "qwen_full_metrics.py"
FROZEN_PROMPT = (
    ROOT / "results" / "judge_validation" / "model_judge_v1"
    / "judge_prompt_FROZEN.md"
)
FROZEN_SHA = "8b1457fc6f396e158274aa69716a3b28357e35706dd51158c3f58da45b2f2607"

METRICS_PATH = OUT / "qwen_full_275_metrics.json"
RUN_REPORT_PATH = OUT / "qwen_full_275_run.json"
STATE_PATH = OUT / "qwen_full_resume_state.json"
LOCK_PATH = OUT / "qwen_full_resume.lock"

GROQ_RESET_HOUR_UTC = 0
GROQ_RESET_MINUTE_UTC = 5
GEMINI_RESET_HOUR_UTC = 8
GEMINI_RESET_MINUTE_UTC = 5
GEMINI_RETRY_MINUTES = 15
GEMINI_RETRY_LIMIT = 4
TRANSIENT_RETRY_MINUTES = 30


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_frozen_prompt() -> str:
    actual = sha256_file(FROZEN_PROMPT)
    if actual != FROZEN_SHA:
        raise SystemExit(
            "[stop] frozen judge prompt hash changed: "
            f"{FROZEN_PROMPT} sha256={actual} expected={FROZEN_SHA}"
        )
    return actual


def metrics_complete() -> bool:
    payload = read_json(METRICS_PATH)
    return payload.get("complete") is True


def progress() -> dict[str, Any]:
    payload = read_json(METRICS_PATH)
    counts = payload.get("counts") or {}
    qwen = counts.get("qwen") or {}
    scope = payload.get("scope") or {}
    expected = scope.get("expected_arm_item_pairs")
    generations = qwen.get("generations")
    judgments = qwen.get("judgments")
    if expected is None:
        expected = 1100
    mode = "generation-only"
    if generations is not None and int(generations) >= int(expected):
        mode = "judge-only"
    return {
        "complete": payload.get("complete"),
        "qwen_generations": generations,
        "qwen_judgments": judgments,
        "expected_cells": expected,
        "mode": mode,
    }


def next_reset(now: datetime, *, hour: int, minute: int) -> datetime:
    reset = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if now < reset:
        return reset
    return reset + timedelta(days=1)


def next_groq_reset(now: datetime) -> datetime:
    return next_reset(now, hour=GROQ_RESET_HOUR_UTC, minute=GROQ_RESET_MINUTE_UTC)


def next_gemini_reset(now: datetime) -> datetime:
    return next_reset(now, hour=GEMINI_RESET_HOUR_UTC, minute=GEMINI_RESET_MINUTE_UTC)


def reset_for_attempt(now: datetime, last_attempt: datetime | None) -> datetime:
    # Groq-first scheduler: default to next Groq reset unless we have never tried today.
    today_reset = now.replace(
        hour=GROQ_RESET_HOUR_UTC,
        minute=GROQ_RESET_MINUTE_UTC,
        second=0,
        microsecond=0,
    )
    if last_attempt is not None and last_attempt.date() == now.date():
        return next_groq_reset(now)
    if now < today_reset:
        return today_reset
    return now


def state_defaults() -> dict[str, Any]:
    return {
        "created_at_utc": iso(utc_now()),
        "updated_at_utc": None,
        "attempts": 0,
        "last_attempt_utc": None,
        "last_attempt_result": None,
        "last_quota_message": None,
        "next_attempt_utc": None,
        "force_next_attempt_utc": None,
        "frozen_prompt_sha256": FROZEN_SHA,
        "complete": False,
    }


def save_state(state: dict[str, Any]) -> None:
    state["updated_at_utc"] = iso(utc_now())
    write_json(STATE_PATH, state)


def run_command(command: list[str]) -> int:
    print(f"[supervisor] run: {' '.join(command)}", flush=True)
    environment = dict(os.environ)
    environment["PYTHONUNBUFFERED"] = "1"
    return subprocess.run(command, cwd=ROOT, env=environment).returncode


def run_runner(mode: str) -> int:
    command = [
        str(PYTHON),
        str(RUNNER),
        "--confirm-run",
        "--judge-prompt",
        str(FROZEN_PROMPT),
        "--tpm-limit",
        "6500",
        "--tpd-limit",
        "185000",
        "--rpm-limit",
        "30",
        "--max-attempts",
        "6",
    ]
    if mode == "generation-only":
        command.append("--generation-only")
    elif mode == "judge-only":
        command.append("--judge-only")
    else:
        raise SystemExit(f"[stop] unknown mode: {mode}")
    return run_command(command)


def run_metrics() -> int:
    return run_command([str(PYTHON), str(METRICS)])


def attempt_once(force_mode: str | None = None) -> dict[str, Any]:
    verify_frozen_prompt()
    before = progress()
    mode = str(force_mode or before.get("mode") or "generation-only")
    return_code = run_runner(mode)
    after = progress()
    return {
        "mode": mode,
        "forced": bool(force_mode),
        "before": before,
        "after": after,
        "runner_return_code": return_code,
        "complete": after.get("complete") is True,
        "report": read_json(RUN_REPORT_PATH),
    }


def retry_delay_seconds(result: dict[str, Any]) -> int:
    report = result.get("report") or {}
    execution = report.get("execution") or {}
    quota_stop = execution.get("quota_stop") or {}
    message = str(quota_stop.get("message") or "")
    if "groq TPD" in message:
        return -1
    if "Gemini API HTTP 429" in message:
        return -2
    return TRANSIENT_RETRY_MINUTES * 60


def print_status() -> None:
    now = utc_now()
    state = read_json(STATE_PATH)
    if not state.get("last_attempt_utc"):
        previous_report = read_json(RUN_REPORT_PATH)
        previous_attempt = (
            previous_report.get("finished_at_utc")
            or previous_report.get("started_at_utc")
        )
        if previous_attempt:
            state["last_attempt_utc"] = previous_attempt
    last_attempt = parse_iso(state.get("last_attempt_utc"))
    current_mode = str(progress().get("mode") or "generation-only")
    if current_mode == "judge-only":
        target = next_gemini_reset(now)
    else:
        target = reset_for_attempt(now, last_attempt)
    print(
        json.dumps(
            {
                "now_utc": iso(now),
                "metrics": progress(),
                "frozen_prompt_sha256": sha256_file(FROZEN_PROMPT),
                "expected_frozen_sha256": FROZEN_SHA,
                "next_attempt_utc": iso(target),
                "state": state,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    if args.status:
        print_status()
        return 0

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = LOCK_PATH.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("[stop] another Qwen resume supervisor is already running")
        return 1
    lock_handle.write(str(os.getpid()) + "\n")
    lock_handle.flush()

    verify_frozen_prompt()
    state = read_json(STATE_PATH) or state_defaults()
    state.setdefault("created_at_utc", iso(utc_now()))
    if not state.get("last_attempt_utc"):
        previous_report = read_json(RUN_REPORT_PATH)
        previous_attempt = (
            previous_report.get("finished_at_utc")
            or previous_report.get("started_at_utc")
        )
        if previous_attempt:
            state["last_attempt_utc"] = previous_attempt
    state["frozen_prompt_sha256"] = FROZEN_SHA
    save_state(state)

    gemini_retries = 0
    while True:
        if metrics_complete():
            print("[supervisor] metrics already complete; finalizing", flush=True)
            run_metrics()
            state["complete"] = True
            state["last_attempt_result"] = "complete"
            save_state(state)
            return 0

        if args.once:
            target = utc_now()
        else:
            now = utc_now()
            forced = parse_iso(state.get("force_next_attempt_utc"))
            if forced is not None and forced <= now:
                state["force_next_attempt_utc"] = None
                save_state(state)
                target = now
            elif forced is not None:
                target = forced
            else:
                current_mode = str(progress().get("mode") or "generation-only")
                pending_groq = parse_iso(state.get("pending_groq_reset_utc"))
                if current_mode == "judge-only":
                    target = next_gemini_reset(now)
                elif pending_groq is not None and now < pending_groq:
                    # Groq quota exhausted earlier; wait for Groq reset to resume
                    # generation, unless we explicitly forced an earlier judge pass.
                    target = pending_groq
                else:
                    if pending_groq is not None and now >= pending_groq:
                        state["pending_groq_reset_utc"] = None
                        save_state(state)
                    last_attempt = parse_iso(state.get("last_attempt_utc"))
                    target = reset_for_attempt(now, last_attempt)
            if now < target:
                remaining = (target - now).total_seconds()
                state["next_attempt_utc"] = iso(target)
                save_state(state)
                print(
                    "[supervisor] waiting for daily reset: "
                    f"mode={progress().get('mode')} "
                    f"now={iso(now)} next={iso(target)} "
                    f"sleeping={int(remaining)}s",
                    flush=True,
                )
                time.sleep(min(300.0, max(1.0, remaining)))
                continue

        state["attempts"] = int(state.get("attempts") or 0) + 1
        state["last_attempt_utc"] = iso(utc_now())
        save_state(state)
        print(
            "[supervisor] starting attempt "
            f"{state['attempts']} at {state['last_attempt_utc']} "
            f"progress={progress()}",
            flush=True,
        )

        force_mode = state.get("force_mode")
        result = attempt_once(str(force_mode) if force_mode else None)
        state["last_attempt_result"] = "complete" if result["complete"] else "incomplete"
        execution = (result.get("report") or {}).get("execution") or {}
        quota_stop = execution.get("quota_stop") or {}
        state["last_quota_message"] = quota_stop.get("message")
        state["complete"] = bool(result["complete"])
        forced_judge_done = False
        if state.get("force_mode") and not quota_stop:
            after_counts = result.get("after") or {}
            if int(after_counts.get("qwen_judgments") or 0) >= int(
                after_counts.get("qwen_generations") or 0
            ):
                forced_judge_done = True
            state["force_mode"] = None
            save_state(state)
        print(
            "[supervisor] attempt result: "
            f"complete={result['complete']} "
            f"mode={result['mode']} forced={result['forced']} "
            f"runner_rc={result['runner_return_code']} "
            f"quota={state['last_quota_message']} "
            f"progress={result['after']}",
            flush=True,
        )

        if result["complete"]:
            run_metrics()
            state["complete"] = True
            save_state(state)
            print("[supervisor] Qwen full-275 metrics are complete", flush=True)
            return 0

        if args.once:
            return 0

        if forced_judge_done:
            pending_groq = parse_iso(state.get("pending_groq_reset_utc"))
            if pending_groq is not None and utc_now() < pending_groq:
                state["force_next_attempt_utc"] = None
                state["next_attempt_utc"] = iso(pending_groq)
                save_state(state)
                print(
                    "[supervisor] cached Qwen generations are judged; waiting "
                    f"for Groq reset to finish generations: {iso(pending_groq)}",
                    flush=True,
                )
                continue

        # Generation finished without a quota stop; switch to judging once.
        next_mode = str((result.get("after") or {}).get("mode") or "")
        if not quota_stop and next_mode == "judge-only":
            target = next_gemini_reset(utc_now())
            state["force_next_attempt_utc"] = None
            state["next_attempt_utc"] = iso(target)
            save_state(state)
            print(
                "[supervisor] all Qwen generations cached; waiting for Gemini "
                f"reset before judging: {iso(target)}",
                flush=True,
            )
            continue

        delay = retry_delay_seconds(result)
        if delay == -1:
            gemini_retries = 0
            # If generations are complete but judgments remain, judge now/at
            # Gemini reset instead of idling until Groq reset.
            after = result.get("after") or {}
            if str(after.get("mode") or "") == "judge-only":
                target = next_gemini_reset(utc_now())
                state["force_next_attempt_utc"] = None
                state["next_attempt_utc"] = iso(target)
                save_state(state)
                print(
                    "[supervisor] Groq TPD hit but generations complete; "
                    f"waiting for Gemini reset before judging: {iso(target)}",
                    flush=True,
                )
                continue
            # Generations still missing but Groq is exhausted; judge what we
            # can now (uses Gemini quota) before sleeping for Groq reset.
            pending_judgments = (
                (after.get("qwen_generations") or 0)
                - (after.get("qwen_judgments") or 0)
            )
            if pending_judgments > 0:
                state["force_next_attempt_utc"] = iso(utc_now())
                state["next_attempt_utc"] = iso(utc_now())
                state["pending_groq_reset_utc"] = iso(next_groq_reset(utc_now()))
                save_state(state)
                print(
                    "[supervisor] Groq TPD exhausted; switching to judge-only "
                    f"for {pending_judgments} cached generations before Groq reset",
                    flush=True,
                )
                continue
            target = next_groq_reset(utc_now())
            state["force_next_attempt_utc"] = None
            state["next_attempt_utc"] = iso(target)
            save_state(state)
            print(
                "[supervisor] Groq TPD exhausted; waiting for next Groq reset "
                f"{iso(target)}",
                flush=True,
            )
            continue

        if delay == -2:
            gemini_retries += 1
            if gemini_retries > GEMINI_RETRY_LIMIT:
                gemini_retries = 0
                target = next_gemini_reset(utc_now())
                state["force_next_attempt_utc"] = None
                state["next_attempt_utc"] = iso(target)
                save_state(state)
                print(
                    "[supervisor] Gemini quota still blocked; waiting for "
                    f"Gemini reset {iso(target)}",
                    flush=True,
                )
                continue
            target = utc_now() + timedelta(seconds=GEMINI_RETRY_MINUTES * 60)
            state["force_next_attempt_utc"] = iso(target)
            state["next_attempt_utc"] = iso(target)
            save_state(state)
            print(
                f"[supervisor] retrying Gemini after {GEMINI_RETRY_MINUTES}m "
                f"at {iso(target)}",
                flush=True,
            )
            continue

        gemini_retries = 0
        target = utc_now() + timedelta(seconds=delay)
        state["force_next_attempt_utc"] = iso(target)
        state["next_attempt_utc"] = iso(target)
        save_state(state)
        print(
            f"[supervisor] retrying after transient stop at {iso(target)}",
            flush=True,
        )
        while utc_now() < target:
            time.sleep(min(60.0, max(1.0, (target - utc_now()).total_seconds())))


if __name__ == "__main__":
    raise SystemExit(main())
