"""Resume the Telugu second-language run after the Gemini daily quota reset."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
OUT = ROOT / "results" / "mdpi_revision"
PYTHON = ROOT / "bangla-rag" / ".venv" / "bin" / "python"
RUNNER = SCRIPT_DIR / "run_second_language.py"
SUMMARY = OUT / "second_language_summary.json"
STATE = OUT / "second_language_resume_state.json"
LOCK = OUT / "second_language_resume.lock"
RUN_LOG = OUT / "second_language_resume_run.log"

RESET_HOUR_UTC = 8
RESET_MINUTE_UTC = 5
TRANSIENT_RETRY_MINUTES = 15


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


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


def next_reset(now: datetime) -> datetime:
    reset = now.replace(
        hour=RESET_HOUR_UTC,
        minute=RESET_MINUTE_UTC,
        second=0,
        microsecond=0,
    )
    if now < reset:
        return reset
    return reset + timedelta(days=1)


def progress() -> dict[str, Any]:
    summary = read_json(SUMMARY)
    counts = summary.get("counts") or {}
    return {
        "status": summary.get("status"),
        "expected_cells": counts.get("expected_cells"),
        "generation_ok": counts.get("generation_ok"),
        "judge_ok": counts.get("judge_ok"),
        "quota_stop": (summary.get("quota_stop") or {}).get("at_utc"),
    }


def run_runner() -> int:
    RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["PYTHONUNBUFFERED"] = "1"
    with RUN_LOG.open("a", encoding="utf-8") as handle:
        handle.write(f"\n[supervisor] start {iso(utc_now())}\n")
        handle.flush()
        return subprocess.run(
            [str(PYTHON), str(RUNNER)],
            cwd=ROOT,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
        ).returncode


def save_state(state: dict[str, Any]) -> None:
    state["updated_at_utc"] = iso(utc_now())
    write_json(STATE, state)


def print_status() -> None:
    now = utc_now()
    state = read_json(STATE)
    target = next_reset(now)
    print(
        json.dumps(
            {
                "now_utc": iso(now),
                "next_reset_utc": iso(target),
                "progress": progress(),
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

    LOCK.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = LOCK.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("[stop] another second-language resume supervisor is running")
        return 1
    lock_handle.write(str(os.getpid()) + "\n")
    lock_handle.flush()

    state = read_json(STATE)
    state.setdefault("created_at_utc", iso(utc_now()))
    state.setdefault("attempts", 0)
    state["complete"] = bool((read_json(SUMMARY).get("status") == "complete"))
    save_state(state)

    while True:
        if read_json(SUMMARY).get("status") == "complete":
            state["complete"] = True
            state["last_result"] = "complete"
            save_state(state)
            print("[supervisor] second-language summary already complete")
            return 0

        now = utc_now()
        forced = state.get("force_next_attempt_utc")
        if forced:
            try:
                forced_dt = datetime.fromisoformat(forced)
            except Exception:
                forced_dt = None
        else:
            forced_dt = None
        if args.once:
            target = now
        elif forced_dt is not None and forced_dt <= now:
            state["force_next_attempt_utc"] = None
            save_state(state)
            target = now
        elif forced_dt is not None:
            target = forced_dt
        else:
            target = next_reset(now)
        if now < target:
            remaining = (target - now).total_seconds()
            state["next_attempt_utc"] = iso(target)
            save_state(state)
            print(
                "[supervisor] waiting for Gemini quota reset: "
                f"now={iso(now)} next={iso(target)} sleeping={int(remaining)}s",
                flush=True,
            )
            time.sleep(min(300.0, max(1.0, remaining)))
            # After sleeping past target, run immediately instead of recomputing
            # next_reset() to tomorrow.
            if utc_now() >= target:
                state["force_next_attempt_utc"] = iso(target)
                save_state(state)
            continue

        state["attempts"] = int(state.get("attempts") or 0) + 1
        state["last_attempt_utc"] = iso(utc_now())
        save_state(state)
        print(
            f"[supervisor] attempt {state['attempts']} starting "
            f"progress={progress()}",
            flush=True,
        )

        return_code = run_runner()
        summary = read_json(SUMMARY)
        state["last_return_code"] = return_code
        state["last_status"] = summary.get("status")
        state["last_quota_stop"] = (summary.get("quota_stop") or {}).get("message")
        state["complete"] = summary.get("status") == "complete"
        save_state(state)
        print(
            f"[supervisor] attempt result: status={state['last_status']} "
            f"return_code={return_code} progress={progress()}",
            flush=True,
        )

        if state["complete"]:
            print("[supervisor] second-language run complete")
            return 0

        if args.once:
            return 0

        if "Gemini API HTTP 429" in str(state.get("last_quota_stop") or ""):
            target = next_reset(utc_now())
            state["force_next_attempt_utc"] = None
            state["next_attempt_utc"] = iso(target)
            save_state(state)
            print(
                "[supervisor] quota still blocked; waiting for next reset "
                f"{state['next_attempt_utc']}",
                flush=True,
            )
            continue

        target = utc_now() + timedelta(minutes=TRANSIENT_RETRY_MINUTES)
        state["force_next_attempt_utc"] = iso(target)
        state["next_attempt_utc"] = iso(target)
        save_state(state)
        print(f"[supervisor] retrying at {state['next_attempt_utc']}", flush=True)
        while utc_now() < target:
            time.sleep(min(60.0, max(1.0, (target - utc_now()).total_seconds())))


if __name__ == "__main__":
    raise SystemExit(main())
