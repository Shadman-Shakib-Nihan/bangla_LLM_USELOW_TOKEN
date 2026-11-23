from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FROZEN_PROMPT = HERE / "judge_prompt_FROZEN.md"
FROZEN_META = HERE / "frozen_prompt.json"
REVISION_PATH = HERE / "prompt_revisions.json"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if FROZEN_META.exists() and not args.force:
        raise SystemExit("[stop] prompt already frozen; use --force only with explicit approval")
    template = (HERE / args.prompt).read_text(encoding="utf-8")
    for token in ("{config}", "answer_correct", "human_correct", "human_supported", "bucket_hint"):
        if token in template:
            raise SystemExit(f"[stop] frozen prompt contains forbidden field: {token}")
    for placeholder in ("{question}", "{gold_answer}", "{context}", "{model_answer}"):
        if placeholder not in template:
            raise SystemExit(f"[stop] frozen prompt missing placeholder: {placeholder}")

    revisions: dict[str, Any] = {"versions": []}
    if REVISION_PATH.exists():
        revisions = json.loads(REVISION_PATH.read_text(encoding="utf-8"))
    versions = [v["version"] for v in revisions.get("versions", [])]
    if args.version not in versions:
        raise SystemExit(f"[stop] version {args.version} has no recorded tune evaluation")

    digest = sha256_text(template)
    FROZEN_PROMPT.write_text(template, encoding="utf-8")
    meta = {
        "version": args.version,
        "source_prompt_file": args.prompt,
        "frozen_prompt_file": FROZEN_PROMPT.name,
        "prompt_sha256": digest,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": json.loads((HERE / "judge_config.json").read_text(encoding="utf-8"))["model_accepted"],
        "tune_versions_evaluated": sorted(set(versions)),
        "rule": "Do not modify this prompt using report-split results.",
    }
    FROZEN_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    revisions["frozen"] = {"version": args.version, "prompt_sha256": digest}
    REVISION_PATH.write_text(json.dumps(revisions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
