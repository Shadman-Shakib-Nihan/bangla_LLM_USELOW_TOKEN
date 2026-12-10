"""Build the expanded blinded double-coded human audit."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "mdpi_revision"
CKPT = OUT / "checkpoints"
FINAL_RUN = ROOT / "results" / "final_run"
HUMAN_DIR = ROOT / "results" / "human_review"
DEFAULT_CSV = HUMAN_DIR / "expanded_double_coded_audit.csv"
DEFAULT_KEY = HUMAN_DIR / "expanded_double_coded_audit_key.json"

SEED = 20261110
GEN_GEMINI = "gemini-3.1-flash-lite"
GEN_QWEN = "qwen/qwen3.8-27b"
JUDGE_SECOND = "openai/gpt-oss-120b"
FINAL_ARMS = ("C0", "dense_top5_C1", "M1_B512", "M2_B512")
CHECKPOINT_ARMS = ("M3_BGERerank_B512", "M4_LLMLingua2_B512")
REQUESTED = {"disagreement": 30, "borderline": 30, "calibration": 20}
BANGLA_DIGITS = "০১২৩৪৫৬৭৮৯"
ASCII_DIGITS = "0123456789"
DIGIT_TABLE = str.maketrans(BANGLA_DIGITS, ASCII_DIGITS)
WS_RE = re.compile(r"\s+")
CSV_FIELDS = (
    "audit_id",
    "question",
    "context",
    "gold_answer",
    "model_answer",
    "correctness_annotator_1",
    "supported_annotator_1",
    "notes_annotator_1",
    "correctness_annotator_2",
    "supported_annotator_2",
    "notes_annotator_2",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def normalize_text(text: str | None) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text).translate(DIGIT_TABLE).lower()
    text = "".join(
        " " if unicodedata.category(char).startswith("P") else char for char in text
    )
    return WS_RE.sub(" ", text).strip()


def context_state(text: str | None) -> str:
    value = str(text or "").strip()
    if not value or value.upper() == "NO CONTEXT":
        return "NO CONTEXT"
    return "WITH CONTEXT"


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def make_row(
    *,
    item_id: str,
    arm_id: str,
    generator_model: str,
    question: str,
    context: str,
    gold_answer: str,
    model_answer: str,
    judge_correct: str,
    judge_supported: str,
    source: str,
    generation_call_id: str = "",
    judge_call_id: str = "",
) -> dict[str, Any]:
    return {
        "item_id": item_id,
        "arm_id": arm_id,
        "generator_model": generator_model,
        "question": str(question or ""),
        "context": str(context or ""),
        "gold_answer": str(gold_answer or ""),
        "model_answer": str(model_answer or ""),
        "judge_correct": str(judge_correct or "").strip().lower(),
        "judge_supported": str(judge_supported or "").strip().lower(),
        "source": source,
        "generation_call_id": str(generation_call_id or ""),
        "judge_call_id": str(judge_call_id or ""),
        "second_judge_present": False,
        "second_judge_correct": "",
        "second_judge_supported": "",
        "second_judge_key": "",
    }


def load_final_run_rows() -> list[dict[str, Any]]:
    judgments: dict[tuple[str, str], dict[str, Any]] = {}
    for name in ("stage0_judgments.jsonl", "stage1_judgments.jsonl"):
        for row in read_jsonl(FINAL_RUN / name):
            arm_id = str(row.get("arm_id") or "")
            if arm_id not in FINAL_ARMS:
                continue
            if row.get("parse_ok") is not True:
                continue
            item_id = str(row.get("item_id") or "")
            judgments[(item_id, arm_id)] = row
    generations: dict[tuple[str, str], dict[str, Any]] = {}
    for name in ("stage0_generations.jsonl", "stage1_generations.jsonl"):
        for row in read_jsonl(FINAL_RUN / name):
            arm_id = str(row.get("arm_id") or "")
            if arm_id not in FINAL_ARMS:
                continue
            if not str(row.get("text") or "").strip():
                continue
            item_id = str(row.get("item_id") or "")
            generations[(item_id, arm_id)] = row
    result: list[dict[str, Any]] = []
    for key, judge in judgments.items():
        generation = generations.get(key)
        if generation is None:
            continue
        result.append(
            make_row(
                item_id=key[0],
                arm_id=key[1],
                generator_model=GEN_GEMINI,
                question=str(judge.get("question") or generation.get("question") or ""),
                context=str(
                    generation.get("context_sent") or judge.get("context_sent") or ""
                ),
                gold_answer=str(
                    judge.get("gold_answer") or generation.get("gold_answer") or ""
                ),
                model_answer=str(
                    judge.get("model_answer") or generation.get("text") or ""
                ),
                judge_correct=str(judge.get("correct") or ""),
                judge_supported=str(judge.get("supported") or ""),
                source="results/final_run/stage0+stage1",
            )
        )
    return result


def load_rerank_rows() -> list[dict[str, Any]]:
    generations: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(CKPT / "generations.jsonl"):
        if str(row.get("experiment") or "") != "exp4_gemini_baselines":
            continue
        if row.get("status") != "ok":
            continue
        arm_id = str(row.get("arm_id") or "")
        if arm_id not in CHECKPOINT_ARMS:
            continue
        if not str(row.get("text") or "").strip():
            continue
        item_id = str(row.get("item_id") or "")
        generations[(item_id, arm_id)] = row
    judges: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(CKPT / "judges.jsonl"):
        if str(row.get("experiment") or "") != "exp4_gemini_baselines":
            continue
        if row.get("status") != "ok" or row.get("judge_parse_ok") is not True:
            continue
        judges[str(row.get("generation_call_id") or "")] = row
    result: list[dict[str, Any]] = []
    for key, generation in generations.items():
        judge = judges.get(str(generation.get("call_id") or ""))
        if judge is None:
            continue
        result.append(
            make_row(
                item_id=key[0],
                arm_id=key[1],
                generator_model=GEN_GEMINI,
                question=str(judge.get("question") or generation.get("question") or ""),
                context=str(
                    generation.get("context_sent") or judge.get("context_sent") or ""
                ),
                gold_answer=str(
                    judge.get("gold_answer") or generation.get("gold_answer") or ""
                ),
                model_answer=str(
                    judge.get("model_answer") or generation.get("text") or ""
                ),
                judge_correct=str(judge.get("correct") or ""),
                judge_supported=str(judge.get("supported") or ""),
                source="results/mdpi_revision/checkpoints (exp4_gemini_baselines)",
                generation_call_id=str(generation.get("call_id") or ""),
                judge_call_id=str(judge.get("call_id") or ""),
            )
        )
    return result


def load_qwen_rows() -> list[dict[str, Any]]:
    generations: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(CKPT / "generations.jsonl"):
        if str(row.get("provider") or "") != "groq":
            continue
        if str(row.get("model") or "") != GEN_QWEN:
            continue
        if row.get("status") != "ok":
            continue
        if not str(row.get("text") or "").strip():
            continue
        arm_id = str(row.get("arm_id") or "")
        if arm_id not in FINAL_ARMS:
            continue
        experiment = str(row.get("experiment") or "")
        if experiment not in {"exp3_groq_full275", "exp3_groq_subset"}:
            continue
        item_id = str(row.get("item_id") or "")
        key = (item_id, arm_id)
        previous = generations.get(key)
        if previous is None:
            generations[key] = row
            continue
        if (
            str(previous.get("experiment") or "") != "exp3_groq_full275"
            and experiment == "exp3_groq_full275"
        ):
            generations[key] = row
    judges: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(CKPT / "judges.jsonl"):
        if row.get("status") != "ok" or row.get("judge_parse_ok") is not True:
            continue
        judges[str(row.get("generation_call_id") or "")] = row
    result: list[dict[str, Any]] = []
    for key, generation in generations.items():
        judge = judges.get(str(generation.get("call_id") or ""))
        if judge is None:
            continue
        result.append(
            make_row(
                item_id=key[0],
                arm_id=key[1],
                generator_model=GEN_QWEN,
                question=str(judge.get("question") or generation.get("question") or ""),
                context=str(
                    generation.get("context_sent") or judge.get("context_sent") or ""
                ),
                gold_answer=str(
                    judge.get("gold_answer") or generation.get("gold_answer") or ""
                ),
                model_answer=str(
                    judge.get("model_answer") or generation.get("text") or ""
                ),
                judge_correct=str(judge.get("correct") or ""),
                judge_supported=str(judge.get("supported") or ""),
                source=f"results/mdpi_revision/checkpoints ({generation.get('experiment')})",
                generation_call_id=str(generation.get("call_id") or ""),
                judge_call_id=str(judge.get("call_id") or ""),
            )
        )
    return result


def load_second_judge() -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(CKPT / "judges_second.jsonl"):
        if row.get("status") != "ok" or row.get("judge_parse_ok") is not True:
            continue
        key = str(row.get("second_judge_key") or "")
        if key:
            result[key] = row
    return result


def attach_second_judge(
    row: dict[str, Any], second_judge: dict[str, dict[str, Any]]
) -> None:
    key = (
        f"{row['item_id']}|{row['arm_id']}|{row['generator_model']}|{JUDGE_SECOND}"
    )
    match = second_judge.get(key)
    row["second_judge_key"] = key
    row["second_judge_present"] = match is not None
    row["second_judge_correct"] = (
        str(match.get("correct") or "").strip().lower() if match else ""
    )
    row["second_judge_supported"] = (
        str(match.get("supported") or "").strip().lower() if match else ""
    )


def enrich_row(row: dict[str, Any]) -> None:
    row["row_key"] = f"{row['generator_model']}|{row['arm_id']}|{row['item_id']}"
    row["context_state"] = context_state(row["context"])
    gold_norm = normalize_text(row["gold_answer"])
    context_norm = normalize_text(row["context"])
    row["gold_in_context"] = bool(gold_norm and gold_norm in context_norm)
    labels = {"yes", "partly", "no"}
    row["is_disagreement"] = (
        row["second_judge_correct"] in labels
        and row["judge_correct"] in labels
        and row["second_judge_correct"] != row["judge_correct"]
    )
    row["is_borderline"] = bool(
        not row["gold_in_context"]
        and (row["judge_supported"] == "yes" or row["judge_correct"] == "yes")
    )
    row["is_calibration"] = (
        row["second_judge_correct"] in labels
        and row["judge_correct"] in labels
        and row["second_judge_correct"] == row["judge_correct"]
    )


def build_pools(
    rows: list[dict[str, Any]], include_no_context: bool
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    raw = {
        "disagreement": [row for row in rows if row["is_disagreement"]],
        "borderline": [row for row in rows if row["is_borderline"]],
        "calibration": [row for row in rows if row["is_calibration"]],
    }
    if include_no_context:
        eligible = {name: list(group) for name, group in raw.items()}
    else:
        eligible = {
            name: [row for row in group if row["context_state"] == "WITH CONTEXT"]
            for name, group in raw.items()
        }
    return raw, eligible


def round_robin_take(
    rows: list[dict[str, Any]], limit: int, label: str, seed: int
) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(
        rows,
        key=lambda item: (
            item["generator_model"],
            item["arm_id"],
            item["item_id"],
        ),
    ):
        groups[(row["generator_model"], row["arm_id"])].append(row)
    for key in sorted(groups):
        random.Random(f"{seed}|{label}|{key[0]}|{key[1]}").shuffle(groups[key])
    order = sorted(groups)
    result: list[dict[str, Any]] = []
    while len(result) < limit:
        progressed = False
        for key in order:
            if groups[key]:
                result.append(groups[key].pop(0))
                progressed = True
                if len(result) >= limit:
                    break
        if not progressed:
            break
    return result


def select_rows(
    eligible: dict[str, list[dict[str, Any]]],
    *,
    seed: int,
    shortfall_policy: str,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    list[dict[str, Any]],
    dict[str, int],
]:
    selected: dict[str, list[dict[str, Any]]] = {}
    used: set[str] = set()
    for name in ("disagreement", "borderline", "calibration"):
        candidates = [
            row for row in eligible[name] if row["row_key"] not in used
        ]
        chosen = round_robin_take(candidates, REQUESTED[name], f"select:{name}", seed)
        for row in chosen:
            row["pool"] = name
            row["selection_stratum"] = name
            row["intended_stratum"] = name
        selected[name] = chosen
        used.update(row["row_key"] for row in chosen)
    shortfall = {
        name: REQUESTED[name] - len(selected[name])
        for name in ("disagreement", "borderline", "calibration")
    }
    total_shortfall = sum(shortfall.values())
    fill: list[dict[str, Any]] = []
    if total_shortfall > 0:
        if shortfall_policy == "error":
            raise RuntimeError(
                "requested quotas not met: "
                + ", ".join(
                    f"{name}={len(selected[name])}/{REQUESTED[name]}"
                    for name in ("disagreement", "borderline", "calibration")
                )
                + f"; eligible={ {name: len(eligible[name]) for name in eligible} }"
            )
        if shortfall_policy == "fill-borderline":
            fill_sources = ["borderline"]
        else:
            fill_sources = ["borderline", "calibration", "disagreement"]
        deficit_slots: list[str] = []
        for name in ("disagreement", "borderline", "calibration"):
            deficit_slots.extend([name] * max(0, shortfall[name]))
        slot_index = 0
        for source_name in fill_sources:
            if slot_index >= len(deficit_slots):
                break
            need = len(deficit_slots) - slot_index
            candidates = [
                row for row in eligible[source_name] if row["row_key"] not in used
            ]
            chosen = round_robin_take(
                candidates, need, f"fill:{source_name}", seed
            )
            for row in chosen:
                row["pool"] = source_name
                row["selection_stratum"] = "shortfall_fill"
                row["intended_stratum"] = deficit_slots[slot_index]
                slot_index += 1
                fill.append(row)
                used.add(row["row_key"])
        if slot_index < len(deficit_slots):
            raise RuntimeError(
                f"shortfall policy {shortfall_policy!r} could not fill "
                f"{len(deficit_slots) - slot_index} rows"
            )
    return selected, fill, shortfall


def overlap_count(
    left: list[dict[str, Any]], right: list[dict[str, Any]]
) -> int:
    left_keys = {row["row_key"] for row in left}
    right_keys = {row["row_key"] for row in right}
    return len(left_keys & right_keys)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--key", type=Path, default=DEFAULT_KEY)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--shortfall-policy",
        choices=("error", "fill-borderline", "fill-any"),
        default="error",
    )
    parser.add_argument("--include-no-context", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    csv_path = args.csv.resolve()
    key_path = args.key.resolve()
    if not args.dry_run:
        if csv_path.exists() and not args.force:
            raise SystemExit(
                f"refusing to overwrite existing annotations: {display_path(csv_path)} "
                "(use --force)"
            )
        if key_path.exists() and not args.force:
            raise SystemExit(
                f"refusing to overwrite existing key: {display_path(key_path)} "
                "(use --force)"
            )

    rows = load_final_run_rows() + load_rerank_rows() + load_qwen_rows()
    second_judge = load_second_judge()
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        attach_second_judge(row, second_judge)
        enrich_row(row)
        unique.setdefault(row["row_key"], row)
    rows = list(unique.values())

    raw_pools, eligible_pools = build_pools(rows, args.include_no_context)
    try:
        selected, fill, shortfall = select_rows(
            eligible_pools,
            seed=args.seed,
            shortfall_policy=args.shortfall_policy,
        )
    except RuntimeError as exc:
        raise SystemExit(f"error: {exc}") from exc

    selected_all: list[dict[str, Any]] = []
    for name in ("disagreement", "borderline", "calibration"):
        selected_all.extend(selected[name])
    selected_all.extend(fill)
    random.Random(args.seed).shuffle(selected_all)
    for index, row in enumerate(selected_all, start=1):
        row["audit_id"] = f"E{index:03d}"

    selected_counts = Counter(row["selection_stratum"] for row in selected_all)
    pool_counts = Counter(row["pool"] for row in selected_all)
    raw_counts = {name: len(group) for name, group in raw_pools.items()}
    eligible_counts = {name: len(group) for name, group in eligible_pools.items()}
    excluded_no_context = {
        name: sum(1 for row in group if row["context_state"] != "WITH CONTEXT")
        for name, group in raw_pools.items()
    }
    overlaps_raw = {
        "disagreement_borderline": overlap_count(
            raw_pools["disagreement"], raw_pools["borderline"]
        ),
        "disagreement_calibration": overlap_count(
            raw_pools["disagreement"], raw_pools["calibration"]
        ),
        "borderline_calibration": overlap_count(
            raw_pools["borderline"], raw_pools["calibration"]
        ),
    }
    summary = {
        "requested": dict(REQUESTED),
        "selected": dict(selected_counts),
        "pool_counts": dict(pool_counts),
        "shortfall": shortfall,
        "fill_n": len(fill),
        "fill_sources": dict(Counter(row["pool"] for row in fill)),
        "raw_pool_counts": raw_counts,
        "eligible_pool_counts": eligible_counts,
        "excluded_no_context": excluded_no_context,
        "raw_overlaps": overlaps_raw,
        "generators": dict(Counter(row["generator_model"] for row in selected_all)),
        "arms": dict(Counter(row["arm_id"] for row in selected_all)),
        "sources": dict(Counter(row["source"] for row in selected_all)),
        "include_no_context": args.include_no_context,
    }

    if args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in selected_all:
            writer.writerow(
                {
                    "audit_id": row["audit_id"],
                    "question": row["question"],
                    "context": row["context"],
                    "gold_answer": row["gold_answer"],
                    "model_answer": row["model_answer"],
                    "correctness_annotator_1": "",
                    "supported_annotator_1": "",
                    "notes_annotator_1": "",
                    "correctness_annotator_2": "",
                    "supported_annotator_2": "",
                    "notes_annotator_2": "",
                }
            )

    key_payload = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "seed": args.seed,
        "csv_path": display_path(csv_path),
        "requested_quota": dict(REQUESTED),
        "selected_quota": dict(selected_counts),
        "pool_counts": dict(pool_counts),
        "shortfall": shortfall,
        "shortfall_policy": args.shortfall_policy,
        "fill_n": len(fill),
        "fill_sources": dict(Counter(row["pool"] for row in fill)),
        "include_no_context": args.include_no_context,
        "raw_pool_counts": raw_counts,
        "eligible_pool_counts": eligible_counts,
        "excluded_no_context": excluded_no_context,
        "raw_overlaps": overlaps_raw,
        "generators": dict(Counter(row["generator_model"] for row in selected_all)),
        "arms": dict(Counter(row["arm_id"] for row in selected_all)),
        "sources": dict(Counter(row["source"] for row in selected_all)),
        "rows": [
            {
                "audit_id": row["audit_id"],
                "item_id": row["item_id"],
                "generator_model": row["generator_model"],
                "arm_id": row["arm_id"],
                "pool": row["pool"],
                "selection_stratum": row["selection_stratum"],
                "intended_stratum": row["intended_stratum"],
                "context_state": row["context_state"],
                "gold_in_context": row["gold_in_context"],
                "judge_correct": row["judge_correct"],
                "judge_supported": row["judge_supported"],
                "second_judge_present": row["second_judge_present"],
                "second_judge_correct": row["second_judge_correct"],
                "second_judge_supported": row["second_judge_supported"],
                "second_judge_key": row["second_judge_key"],
                "generation_call_id": row["generation_call_id"],
                "judge_call_id": row["judge_call_id"],
                "source": row["source"],
            }
            for row in selected_all
        ],
    }
    write_json(key_path, key_payload)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote {display_path(csv_path)}")
    print(f"wrote {display_path(key_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
