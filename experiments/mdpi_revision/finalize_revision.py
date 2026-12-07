from __future__ import annotations

import csv
import json
import math
import random
import re
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "mdpi_revision"
TABLE_DIR = OUT / "tables"
CKPT = OUT / "checkpoints"
FINAL_RUN = ROOT / "results" / "final_run"
SAMPLE_200_PATH = OUT / "second_judge_sample_200.json"
SEED = 20261110
RESAMPLES = 10000
Z = 1.959963984540054
ARMS = ("C0", "dense_top5_C1", "M1_B512", "M2_B512")
BUDGET_ARMS = (
    "M1_B256",
    "M1_B512",
    "M1_B1024",
    "M2_B256",
    "M2_B512",
    "M2_B1024",
)
GEN_GEMINI = "gemini-3.1-flash-lite"
GEN_QWEN = "qwen/qwen3.8-27b"
JUDGE_GEMINI = "gemini-3.5-flash-lite"
JUDGE_SECOND = "openai/gpt-oss-120b"
BANGLA_DIGITS = "০১২৩৪৫৬৭৮৯"
ASCII_DIGITS = "0123456789"
_DIGIT_TABLE = str.maketrans(BANGLA_DIGITS, ASCII_DIGITS)
_WS_RE = re.compile(r"\s+")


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
    text = unicodedata.normalize("NFC", text).translate(_DIGIT_TABLE).lower()
    text = "".join(
        " " if unicodedata.category(ch).startswith("P") else ch for ch in text
    )
    return _WS_RE.sub(" ", text).strip()


def wilson(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / denom
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def rate(k: int, n: int) -> dict[str, Any]:
    low, high = wilson(k, n)
    return {
        "k": k,
        "n": n,
        "rate": round(k / n, 6) if n else 0.0,
        "wilson95": [round(low, 6), round(high, 6)],
    }


def fmt_rate(entry: dict[str, Any]) -> str:
    if not entry["n"]:
        return "n/a"
    return (
        f"{100 * entry['rate']:.1f}% "
        f"[{100 * entry['wilson95'][0]:.1f}, {100 * entry['wilson95'][1]:.1f}] "
        f"(n={entry['n']})"
    )


def kappa(human: list[str], judge: list[str]) -> float:
    if not human or len(human) != len(judge):
        return 0.0
    labels = sorted(set(human) | set(judge))
    n = len(human)
    observed = sum(a == b for a, b in zip(human, judge)) / n
    expected = 0.0
    for label in labels:
        expected += (human.count(label) / n) * (judge.count(label) / n)
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1 - expected)


def kappa_bootstrap(
    human: list[str], judge: list[str], resamples: int = RESAMPLES
) -> list[float]:
    if not human:
        return [0.0, 0.0]
    rng = random.Random(SEED)
    values: list[float] = []
    n = len(human)
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        values.append(kappa([human[i] for i in idx], [judge[i] for i in idx]))
    values.sort()
    return [
        round(values[int(0.025 * len(values))], 6),
        round(values[int(0.975 * len(values)) - 1], 6),
    ]


def agreement_block(
    human: list[str], judge: list[str], *, with_kappa_ci: bool = True
) -> dict[str, Any]:
    n = len(human)
    agrees = sum(a == b for a, b in zip(human, judge))
    observed = agrees / n if n else 0.0
    low, high = wilson(agrees, n)
    observed_kappa = kappa(human, judge)
    block = {
        "n": n,
        "agrees": agrees,
        "observed_agreement": round(observed, 6),
        "agreement_wilson95": [round(low, 6), round(high, 6)],
        "cohen_kappa": round(observed_kappa, 6),
    }
    if with_kappa_ci:
        block["kappa_bootstrap95"] = kappa_bootstrap(human, judge)
    return block


def paired_bootstrap_delta(
    pairs: list[tuple[int, int]], resamples: int = RESAMPLES
) -> dict[str, Any]:
    if not pairs:
        return {"n": 0, "delta": 0.0, "bootstrap95": [0.0, 0.0]}
    n = len(pairs)
    observed = sum(a - b for a, b in pairs) / n
    rng = random.Random(SEED)
    values: list[float] = []
    for _ in range(resamples):
        total = 0
        for _ in range(n):
            a, b = pairs[rng.randrange(n)]
            total += a - b
        values.append(total / n)
    values.sort()
    return {
        "n": n,
        "delta": round(observed, 6),
        "delta_pp": round(100 * observed, 3),
        "bootstrap95": [
            round(values[int(0.025 * len(values))], 6),
            round(values[int(0.975 * len(values)) - 1], 6),
        ],
    }


def load_data() -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    generations: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(CKPT / "generations.jsonl"):
        if row.get("status") == "ok":
            generations[str(row["call_id"])] = row
    judges: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(CKPT / "judges.jsonl"):
        if row.get("status") == "ok" and row.get("judge_parse_ok") is True:
            judges[str(row["generation_call_id"])] = row
    second = read_jsonl(CKPT / "judges_second.jsonl")
    contexts: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(OUT / "contexts.jsonl"):
        contexts.setdefault(str(row["item_id"]), row)
    return generations, judges, second, contexts


def join_records(
    generations: dict[str, dict[str, Any]], judges: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for call_id, gen in generations.items():
        judge = judges.get(call_id)
        if judge is None:
            continue
        records.append(
            {
                "call_id": call_id,
                "experiment": gen["experiment"],
                "provider": gen.get("provider"),
                "generator_model": gen["model"],
                "arm": gen["arm_id"],
                "item_id": gen["item_id"],
                "category": gen["category"],
                "question": gen.get("question") or "",
                "gold_answer": gen.get("gold_answer") or "",
                "model_answer": gen.get("text") or "",
                "context": gen.get("context_sent") or "",
                "context_tokens": int(gen.get("context_tokens") or 0),
                "prompt_tokens": int((gen.get("usage") or {}).get("input_tokens") or 0),
                "correct": str(judge.get("correct") or ""),
                "supported": str(judge.get("supported") or ""),
                "abstain_appropriate": str(judge.get("abstain_appropriate") or ""),
                "judge_reason": str(judge.get("reason") or ""),
            }
        )
    return records


def language_map(contexts: dict[str, dict[str, Any]]) -> dict[str, str]:
    custom_path = ROOT / "bangla-rag" / "data" / "custom_final_v3.csv"
    custom = list(csv.DictReader(custom_path.open(encoding="utf-8-sig", newline="")))
    by_question: dict[str, dict[str, str]] = {}
    for row in custom:
        by_question.setdefault(row["question"], row)
    result: dict[str, str] = {}
    for item_id, context in contexts.items():
        row = by_question.get(context["question"])
        if row is None:
            result[item_id] = "unknown"
        else:
            result[item_id] = "natural" if row.get("language_pair") == "bn-bn" else "translated"
    return result


def summarize(
    records: list[dict[str, Any]],
    *,
    answerable: bool = True,
    key: str = "arm",
) -> list[dict[str, Any]]:
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record[key]].append(record)
    output: list[dict[str, Any]] = []
    for group_key in sorted(groups, key=lambda value: str(value)):
        rows = groups[group_key]
        if answerable:
            rows = [row for row in rows if row["category"] == "answerable"]
        n = len(rows)
        strict = sum(row["correct"] == "yes" for row in rows)
        lenient = sum(row["correct"] in {"yes", "partly"} for row in rows)
        abstained = sum(row["correct"] == "abstained" for row in rows)
        output.append(
            {
                "group": group_key,
                "n": n,
                "strict": rate(strict, n),
                "lenient": rate(lenient, n),
                "abstained": rate(abstained, n),
                "mean_context_tokens": round(
                    sum(row["context_tokens"] for row in rows) / n, 2
                )
                if n
                else 0.0,
                "mean_prompt_tokens": round(
                    sum(row["prompt_tokens"] for row in rows) / n, 2
                )
                if n
                else 0.0,
            }
        )
    return output


def unanswerable_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["category"] == "answerable":
            continue
        groups[(record["generator_model"], record["arm"])].append(record)
    output: list[dict[str, Any]] = []
    for (generator, arm), rows in sorted(groups.items()):
        n = len(rows)
        appropriate = sum(
            row["correct"] == "abstained" or row["abstain_appropriate"] == "yes"
            for row in rows
        )
        output.append(
            {
                "generator_model": generator,
                "arm": arm,
                "n": n,
                "appropriate_abstention": rate(appropriate, n),
            }
        )
    return output


def table_a(records: list[dict[str, Any]]) -> dict[str, Any]:
    rows = summarize(
        [row for row in records if row["experiment"] == "exp2_m1_m2"],
        answerable=True,
        key="arm",
    )
    for row in rows:
        arm = str(row["group"])
        row["family"], row["budget"] = arm.split("_B")
        row["budget"] = int(row["budget"])
    return {
        "title": "Budget sweep: M1 and M2 at 256, 512, and 1024 tokens",
        "scope": "exp2_m1_m2; 224 answerable test items; frozen Gemini-3.5-flash-lite judge",
        "rows": rows,
    }


def table_b(
    records: list[dict[str, Any]], contexts: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    relevant = [
        row
        for row in records
        if row["experiment"] in {"exp1_rawtrunc", "exp2_m1_m2"}
        and row["arm"] in {"RawTrunc_B512", "M1_B512", "M2_B512"}
        and row["category"] == "answerable"
    ]
    rows = summarize(relevant, answerable=True, key="arm")
    by_key = {
        (row["item_id"], row["arm"]): (row["correct"] == "yes") for row in relevant
    }
    comparisons: list[dict[str, Any]] = []
    for arm in ("M1_B512", "M2_B512"):
        pairs = [
            (int(by_key[(item, arm)]), int(by_key[(item, "RawTrunc_B512")]))
            for item in {row["item_id"] for row in relevant}
            if (item, arm) in by_key and (item, "RawTrunc_B512") in by_key
        ]
        result = paired_bootstrap_delta(pairs)
        result["arm"] = arm
        result["baseline"] = "RawTrunc_B512"
        comparisons.append(result)
    return {
        "title": "RawTrunc_B512 baseline versus budget-matched compression",
        "scope": "224 answerable test items; RawTrunc_B512 is strict UTF-8-safe truncation of dense top-5 at 512 o200k tokens",
        "rows": rows,
        "paired_comparisons": comparisons,
    }


def table_c(
    records: list[dict[str, Any]], languages: dict[str, str]
) -> dict[str, Any]:
    relevant = [
        row
        for row in records
        if row["experiment"] == "exp3_gemini_subset"
        and row["arm"] in ARMS
        and row["category"] == "answerable"
    ]
    rows: list[dict[str, Any]] = []
    for subset in ("translated", "natural"):
        subset_rows = [row for row in relevant if languages.get(row["item_id"]) == subset]
        for arm in ARMS:
            arm_rows = [row for row in subset_rows if row["arm"] == arm]
            n = len(arm_rows)
            rows.append(
                {
                    "subset": subset,
                    "arm": arm,
                    "n": n,
                    "strict": rate(
                        sum(row["correct"] == "yes" for row in arm_rows), n
                    ),
                    "lenient": rate(
                        sum(row["correct"] in {"yes", "partly"} for row in arm_rows),
                        n,
                    ),
                    "abstained": rate(
                        sum(row["correct"] == "abstained" for row in arm_rows), n
                    ),
                    "mean_prompt_tokens": round(
                        sum(row["prompt_tokens"] for row in arm_rows) / n, 2
                    )
                    if n
                    else 0.0,
                }
            )
    return {
        "title": "Translated versus naturally occurring Bangla subset",
        "scope": "exp3_gemini_subset; 48 translated and 34 natural answerable items; frozen Gemini-3.5-flash-lite judge",
        "rows": rows,
    }


def table_d_cross(records: list[dict[str, Any]]) -> dict[str, Any]:
    relevant = [
        row
        for row in records
        if row["experiment"] in {"exp3_gemini_subset", "exp3_groq_subset"}
        and row["arm"] in ARMS
    ]
    answerable: list[dict[str, Any]] = []
    unanswerable = unanswerable_summary(relevant)
    for generator in (GEN_GEMINI, GEN_QWEN):
        generator_rows = [
            row
            for row in relevant
            if row["generator_model"] == generator and row["category"] == "answerable"
        ]
        for arm in ARMS:
            rows = [row for row in generator_rows if row["arm"] == arm]
            n = len(rows)
            answerable.append(
                {
                    "generator_model": generator,
                    "arm": arm,
                    "n": n,
                    "strict": rate(sum(row["correct"] == "yes" for row in rows), n),
                    "lenient": rate(
                        sum(row["correct"] in {"yes", "partly"} for row in rows), n
                    ),
                    "abstained": rate(
                        sum(row["correct"] == "abstained" for row in rows), n
                    ),
                    "mean_prompt_tokens": round(
                        sum(row["prompt_tokens"] for row in rows) / n, 2
                    )
                    if n
                    else 0.0,
                }
            )
    return {
        "title": "Cross-model comparison: Gemini versus Qwen generator on the same 100-item subset",
        "scope": "exp3_gemini_subset and exp3_groq_subset; 82 answerable and 18 unanswerable items; frozen Gemini-3.5-flash-lite judge",
        "answerable": answerable,
        "unanswerable": unanswerable,
    }


def correct_second_judge_table(
    second_rows: list[dict[str, Any]],
    generations: dict[str, dict[str, Any]],
    judges: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    manifest = json.loads(SAMPLE_200_PATH.read_text(encoding="utf-8"))
    sample_rows = manifest["rows"]
    second = {
        str(row["second_judge_key"]): row
        for row in second_rows
        if row.get("status") == "ok" and row.get("judge_parse_ok") is True
    }
    final_generations: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for path in (
        FINAL_RUN / "stage0_generations.jsonl",
        FINAL_RUN / "stage1_generations.jsonl",
    ):
        for row in read_jsonl(path):
            final_generations[(str(row["item_id"]), str(row["arm_id"]))].append(row)
    final_judgments: dict[tuple[str, str], dict[str, Any]] = {}
    for path in (
        FINAL_RUN / "stage0_judgments.jsonl",
        FINAL_RUN / "stage1_judgments.jsonl",
    ):
        for row in read_jsonl(path):
            if row.get("parse_ok") is True or row.get("judge_parse_ok") is True:
                final_judgments[(str(row["item_id"]), str(row["arm_id"]))] = row
    qwen_generations: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in generations.values():
        if row.get("status") == "ok" and row.get("model") == GEN_QWEN:
            qwen_generations[(str(row["item_id"]), str(row["arm_id"]))].append(row)
    paired: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for manifest_row in sample_rows:
        item_id = str(manifest_row["item_id"])
        arm = str(manifest_row["arm"])
        generator = str(manifest_row["generator_model"])
        key = f"{item_id}|{arm}|{generator}|{JUDGE_SECOND}"
        second_row = second.get(key)
        if second_row is None:
            missing.append({"key": key, "reason": "missing_second_judge"})
            continue
        expected = normalize_text(str(second_row.get("model_answer") or ""))
        generation = None
        original = None
        if generator == GEN_GEMINI:
            for candidate in final_generations.get((item_id, arm), []):
                if normalize_text(str(candidate.get("text") or "")) == expected:
                    generation = candidate
                    break
            original = final_judgments.get((item_id, arm))
        elif generator == GEN_QWEN:
            for candidate in qwen_generations.get((item_id, arm), []):
                if normalize_text(str(candidate.get("text") or "")) == expected:
                    generation = candidate
                    break
            if generation is not None:
                original = judges.get(str(generation.get("call_id")))
        if generation is None or original is None:
            missing.append(
                {
                    "key": key,
                    "reason": "missing_matching_original"
                    if generation is not None
                    else "missing_matching_answer",
                }
            )
            continue
        paired.append(
            {
                "item_id": item_id,
                "arm": arm,
                "generator_model": generator,
                "second_correct": str(second_row.get("correct") or ""),
                "original_correct": str(original.get("correct") or ""),
                "second_reason": str(second_row.get("reason") or ""),
                "original_reason": str(original.get("reason") or ""),
                "ipw_weight": float(manifest_row.get("ipw_weight") or 1.0),
            }
        )

    def ipw(rows: list[dict[str, Any]]) -> float:
        denominator = sum(row["ipw_weight"] for row in rows)
        numerator = sum(
            row["ipw_weight"]
            for row in rows
            if row["second_correct"] == row["original_correct"]
        )
        return round(numerator / denominator, 6) if denominator else 0.0

    def blocks(rows: list[dict[str, Any]]) -> dict[str, Any]:
        human = [row["second_correct"] for row in rows]
        judge = [row["original_correct"] for row in rows]
        block = agreement_block(human, judge)
        block["ipw_weighted_agreement"] = ipw(rows)
        return block

    by_generator: dict[str, Any] = {}
    for generator in (GEN_GEMINI, GEN_QWEN):
        by_generator[generator] = blocks(
            [row for row in paired if row["generator_model"] == generator]
        )
    strict_accuracy: dict[str, Any] = {}
    arm_rankings: dict[str, dict[str, list[str]]] = {}
    arm_rankings_invariant: dict[str, bool] = {}
    for generator in (GEN_GEMINI, GEN_QWEN):
        strict_accuracy[generator] = {}
        for arm in ARMS:
            rows = [
                row
                for row in paired
                if row["generator_model"] == generator and row["arm"] == arm
            ]
            n = len(rows)
            strict_accuracy[generator][arm] = {
                "n": n,
                "gemini_judge_strict_accuracy": round(
                    sum(row["original_correct"] == "yes" for row in rows) / n, 6
                )
                if n
                else 0.0,
                "second_judge_strict_accuracy": round(
                    sum(row["second_correct"] == "yes" for row in rows) / n, 6
                )
                if n
                else 0.0,
            }
        arm_rankings[generator] = {}
        for judge_name, accuracy_key in (
            ("gemini_judge", "gemini_judge_strict_accuracy"),
            ("second_judge", "second_judge_strict_accuracy"),
        ):
            arm_rankings[generator][judge_name] = sorted(
                ARMS,
                key=lambda arm: (
                    -strict_accuracy[generator][arm][accuracy_key],
                    arm,
                ),
            )
        arm_rankings_invariant[generator] = (
            arm_rankings[generator]["gemini_judge"]
            == arm_rankings[generator]["second_judge"]
        )
    label_pairs: dict[str, dict[str, int]] = {}
    for generator in (GEN_GEMINI, GEN_QWEN):
        counts: dict[str, int] = defaultdict(int)
        for row in paired:
            if row["generator_model"] == generator:
                counts[f"{row['original_correct']} -> {row['second_correct']}"] += 1
        label_pairs[generator] = dict(sorted(counts.items()))
    return {
        "title": "Second-judge agreement and bias",
        "generated_at_utc": utc_now(),
        "seed": SEED,
        "bootstrap_resamples": RESAMPLES,
        "sample_manifest": str(SAMPLE_200_PATH),
        "paired_rows": len(paired),
        "missing_rows": missing,
        "by_generator": by_generator,
        "overall": blocks(paired),
        "strict_accuracy_by_arm": strict_accuracy,
        "arm_rankings": arm_rankings,
        "arm_rankings_invariant": arm_rankings_invariant,
        "label_pairs": label_pairs,
        "notes": [
            "Each second-judge row is paired with the original Gemini-3.5-flash-lite judgment for the same generator, item, arm, and exact answer text.",
            "Gemini answers are resolved from the frozen final_run stage0/stage1 answer and judgment files; Qwen answers are resolved from the revision checkpoint.",
            "Agreement uses a 95% Wilson score interval; Cohen's kappa uses a 10,000-resample bootstrap 95% CI.",
            "IPW restores population weights after hard-row oversampling using the frozen sample manifest.",
            "This table supersedes the earlier table that keyed original judgments only by item and arm and therefore compared some Qwen answers with Gemini answers.",
        ],
    }


def second_judge_markdown(result: dict[str, Any]) -> str:
    def cell(block: dict[str, Any]) -> str:
        return (
            f"{block['observed_agreement']:.4f} "
            f"[{block['agreement_wilson95'][0]:.4f}, {block['agreement_wilson95'][1]:.4f}] / "
            f"{block['cohen_kappa']:.4f} "
            f"[{block['kappa_bootstrap95'][0]:.4f}, {block['kappa_bootstrap95'][1]:.4f}]"
        )

    lines = [
        "# Table D: second-judge agreement and bias",
        "",
        "Agreement uses a 95% Wilson score interval; Cohen's kappa uses a 10,000-resample paired bootstrap 95% CI. IPW restores population weights after hard-row oversampling.",
        "",
        "| generator family | n | agreement [Wilson CI] / kappa [bootstrap CI] | IPW agreement |",
        "|---|---:|---:|---:|",
    ]
    for generator, label in (
        (GEN_GEMINI, "Gemini answers"),
        (GEN_QWEN, "Qwen answers"),
    ):
        block = result["by_generator"][generator]
        lines.append(
            f"| {label} | {block['n']} | {cell(block)} | "
            f"{block['ipw_weighted_agreement']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Strict accuracy by arm",
            "",
            "| generator family | arm | n | Gemini judge | second judge |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for generator, label in (
        (GEN_GEMINI, "Gemini answers"),
        (GEN_QWEN, "Qwen answers"),
    ):
        for arm in ARMS:
            row = result["strict_accuracy_by_arm"][generator][arm]
            lines.append(
                f"| {label} | {arm} | {row['n']} | "
                f"{row['gemini_judge_strict_accuracy']:.4f} | "
                f"{row['second_judge_strict_accuracy']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## Arm rankings",
            "",
            f"- Gemini answers invariant: {result['arm_rankings_invariant'][GEN_GEMINI]}",
            f"- Qwen answers invariant: {result['arm_rankings_invariant'][GEN_QWEN]}",
            "",
            "## Notes",
            "",
        ]
    )
    lines.extend(f"- {note}" for note in result["notes"])
    lines.append("")
    return "\n".join(lines)


def second_judge_latex(result: dict[str, Any]) -> str:
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Second-judge agreement and accuracy consistency.}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Generator & n & Agreement & Cohen's $\\kappa$ & IPW agreement \\\\",
        "\\midrule",
    ]
    for generator, label in (
        (GEN_GEMINI, "Gemini answers"),
        (GEN_QWEN, "Qwen answers"),
    ):
        block = result["by_generator"][generator]
        lines.append(
            f"{label} & {block['n']} & {block['observed_agreement']:.4f} & "
            f"{block['cohen_kappa']:.4f} & {block['ipw_weighted_agreement']:.4f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


def write_second_judge_table(result: dict[str, Any]) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    write_json(TABLE_DIR / "table_d_second_judge.json", result)
    (TABLE_DIR / "table_d_second_judge.md").write_text(
        second_judge_markdown(result), encoding="utf-8"
    )
    (TABLE_DIR / "table_d_second_judge.tex").write_text(
        second_judge_latex(result), encoding="utf-8"
    )


def load_human() -> tuple[list[dict[str, str]], dict[str, dict[str, Any]]]:
    csv_path = OUT / "human_tiebreak_40.csv"
    key_path = OUT / "human_tiebreak_40_key.json"
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig", newline="")))
    key_payload = json.loads(key_path.read_text(encoding="utf-8"))
    key = {str(row["blind_id"]): row for row in key_payload["rows"]}
    return rows, key


def human_tiebreak(
    human_rows: list[dict[str, str]],
    key: dict[str, dict[str, Any]],
    generations: dict[str, dict[str, Any]],
    judges: dict[str, dict[str, Any]],
    second_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    second = {str(row["second_judge_key"]): row for row in second_rows}
    gen_by_key = {
        (
            str(row["item_id"]),
            str(row["arm_id"]),
            str(row["model"]),
        ): row
        for row in generations.values()
    }
    joined: list[dict[str, Any]] = []
    mismatches: list[dict[str, str]] = []
    for row in human_rows:
        blind_id = row["blind_id"]
        key_row = key[blind_id]
        item_id = str(key_row["item_id"])
        arm = str(key_row["arm"])
        generator = str(key_row["generator_model"])
        gen = gen_by_key.get((item_id, arm, generator))
        if gen is None:
            continue
        judge = judges.get(str(gen["call_id"]))
        second_key = f"{item_id}|{arm}|{generator}|{JUDGE_SECOND}"
        second_row = second.get(second_key)
        if judge is None or second_row is None:
            continue
        csv_a = row["correct_A"].strip()
        csv_b = row["correct_B"].strip()
        a_is_gemini = key_row["judge_A"] == JUDGE_GEMINI
        gemini_label = csv_a if a_is_gemini else csv_b
        second_label = csv_b if a_is_gemini else csv_a
        if gemini_label != str(judge.get("correct") or ""):
            mismatches.append(
                {
                    "blind_id": blind_id,
                    "judge": JUDGE_GEMINI,
                    "csv": gemini_label,
                    "checkpoint": str(judge.get("correct") or ""),
                }
            )
        if second_label != str(second_row.get("correct") or ""):
            mismatches.append(
                {
                    "blind_id": blind_id,
                    "judge": JUDGE_SECOND,
                    "csv": second_label,
                    "checkpoint": str(second_row.get("correct") or ""),
                }
            )
        joined.append(
            {
                "blind_id": blind_id,
                "item_id": item_id,
                "arm": arm,
                "generator_model": generator,
                "human": row["human_correct"].strip(),
                "gemini": str(judge.get("correct") or ""),
                "second": str(second_row.get("correct") or ""),
                "human_notes": row.get("human_notes") or "",
                "question": row.get("question") or gen.get("question") or "",
                "gold_answer": row.get("gold_answer") or gen.get("gold_answer") or "",
                "model_answer": row.get("model_answer") or gen.get("text") or "",
                "context": gen.get("context_sent") or "",
                "gemini_reason": str(judge.get("reason") or ""),
                "second_reason": str(second_row.get("reason") or ""),
                "judge_disagreement": str(judge.get("correct") or "")
                != str(second_row.get("correct") or ""),
            }
        )

    def blocks(rows: list[dict[str, Any]]) -> dict[str, Any]:
        human = [row["human"] for row in rows]
        return {
            "human_vs_gemini": agreement_block(human, [row["gemini"] for row in rows]),
            "human_vs_second": agreement_block(human, [row["second"] for row in rows]),
        }

    by_generator: dict[str, Any] = {}
    for generator in (GEN_GEMINI, GEN_QWEN):
        rows = [row for row in joined if row["generator_model"] == generator]
        by_generator[generator] = blocks(rows)
    by_arm: dict[str, Any] = {}
    for arm in ARMS:
        rows = [row for row in joined if row["arm"] == arm]
        if rows:
            by_arm[arm] = blocks(rows)
    disagreement_rows = [row for row in joined if row["judge_disagreement"]]
    agreement_rows = [row for row in joined if not row["judge_disagreement"]]
    by_generator_disagreement = {
        generator: blocks(
            [row for row in disagreement_rows if row["generator_model"] == generator]
        )
        for generator in (GEN_GEMINI, GEN_QWEN)
    }
    by_generator_agreement = {
        generator: blocks(
            [row for row in agreement_rows if row["generator_model"] == generator]
        )
        for generator in (GEN_GEMINI, GEN_QWEN)
    }
    return {
        "title": "40-row human audit of hard judge cases",
        "generated_at_utc": utc_now(),
        "n": len(joined),
        "judge_disagreement_n": len(disagreement_rows),
        "judge_agreement_n": len(agreement_rows),
        "overall": blocks(joined),
        "disagreement_subset": blocks(disagreement_rows),
        "agreement_subset": blocks(agreement_rows),
        "by_generator": by_generator,
        "by_generator_disagreement_subset": by_generator_disagreement,
        "by_generator_agreement_subset": by_generator_agreement,
        "by_arm": by_arm,
        "label_mismatches_csv_vs_checkpoints": mismatches,
        "notes": [
            "Human labels are the completed human_correct column in human_tiebreak_40.csv.",
            "The key file maps blind IDs to item, arm, generator, and judge order; judge labels are verified against judges.jsonl and judges_second.jsonl.",
            "The legacy export intended 40 judge disagreements, but the frozen checkpoint labels show 9 true disagreements and 31 agreements in this 40-row hard-row audit; the CSV's correct_A/correct_B columns are stale and are not used.",
            "Agreement uses a 95% Wilson score interval; Cohen's kappa uses a 10,000-resample bootstrap 95% CI.",
        ],
    }


def table_markdown_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> str:
    header = "| " + " | ".join(label for _, label in columns) + " |"
    sep = "|" + "|".join("---" for _ in columns) + "|"
    lines = [header, sep]
    for row in rows:
        values: list[str] = []
        for key, _ in columns:
            value = row.get(key, "")
            if isinstance(value, dict):
                value = fmt_rate(value)
            elif isinstance(value, float):
                value = f"{value:.2f}"
            values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_table(
    stem: str,
    title: str,
    scope: str,
    rows: list[dict[str, Any]],
    columns: list[tuple[str, str]],
    payload: dict[str, Any],
) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    write_json(TABLE_DIR / f"{stem}.json", payload)
    body = [
        f"# {title}",
        "",
        scope,
        "",
        table_markdown_table(rows, columns),
        "",
    ]
    (TABLE_DIR / f"{stem}.md").write_text("\n".join(body), encoding="utf-8")
    tex = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{title}}}",
        "\\begin{tabular}{" + "l" * len(columns) + "}",
        "\\toprule",
        " & ".join(label.replace("%", "\\%") for _, label in columns) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        values: list[str] = []
        for key, _ in columns:
            value = row.get(key, "")
            if isinstance(value, dict):
                value = fmt_rate(value).replace("%", "\\%")
            elif isinstance(value, float):
                value = f"{value:.2f}"
            values.append(str(value).replace("%", "\\%"))
        tex.append(" & ".join(values) + " \\\\")
    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    (TABLE_DIR / f"{stem}.tex").write_text("\n".join(tex), encoding="utf-8")


def human_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Human audit of hard judge cases",
        "",
        (
            "The 40-row audit contains "
            f"{result['judge_disagreement_n']} true judge disagreements and "
            f"{result['judge_agreement_n']} judge agreements under the frozen "
            "checkpoint labels. Human labels are compared with the frozen Gemini "
            "judge and the independent gpt-oss-120b judge. Agreement uses a 95% "
            "Wilson interval; kappa uses a 10,000-resample bootstrap 95% CI."
        ),
        "",
        "| Scope | n | Human vs Gemini: agreement [Wilson] / kappa [CI] | Human vs gpt-oss-120b: agreement [Wilson] / kappa [CI] |",
        "|---|---:|---:|---:|",
    ]

    def cell(block: dict[str, Any]) -> str:
        return (
            f"{block['observed_agreement']:.4f} "
            f"[{block['agreement_wilson95'][0]:.4f}, {block['agreement_wilson95'][1]:.4f}] / "
            f"{block['cohen_kappa']:.4f} "
            f"[{block['kappa_bootstrap95'][0]:.4f}, {block['kappa_bootstrap95'][1]:.4f}]"
        )

    overall = result["overall"]
    lines.append(
        "| Overall | "
        f"{overall['human_vs_gemini']['n']} | {cell(overall['human_vs_gemini'])} | "
        f"{cell(overall['human_vs_second'])} |"
    )
    for generator, blocks in result["by_generator"].items():
        lines.append(
            f"| {generator} | {blocks['human_vs_gemini']['n']} | "
            f"{cell(blocks['human_vs_gemini'])} | {cell(blocks['human_vs_second'])} |"
        )
    disc = result["disagreement_subset"]
    lines.append(
        f"| Judge-disagreement subset | {disc['human_vs_gemini']['n']} | "
        f"{cell(disc['human_vs_gemini'])} | {cell(disc['human_vs_second'])} |"
    )
    for generator, blocks in result["by_generator_disagreement_subset"].items():
        lines.append(
            f"| Disagreement: {generator} | {blocks['human_vs_gemini']['n']} | "
            f"{cell(blocks['human_vs_gemini'])} | {cell(blocks['human_vs_second'])} |"
        )
    agree = result["agreement_subset"]
    lines.append(
        f"| Judge-agreement subset | {agree['human_vs_gemini']['n']} | "
        f"{cell(agree['human_vs_gemini'])} | {cell(agree['human_vs_second'])} |"
    )
    for generator, blocks in result["by_generator_agreement_subset"].items():
        lines.append(
            f"| Agreement: {generator} | {blocks['human_vs_gemini']['n']} | "
            f"{cell(blocks['human_vs_gemini'])} | {cell(blocks['human_vs_second'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def human_latex(result: dict[str, Any]) -> str:
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Human audit of 40 hard judge cases.}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Scope & n & Human--Gemini $\\kappa$ & Human--gpt-oss $\\kappa$ & Human--gpt-oss agreement \\\\",
        "\\midrule",
    ]
    overall = result["overall"]
    lines.append(
        f"Overall & {overall['human_vs_gemini']['n']} & "
        f"{overall['human_vs_gemini']['cohen_kappa']:.4f} & "
        f"{overall['human_vs_second']['cohen_kappa']:.4f} & "
        f"{overall['human_vs_second']['observed_agreement']:.4f} \\\\"
    )
    for generator, blocks in result["by_generator"].items():
        lines.append(
            f"{generator} & {blocks['human_vs_gemini']['n']} & "
            f"{blocks['human_vs_gemini']['cohen_kappa']:.4f} & "
            f"{blocks['human_vs_second']['cohen_kappa']:.4f} & "
            f"{blocks['human_vs_second']['observed_agreement']:.4f} \\\\"
        )
    disc = result["disagreement_subset"]
    lines.append(
        f"Judge disagreement & {disc['human_vs_gemini']['n']} & "
        f"{disc['human_vs_gemini']['cohen_kappa']:.4f} & "
        f"{disc['human_vs_second']['cohen_kappa']:.4f} & "
        f"{disc['human_vs_second']['observed_agreement']:.4f} \\\\"
    )
    agree = result["agreement_subset"]
    lines.append(
        f"Judge agreement & {agree['human_vs_gemini']['n']} & "
        f"{agree['human_vs_gemini']['cohen_kappa']:.4f} & "
        f"{agree['human_vs_second']['cohen_kappa']:.4f} & "
        f"{agree['human_vs_second']['observed_agreement']:.4f} \\\\"
    )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


def snippet(text: str, needle: str = "", width: int = 700) -> str:
    text = _WS_RE.sub(" ", text or "").strip()
    if not text:
        return ""
    if needle:
        normalized_text = normalize_text(text)
        normalized_needle = normalize_text(needle)
        position = normalized_text.find(normalized_needle)
        if position >= 0:
            ratio = position / max(1, len(normalized_text))
            centre = int(ratio * len(text))
            start = max(0, centre - width // 3)
            end = min(len(text), start + width)
            return ("..." if start else "") + text[start:end] + ("..." if end < len(text) else "")
    return text[:width] + ("..." if len(text) > width else "")


def select_qualitative(
    records: list[dict[str, Any]],
    contexts: dict[str, dict[str, Any]],
    human_rows: list[dict[str, str]],
    key: dict[str, dict[str, Any]],
    second_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_key = {
        (row["item_id"], row["arm"], row["generator_model"]): row for row in records
    }
    second = {str(row["second_judge_key"]): row for row in second_rows}
    human_by_blind = {row["blind_id"]: row for row in human_rows}
    examples: list[dict[str, Any]] = []

    disagreement_candidates: list[dict[str, Any]] = []
    for blind_id, key_row in key.items():
        if key_row["generator_model"] != GEN_QWEN:
            continue
        record = by_key.get(
            (key_row["item_id"], key_row["arm"], key_row["generator_model"])
        )
        if record is None:
            continue
        second_key = f"{record['item_id']}|{record['arm']}|{GEN_QWEN}|{JUDGE_SECOND}"
        second_row = second.get(second_key)
        if second_row is None or second_row.get("correct") == record["correct"]:
            continue
        human = human_by_blind.get(blind_id)
        if human is None:
            continue
        disagreement_candidates.append(
            {
                "record": record,
                "second": second_row,
                "human": human,
                "blind_id": blind_id,
            }
        )
    if disagreement_candidates:
        chosen = max(disagreement_candidates, key=lambda row: len(row["record"]["context"]))
        record = chosen["record"]
        second_row = chosen["second"]
        human = chosen["human"]
        examples.append(
            {
                "category": "Judge disagreement on a Qwen answer",
                "item_id": record["item_id"],
                "arm": record["arm"],
                "generator_model": record["generator_model"],
                "question": record["question"],
                "gold_answer": record["gold_answer"],
                "context_snippet": snippet(record["context"], record["gold_answer"]),
                "model_answer": record["model_answer"],
                "gemini_verdict": record["correct"],
                "gemini_reason": record["judge_reason"],
                "second_verdict": str(second_row.get("correct") or ""),
                "second_reason": str(second_row.get("reason") or ""),
                "human_verdict": human["human_correct"],
                "human_notes": human["human_notes"],
                "gloss": "The two automated judges reached opposite correctness verdicts on the same Qwen answer.",
                "failure_mode": "Judge disagreement is concentrated on partial, list-like, or abstention-adjacent answers, not on a difference in the answer text itself.",
            }
        )

    exp2 = {
        (row["item_id"], row["arm"]): row
        for row in records
        if row["experiment"] == "exp2_m1_m2" and row["generator_model"] == GEN_GEMINI
    }
    cliff_candidates: list[dict[str, Any]] = []
    for (item_id, arm), high in exp2.items():
        if arm != "M1_B1024":
            continue
        low = exp2.get((item_id, "M1_B256"))
        if low is None or high["category"] != "answerable":
            continue
        if high["correct"] == "yes" and low["correct"] in {"no", "partly", "abstained"}:
            cliff_candidates.append((high, low))
    if cliff_candidates:
        high, low = max(
            cliff_candidates,
            key=lambda pair: len(pair[0]["context"]) + len(pair[1]["context"]),
        )
        examples.append(
            {
                "category": "Budget-compression cliff",
                "item_id": high["item_id"],
                "arm": "M1_B1024 -> M1_B256",
                "generator_model": high["generator_model"],
                "question": high["question"],
                "gold_answer": high["gold_answer"],
                "context_snippet": snippet(high["context"], high["gold_answer"]),
                "model_answer": high["model_answer"],
                "compressed_context_snippet": snippet(low["context"], low["gold_answer"]),
                "compressed_model_answer": low["model_answer"],
                "gemini_verdict": high["correct"],
                "gemini_reason": high["judge_reason"],
                "compressed_verdict": low["correct"],
                "compressed_reason": low["judge_reason"],
                "gloss": "The same item is answered correctly at 1024 tokens but fails after the budget is cut to 256 tokens.",
                "failure_mode": "The stricter budget removes or truncates the sentence carrying the gold fact, producing a brittle answer despite a strong retrieval ranking.",
            }
        )

    ignored_candidates: list[dict[str, Any]] = []
    for record in records:
        if record["category"] != "answerable":
            continue
        if record["arm"] not in {"M1_B512", "M2_B512"}:
            continue
        gold = normalize_text(record["gold_answer"])
        context = normalize_text(record["context"])
        if not gold or gold not in context or record["correct"] == "yes":
            continue
        ignored_candidates.append(record)
    if ignored_candidates:
        record = max(ignored_candidates, key=lambda row: len(row["gold_answer"]))
        examples.append(
            {
                "category": "Ignored-context failure at 512 tokens",
                "item_id": record["item_id"],
                "arm": record["arm"],
                "generator_model": record["generator_model"],
                "question": record["question"],
                "gold_answer": record["gold_answer"],
                "context_snippet": snippet(record["context"], record["gold_answer"]),
                "model_answer": record["model_answer"],
                "gemini_verdict": record["correct"],
                "gemini_reason": record["judge_reason"],
                "gloss": "The gold answer remains in the 512-token compressed context, but the generator does not use it correctly.",
                "failure_mode": "This is a grounding failure rather than a retrieval or compression failure: the evidence is present, but the answer is wrong or an unnecessary abstention is produced.",
            }
        )

    retrieval_candidates: list[dict[str, Any]] = []
    exp3 = {
        (row["item_id"], row["arm"]): row
        for row in records
        if row["experiment"] == "exp3_gemini_subset"
        and row["generator_model"] == GEN_GEMINI
    }
    for (item_id, arm), dense in exp3.items():
        if arm != "dense_top5_C1" or dense["category"] != "answerable":
            continue
        m1 = exp3.get((item_id, "M1_B512"))
        m2 = exp3.get((item_id, "M2_B512"))
        if m1 is None or m2 is None:
            continue
        gold = normalize_text(dense["gold_answer"])
        if not gold:
            continue
        if any(gold in normalize_text(row["context"]) for row in (dense, m1, m2)):
            continue
        if any(row["correct"] == "yes" for row in (dense, m1, m2)):
            continue
        retrieval_candidates.append((dense, m1, m2))
    if retrieval_candidates:
        dense, m1, m2 = max(
            retrieval_candidates,
            key=lambda rows: len(rows[0]["gold_answer"]),
        )
        examples.append(
            {
                "category": "Retrieval miss",
                "item_id": dense["item_id"],
                "arm": "dense_top5_C1; M1_B512; M2_B512",
                "generator_model": dense["generator_model"],
                "question": dense["question"],
                "gold_answer": dense["gold_answer"],
                "context_snippet": snippet(dense["context"]),
                "model_answer": dense["model_answer"],
                "compressed_model_answer_m1": m1["model_answer"],
                "compressed_model_answer_m2": m2["model_answer"],
                "gemini_verdict": dense["correct"],
                "gemini_reason": dense["judge_reason"],
                "compressed_verdict_m1": m1["correct"],
                "compressed_verdict_m2": m2["correct"],
                "gloss": "The gold evidence is absent from the retrieved top-5 contexts, so neither the full-context arm nor the compressors can recover it.",
                "failure_mode": "Retrieval failure precedes compression: the answer-bearing passage never reaches the context budget, and all downstream arms inherit the miss.",
            }
        )

    return examples


def qualitative_markdown(examples: list[dict[str, Any]]) -> str:
    lines = ["# Qualitative Bangla error examples", ""]
    for index, example in enumerate(examples, start=1):
        lines.extend(
            [
                f"## {index}. {example['category']}",
                "",
                f"- Item: `{example['item_id']}`",
                f"- Arm: `{example['arm']}`",
                f"- Generator: `{example['generator_model']}`",
                "",
                f"**Question (Bangla).** {example['question']}",
                "",
                f"**Gold answer.** {example['gold_answer']}",
                "",
                f"**Context snippet.** {example['context_snippet']}",
                "",
                f"**Model output.** {example['model_answer']}",
                "",
            ]
        )
        if "compressed_context_snippet" in example:
            lines.extend(
                [
                    f"**Compressed context at 256 tokens.** {example['compressed_context_snippet']}",
                    "",
                    f"**Compressed model output.** {example['compressed_model_answer']}",
                    "",
                ]
            )
        if "compressed_model_answer_m1" in example:
            lines.extend(
                [
                    f"**M1_B512 model output.** {example['compressed_model_answer_m1']}",
                    "",
                    f"**M2_B512 model output.** {example['compressed_model_answer_m2']}",
                    "",
                ]
            )
        lines.extend(
            [
                f"**Gemini judge.** `{example['gemini_verdict']}` — {example['gemini_reason']}",
                "",
            ]
        )
        if "second_verdict" in example:
            lines.extend(
                [
                    f"**gpt-oss-120b judge.** `{example['second_verdict']}` — {example['second_reason']}",
                    "",
                    f"**Human tie-break.** `{example['human_verdict']}` — {example['human_notes']}",
                    "",
                ]
            )
        if "compressed_verdict" in example:
            lines.extend(
                [
                    f"**Gemini judge at 256 tokens.** `{example['compressed_verdict']}` — {example['compressed_reason']}",
                    "",
                ]
            )
        if "compressed_verdict_m1" in example:
            lines.extend(
                [
                    f"**Compressed-arm verdicts.** M1_B512: `{example['compressed_verdict_m1']}`; M2_B512: `{example['compressed_verdict_m2']}`.",
                    "",
                ]
            )
        lines.extend(
            [
                f"**English gloss.** {example['gloss']}",
                "",
                f"**Failure-mode explanation.** {example['failure_mode']}",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> int:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    generations, judges, second_rows, contexts = load_data()
    records = join_records(generations, judges)
    languages = language_map(contexts)

    a = table_a(records)
    b = table_b(records, contexts)
    c = table_c(records, languages)
    d = table_d_cross(records)
    d_second = correct_second_judge_table(second_rows, generations, judges)
    write_second_judge_table(d_second)
    human_rows, key = load_human()
    human = human_tiebreak(human_rows, key, generations, judges, second_rows)
    examples = select_qualitative(
        records, contexts, human_rows, key, second_rows
    )

    write_table(
        "table_a_budget_sweep",
        a["title"],
        a["scope"],
        a["rows"],
        [
            ("family", "Family"),
            ("budget", "Budget"),
            ("n", "n"),
            ("strict", "Strict accuracy"),
            ("lenient", "Lenient accuracy"),
            ("abstained", "Abstention"),
            ("mean_context_tokens", "Mean context tokens"),
            ("mean_prompt_tokens", "Mean prompt tokens"),
        ],
        a,
    )
    write_table(
        "table_b_baseline",
        b["title"],
        b["scope"],
        b["rows"],
        [
            ("group", "Arm"),
            ("n", "n"),
            ("strict", "Strict accuracy"),
            ("lenient", "Lenient accuracy"),
            ("abstained", "Abstention"),
            ("mean_context_tokens", "Mean context tokens"),
            ("mean_prompt_tokens", "Mean prompt tokens"),
        ],
        b,
    )
    write_table(
        "table_c_bangla_subset",
        c["title"],
        c["scope"],
        c["rows"],
        [
            ("subset", "Subset"),
            ("arm", "Arm"),
            ("n", "n"),
            ("strict", "Strict accuracy"),
            ("lenient", "Lenient accuracy"),
            ("abstained", "Abstention"),
            ("mean_prompt_tokens", "Mean prompt tokens"),
        ],
        c,
    )
    cross_rows = [
        {
            "generator_model": row["generator_model"],
            "arm": row["arm"],
            "n": row["n"],
            "strict": row["strict"],
            "lenient": row["lenient"],
            "abstained": row["abstained"],
            "mean_prompt_tokens": row["mean_prompt_tokens"],
        }
        for row in d["answerable"]
    ]
    write_table(
        "table_d_cross_model",
        d["title"],
        d["scope"],
        cross_rows,
        [
            ("generator_model", "Generator"),
            ("arm", "Arm"),
            ("n", "n"),
            ("strict", "Strict accuracy"),
            ("lenient", "Lenient accuracy"),
            ("abstained", "Abstention"),
            ("mean_prompt_tokens", "Mean prompt tokens"),
        ],
        d,
    )
    write_json(TABLE_DIR / "table_d_human_tiebreak.json", human)
    (TABLE_DIR / "table_d_human_tiebreak.md").write_text(
        human_markdown(human), encoding="utf-8"
    )
    (TABLE_DIR / "table_d_human_tiebreak.tex").write_text(
        human_latex(human), encoding="utf-8"
    )
    (OUT / "qualitative_examples.md").write_text(
        qualitative_markdown(examples), encoding="utf-8"
    )
    analysis = {
        "generated_at_utc": utc_now(),
        "source_checkpoints": {
            "generations": str(CKPT / "generations.jsonl"),
            "judges": str(CKPT / "judges.jsonl"),
            "judges_second": str(CKPT / "judges_second.jsonl"),
        },
        "counts": {
            "generations": len(generations),
            "judges": len(judges),
            "joined_records": len(records),
            "second_judge_rows": len(second_rows),
        },
        "table_a_budget_sweep": a,
        "table_b_baseline": b,
        "table_c_bangla_subset": c,
        "table_d_cross_model": d,
        "table_d_second_judge": d_second,
        "human_tiebreak": human,
        "qualitative_examples": examples,
    }
    write_json(OUT / "final_revision_analysis.json", analysis)

    print(human_markdown(human))
    print("Wrote:")
    for name in (
        "table_a_budget_sweep",
        "table_b_baseline",
        "table_c_bangla_subset",
        "table_d_cross_model",
        "table_d_second_judge",
        "table_d_human_tiebreak",
    ):
        for suffix in ("json", "md", "tex"):
            print(f"  results/mdpi_revision/tables/{name}.{suffix}")
    print("  results/mdpi_revision/qualitative_examples.md")
    print("  results/mdpi_revision/final_revision_analysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
