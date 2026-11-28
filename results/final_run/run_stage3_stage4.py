from __future__ import annotations

import csv
import hashlib
import itertools
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bangla-rag" / "src"))

from phase5_eval import normalize_answer, sentinel_for

CONFIG_PATH = ROOT / "results/final_plan/final_run_config.json"
MANIFEST_PATH = ROOT / "results/final_plan/freeze_manifest.json"
GEN_PATHS = (
    ROOT / "results/final_run/stage0_generations.jsonl",
    ROOT / "results/final_run/stage1_generations.jsonl",
)
JUDGE_PATHS = (
    ROOT / "results/final_run/stage0_judgments.jsonl",
    ROOT / "results/final_run/stage1_judgments.jsonl",
)
DATASET_PATH = ROOT / "bangla-rag/data/custom_final_v3.csv"
EXTRA_PROTECTED_HASHES = {
    "bangla-rag/results/phase5_v3/cache.sqlite": "13f6cda0fe32c89106b9b7abaccdd043e785d04a94c8662bfe2f96002a83c97d",
    "results/judge_validation/model_judge_v1/judge_cache.sqlite": "5c8eb5bd7de90df9314818e8e301db5bd0e0c265ada76ac4151ccd005d08e32a",
}
OUT_DIR = ROOT / "results/final_run"
STAGE3_JSON_PATH = OUT_DIR / "stage3_report.json"
STAGE3_MD_PATH = OUT_DIR / "stage3_report.md"
STAGE4_BLIND_PATH = OUT_DIR / "stage4_spotcheck_blind.csv"
STAGE4_KEY_PATH = OUT_DIR / "stage4_spotcheck_key.json"

BOOTSTRAP_SEED = 20261124
BOOTSTRAP_REPLICATES = 10000
CI_LOW = 2.5
CI_HIGH = 97.5
Z_95 = 1.959963984540054
INPUT_USD_PER_M = 0.25
OUTPUT_USD_PER_M = 1.50

SUBSETS = {
    "all_275": {"label": "All 275", "eligible": lambda record: True},
    "human_reviewed": {
        "label": "Human-reviewed only",
        "eligible": lambda record: record["human_reviewed"],
    },
}

PROPORTION_METRICS = {
    "judge_validated_accuracy": {
        "label": "Judge-validated accuracy",
        "eligible": lambda record: True,
        "value": lambda record: float(record["judge_success"]),
    },
    "exact_match_accuracy": {
        "label": "Exact-match accuracy",
        "eligible": lambda record: True,
        "value": lambda record: float(record["exact_match"]),
    },
    "answer_evidence_recall": {
        "label": "Answer-evidence recall",
        "eligible": lambda record: record["answerable"],
        "value": lambda record: float(record["evidence_recall"]),
    },
    "abstention_answerable": {
        "label": "Abstention rate: answerable",
        "eligible": lambda record: record["answerable"],
        "value": lambda record: float(record["abstained"]),
    },
    "abstention_unanswerable_all": {
        "label": "Abstention rate: unanswerable all",
        "eligible": lambda record: not record["answerable"],
        "value": lambda record: float(record["abstained"]),
    },
    "abstention_removed_evidence": {
        "label": "Abstention rate: removed-evidence",
        "eligible": lambda record: not record["answerable"] and record["unanswerable_kind"] == "removed_evidence",
        "value": lambda record: float(record["abstained"]),
    },
    "abstention_hand_written": {
        "label": "Abstention rate: hand-written unanswerable",
        "eligible": lambda record: not record["answerable"] and record["unanswerable_kind"] == "naturally_unanswerable",
        "value": lambda record: float(record["abstained"]),
    },
}

CONTINUOUS_METRICS = {
    "avg_prompt_tokens": {
        "label": "Avg prompt tokens",
        "eligible": lambda record: True,
        "value": lambda record: float(record["prompt_tokens"]),
    },
    "avg_output_tokens": {
        "label": "Avg output tokens",
        "eligible": lambda record: True,
        "value": lambda record: float(record["output_tokens"]),
    },
    "conservative_cost_usd": {
        "label": "Conservative generation cost (USD/item)",
        "eligible": lambda record: True,
        "value": lambda record: float(record["cost_usd"]),
    },
}

DEFINITIONS = {
    "subsets": {
        "all_275": "All 275 test items (25 Stage 0 canary + 250 Stage 1 items)",
        "human_reviewed": "Frozen custom_final_v3.csv review_status == human_reviewed (150 items)",
    },
    "judge_validated_accuracy": "answerable: judge_correct == yes; unanswerable: judge_correct == abstained",
    "exact_match_accuracy": "answerable: normalized model text exactly equals normalized gold answer; unanswerable: exact abstention sentinel",
    "answer_evidence_recall": "answerable only: normalized gold answer is an exact substring of the frozen context_sent",
    "abstention": "normalized model text exactly equals sentinel_for(arm): DONT_KNOW for C0, INSUFFICIENT_EVIDENCE otherwise",
    "unanswerable_splits": "removed_evidence: removed_evidence_ids present; hand-written: naturally_unanswerable",
    "tokens_and_cost": "generation usage from frozen JSONL; output_tokens includes thinking_tokens; conservative cost uses $0.25/M input and $1.50/M output+thinking, with cached rows charged $0",
    "bootstrap": "item-cluster bootstrap, 10,000 replicates, seed 20261124, percentile 95% CI; paired comparisons resample the same item clusters for both arms",
    "wilson": "Wilson score 95% interval for binomial proportions",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_hashes() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_hashes = dict(manifest["paths"])
    expected_hashes.update(EXTRA_PROTECTED_HASHES)
    mismatches = []
    for rel_path, expected in expected_hashes.items():
        path = ROOT / rel_path
        actual = sha256_file(path) if path.exists() else "MISSING"
        if actual != expected:
            mismatches.append({"path": rel_path, "expected": expected, "actual": actual})
    if mismatches:
        raise SystemExit(json.dumps({"stop": "protected_hash_mismatch", "mismatches": mismatches}, indent=2))
    return len(expected_hashes)


def load_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_dataset(test_ids: set[str]) -> dict[str, dict[str, str]]:
    with DATASET_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = {row["source_record_id"]: row for row in csv.DictReader(handle)}
    missing = sorted(test_ids - set(rows))
    if missing:
        raise SystemExit(json.dumps({"stop": "missing_dataset_rows", "items": missing[:10]}, indent=2))
    return rows


def context_contains_gold(context: str, gold_answer: str) -> bool:
    context_norm = normalize_answer(context)
    gold_norm = normalize_answer(gold_answer)
    return bool(context_norm and gold_norm and gold_norm in context_norm)


def is_abstention(answer: str, arm_id: str) -> bool:
    return normalize_answer(answer) == normalize_answer(sentinel_for(arm_id))


def row_cost(row: dict[str, Any]) -> float:
    if row.get("cached"):
        return 0.0
    usage = row.get("usage") or {}
    input_tokens = int(usage.get("input_tokens", 0) or 0)
    output_tokens = int(usage.get("output_tokens", 0) or 0) + int(usage.get("thinking_tokens", 0) or 0)
    return input_tokens / 1e6 * INPUT_USD_PER_M + output_tokens / 1e6 * OUTPUT_USD_PER_M


def load_records(config: dict[str, Any]) -> dict[str, Any]:
    active_arms = [arm["arm_id"] for arm in config["arms"]]
    split_path = ROOT / config["split"]["path"]
    test_ids = set(json.loads(split_path.read_text(encoding="utf-8")))
    dataset = load_dataset(test_ids)

    generation_rows = [row for path in GEN_PATHS for row in read_jsonl(path) if row.get("arm_id") in active_arms]
    judge_rows = [row for path in JUDGE_PATHS for row in read_jsonl(path) if row.get("arm_id") in active_arms]
    expected_keys = {(arm, item_id) for arm in active_arms for item_id in test_ids}
    generation_keys = [(row["arm_id"], row["item_id"]) for row in generation_rows]
    judge_keys = [(row["arm_id"], row["item_id"]) for row in judge_rows]

    checks = {
        "expected_keys": len(expected_keys),
        "generation_rows": len(generation_rows),
        "judge_rows": len(judge_rows),
        "generation_unique_keys": len(set(generation_keys)),
        "judge_unique_keys": len(set(judge_keys)),
        "generation_missing": len(expected_keys - set(generation_keys)),
        "generation_extra": len(set(generation_keys) - expected_keys),
        "judge_missing": len(expected_keys - set(judge_keys)),
        "judge_extra": len(set(judge_keys) - expected_keys),
        "generation_judge_key_mismatch": len(set(generation_keys) ^ set(judge_keys)),
        "judge_parse_ok": sum(1 for row in judge_rows if row.get("parse_ok")),
        "judge_prompt_hash_ok": sum(
            1 for row in judge_rows if row.get("judge_prompt_sha256") == config["judge"]["prompt_sha256"]
        ),
        "stage0_nonactive_archived_rows": sum(
            1
            for row in read_jsonl(GEN_PATHS[0])
            if row.get("arm_id") not in active_arms
        ),
    }
    if checks["generation_unique_keys"] != checks["generation_rows"] or checks["judge_unique_keys"] != checks["judge_rows"]:
        raise SystemExit(json.dumps({"stop": "duplicate_active_rows", "checks": checks}, indent=2))
    if any(
        checks[key]
        for key in ("generation_missing", "generation_extra", "judge_missing", "judge_extra", "generation_judge_key_mismatch")
    ):
        raise SystemExit(json.dumps({"stop": "active_key_mismatch", "checks": checks}, indent=2))
    if checks["judge_parse_ok"] != len(judge_rows) or checks["judge_prompt_hash_ok"] != len(judge_rows):
        raise SystemExit(json.dumps({"stop": "judge_validation_failed", "checks": checks}, indent=2))

    generation_by_key = {(row["arm_id"], row["item_id"]): row for row in generation_rows}
    judge_by_key = {(row["arm_id"], row["item_id"]): row for row in judge_rows}

    records = []
    for arm_id in active_arms:
        for item_id in sorted(test_ids):
            generation = generation_by_key[(arm_id, item_id)]
            judge = judge_by_key[(arm_id, item_id)]
            metadata = dataset[item_id]
            category = metadata["category"]
            if generation["category"] != category or judge["category"] != category:
                raise SystemExit(
                    json.dumps(
                        {"stop": "category_mismatch", "arm_id": arm_id, "item_id": item_id},
                        indent=2,
                    )
                )
            answerable = category == "answerable"
            answer = generation.get("text", "")
            gold_answer = generation.get("gold_answer", "") or metadata.get("answer", "")
            abstained = is_abstention(answer, arm_id)
            if answerable:
                exact_match = bool(normalize_answer(answer)) and normalize_answer(answer) == normalize_answer(gold_answer)
                evidence_recall = context_contains_gold(generation.get("context_sent", ""), gold_answer)
            else:
                exact_match = abstained
                evidence_recall = False
            judge_success = judge.get("correct") == "yes" if answerable else judge.get("correct") == "abstained"
            usage = generation.get("usage") or {}
            records.append(
                {
                    "arm_id": arm_id,
                    "item_id": item_id,
                    "qualified_row_id": f"{arm_id}:{item_id}",
                    "row_id": item_id,
                    "config": arm_id,
                    "category": category,
                    "unanswerable_kind": "removed_evidence" if metadata.get("removed_evidence_ids") else "naturally_unanswerable",
                    "human_reviewed": metadata.get("review_status") == "human_reviewed",
                    "answerable": answerable,
                    "question": generation.get("question", "") or metadata.get("question", ""),
                    "gold_answer": gold_answer,
                    "context_sent": generation.get("context_sent", ""),
                    "text": answer,
                    "judge_correct": judge.get("correct", ""),
                    "judge_supported": judge.get("supported", ""),
                    "judge_abstain_appropriate": judge.get("abstain_appropriate", ""),
                    "judge_reason": judge.get("reason", ""),
                    "abstained": abstained,
                    "judge_success": judge_success,
                    "exact_match": exact_match,
                    "evidence_recall": evidence_recall,
                    "prompt_tokens": int(usage.get("input_tokens", 0) or 0),
                    "output_tokens": int(usage.get("output_tokens", 0) or 0) + int(usage.get("thinking_tokens", 0) or 0),
                    "cost_usd": row_cost(generation),
                }
            )

    return {
        "active_arms": active_arms,
        "test_ids": sorted(test_ids),
        "records": records,
        "checks": checks,
        "input_sha256": {
            str(path.relative_to(ROOT)): sha256_file(path)
            for path in (*GEN_PATHS, *JUDGE_PATHS, DATASET_PATH, split_path)
        },
    }


def wilson_interval(successes: int, total: int) -> tuple[float, float] | None:
    if total == 0:
        return None
    p = successes / total
    z2 = Z_95 * Z_95
    denominator = 1 + z2 / total
    center = (p + z2 / (2 * total)) / denominator
    half = Z_95 * ((p * (1 - p) / total + z2 / (4 * total * total)) ** 0.5) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(values, [CI_LOW, CI_HIGH])
    return float(low), float(high)


def metric_analysis(
    records_subset: list[dict[str, Any]],
    active_arms: list[str],
    metric_spec: dict[str, Any],
    is_proportion: bool,
) -> dict[str, Any]:
    eligible = [record for record in records_subset if metric_spec["eligible"](record)]
    item_ids = sorted(set(record["item_id"] for record in eligible))
    by_arm_item = {(record["arm_id"], record["item_id"]): record for record in eligible}

    values_by_arm = {
        arm: np.array(
            [float(metric_spec["value"](by_arm_item[(arm, item_id)])) for item_id in item_ids],
            dtype=float,
        )
        for arm in active_arms
    }
    estimates = {arm: float(values.mean()) for arm, values in values_by_arm.items()}

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample_size = len(item_ids)
    indices = rng.integers(0, sample_size, size=(BOOTSTRAP_REPLICATES, sample_size))
    boot_means = {arm: values[indices].mean(axis=1) for arm, values in values_by_arm.items()}

    arm_results = {}
    for arm in active_arms:
        successes = int(round(estimates[arm] * sample_size)) if is_proportion else None
        arm_results[arm] = {
            "n": sample_size,
            "estimate": estimates[arm],
            "wilson95": wilson_interval(successes, sample_size) if is_proportion else None,
            "bootstrap95": percentile_interval(boot_means[arm]),
        }

    comparisons = {}
    for left, right in itertools.combinations(active_arms, 2):
        differences = boot_means[left] - boot_means[right]
        low, high = percentile_interval(differences)
        comparisons[f"{left}_minus_{right}"] = {
            "left": left,
            "right": right,
            "delta": estimates[left] - estimates[right],
            "bootstrap95": [low, high],
            "significant": not (low <= 0 <= high),
        }

    return {
        "n_items": sample_size,
        "arms": arm_results,
        "comparisons": comparisons,
    }


def build_stage3_report(loaded: dict[str, Any], hashes_before: int, hashes_after: int) -> dict[str, Any]:
    records = loaded["records"]
    active_arms = loaded["active_arms"]
    results: dict[str, Any] = {}
    for subset_name, subset_spec in SUBSETS.items():
        subset_records = [record for record in records if subset_spec["eligible"](record)]
        subset_result = {
            "label": subset_spec["label"],
            "n_items": len(set(record["item_id"] for record in subset_records)),
            "proportions": {},
            "continuous": {},
        }
        for metric_name, metric_spec in PROPORTION_METRICS.items():
            subset_result["proportions"][metric_name] = metric_analysis(
                subset_records, active_arms, metric_spec, True
            )
        for metric_name, metric_spec in CONTINUOUS_METRICS.items():
            subset_result["continuous"][metric_name] = metric_analysis(
                subset_records, active_arms, metric_spec, False
            )
        results[subset_name] = subset_result

    return {
        "status": "stage3_complete_pending_stage4_human_labels",
        "offline": True,
        "api_calls_made": 0,
        "active_arms": active_arms,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "definitions": DEFINITIONS,
        "checks": loaded["checks"],
        "hashes": {
            "protected_paths_verified_before": hashes_before,
            "protected_paths_verified_after": hashes_after,
        },
        "input_sha256": loaded["input_sha256"],
        "results": results,
    }


def format_ci(interval: tuple[float, float] | list[float] | None, precision: int = 4) -> str:
    if interval is None:
        return "n/a"
    return f"[{interval[0]:.{precision}f}, {interval[1]:.{precision}f}]"


def build_stage3_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Stage 3 final scoring",
        "",
        "- status: `stage3_complete_pending_stage4_human_labels`",
        "- offline: `true`; api_calls_made: `0`",
        f"- protected hashes: `{report['hashes']['protected_paths_verified_before']}` verified before and after",
        f"- bootstrap: `{report['bootstrap_replicates']}` item-cluster replicates, seed `{report['bootstrap_seed']}`",
        "",
        "## Metric definitions",
        "",
    ]
    for key, value in DEFINITIONS.items():
        if isinstance(value, dict):
            lines.append(f"- {key}:")
            for subkey, subvalue in value.items():
                lines.append(f"  - {subkey}: {subvalue}")
        else:
            lines.append(f"- {key}: {value}")

    lines.extend(["", "## Per-arm metrics", ""])
    for subset_name, subset in report["results"].items():
        lines.append(f"### {subset['label']} (n={subset['n_items']})")
        lines.append("")
        lines.append("| metric | n | arm | estimate | Wilson 95% CI | bootstrap 95% CI |")
        lines.append("|---|---:|---|---:|---|---|")
        for metric_name, metric in subset["proportions"].items():
            label = PROPORTION_METRICS[metric_name]["label"]
            for arm in report["active_arms"]:
                result = metric["arms"][arm]
                lines.append(
                    f"| {label} | {result['n']} | {arm} | {result['estimate']:.4f} | "
                    f"{format_ci(result['wilson95'])} | {format_ci(result['bootstrap95'])} |"
                )
        for metric_name, metric in subset["continuous"].items():
            label = CONTINUOUS_METRICS[metric_name]["label"]
            precision = 6 if "cost" in metric_name else 2
            for arm in report["active_arms"]:
                result = metric["arms"][arm]
                lines.append(
                    f"| {label} | {result['n']} | {arm} | {result['estimate']:.{precision}f} | "
                    f"n/a | {format_ci(result['bootstrap95'], precision)} |"
                )
        lines.append("")

    lines.extend(["## Paired item-cluster bootstrap comparisons", ""])
    for subset_name, subset in report["results"].items():
        lines.append(f"### {subset['label']} (n={subset['n_items']})")
        lines.append("")
        lines.append("| metric | comparison | delta | bootstrap 95% CI | significant |")
        lines.append("|---|---|---:|---|---|")
        for group_name in ("proportions", "continuous"):
            metric_definitions = PROPORTION_METRICS if group_name == "proportions" else CONTINUOUS_METRICS
            for metric_name, metric in subset[group_name].items():
                label = metric_definitions[metric_name]["label"]
                precision = 6 if metric_name == "conservative_cost_usd" else 4
                for comparison_name, comparison in metric["comparisons"].items():
                    lines.append(
                        f"| {label} | {comparison_name} | {comparison['delta']:.{precision}f} | "
                        f"{format_ci(comparison['bootstrap95'], precision)} | "
                        f"{'YES' if comparison['significant'] else 'NOT'} |"
                    )
        lines.append("")

    lines.extend(["## Data checks", ""])
    for key, value in report["checks"].items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    return "\n".join(lines)


def build_spot_check(records: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    spot = config["spot_check"]
    strata = spot["strata"]
    pools = {name: [] for name in strata}
    for record in records:
        if record["arm_id"] == "C0":
            pools["C0"].append(record)
        elif record["abstained"]:
            pools["non_C0_abstentions"].append(record)
        elif record["judge_supported"] == "yes":
            pools["non_C0_judge_supported_answered"].append(record)
        else:
            pools["non_C0_answered_not_judge_supported"].append(record)

    for name in pools:
        pools[name].sort(key=lambda record: record["qualified_row_id"])

    rng = random.Random(spot["seed"])
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    substitutions: list[dict[str, Any]] = []

    def take(records: list[dict[str, Any]], count: int, target_stratum: str, actual_pool: str) -> None:
        for record in rng.sample(records, count):
            used.add(record["qualified_row_id"])
            selected_record = dict(record)
            selected_record["stratum"] = target_stratum
            selected_record["actual_pool"] = actual_pool
            selected.append(selected_record)

    for name, target in strata.items():
        available = [record for record in pools[name] if record["qualified_row_id"] not in used]
        picked = min(target, len(available))
        take(available, picked, name, name)
        deficit = target - picked
        if deficit:
            substitutions.append({"target_stratum": name, "missing": deficit, "donors": []})
            non_c0_donors = [donor for donor in strata if donor != name and donor != "C0"]
            donor_order = non_c0_donors if name != "C0" else list(strata)
            donor_order = [donor for donor in donor_order if donor != name]
            if name != "C0":
                donor_order.append("C0")
            for donor_name in donor_order:
                if deficit == 0:
                    break
                donor_available = [
                    record for record in pools[donor_name] if record["qualified_row_id"] not in used
                ]
                donor_count = min(deficit, len(donor_available))
                if donor_count:
                    take(donor_available, donor_count, name, donor_name)
                    substitutions[-1]["donors"].append({"actual_pool": donor_name, "count": donor_count})
                    deficit -= donor_count

    if len(selected) != spot["n"]:
        raise SystemExit(
            json.dumps({"stop": "spot_check_wrong_size", "selected": len(selected), "expected": spot["n"]}, indent=2)
        )

    rng.shuffle(selected)
    for index, record in enumerate(selected, 1):
        record["sample_id"] = f"SC-{index:04d}"

    blind_columns = list(spot["blind_columns"])
    hidden_key_columns = list(spot["hidden_key_columns"])
    forbidden_blind_fields = {"config", "arm_id", "judge_correct", "judge_supported", "judge_abstain_appropriate", "judge_reason", "stratum"}
    if forbidden_blind_fields & set(blind_columns):
        raise SystemExit(json.dumps({"stop": "blind_columns_leak_hidden_fields", "fields": sorted(forbidden_blind_fields & set(blind_columns))}, indent=2))

    blind_rows = []
    key_rows = []
    blind_values = {
        "human_correct": "",
        "human_supported": "",
        "human_abstain_appropriate": "",
        "human_reason": "",
        "human_note": "",
    }
    for record in selected:
        row = {
            "sample_id": record["sample_id"],
            "question": record["question"],
            "gold_answer": record["gold_answer"],
            "context_sent": record["context_sent"],
            "model_answer": record["text"],
            "category": record["category"],
        }
        row.update(blind_values)
        blind_rows.append({field: row.get(field, "") for field in blind_columns})
        key_row = {
            "sample_id": record["sample_id"],
            "row_id": record["row_id"],
            "qualified_row_id": record["qualified_row_id"],
            "item_id": record["item_id"],
            "config": record["config"],
            "arm_id": record["arm_id"],
            "judge_correct": record["judge_correct"],
            "judge_supported": record["judge_supported"],
            "judge_abstain_appropriate": record["judge_abstain_appropriate"],
            "judge_reason": record["judge_reason"],
        }
        key_rows.append(
            {field: key_row.get(field, "") for field in hidden_key_columns}
            | {"stratum": record["stratum"], "actual_pool": record["actual_pool"]}
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with STAGE4_BLIND_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=blind_columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(blind_rows)

    key_payload = {
        "status": "final_run_pending_human_labels",
        "seed": spot["seed"],
        "n": spot["n"],
        "strata_targets": strata,
        "strata_selected": dict(Counter(record["stratum"] for record in selected)),
        "actual_pool_counts": dict(Counter(record["actual_pool"] for record in selected)),
        "substitutions": substitutions,
        "arm_counts": dict(Counter(record["arm_id"] for record in selected)),
        "category_counts": dict(Counter(record["category"] for record in selected)),
        "pool_counts": {name: len(records) for name, records in pools.items()},
        "blind_path": str(STAGE4_BLIND_PATH.relative_to(ROOT)),
        "blind_columns": blind_columns,
        "hidden_key_columns": hidden_key_columns,
        "rows": key_rows,
    }
    STAGE4_KEY_PATH.write_text(json.dumps(key_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with STAGE4_BLIND_PATH.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        written_rows = list(reader)
        written_fields = reader.fieldnames or []
    if written_fields != blind_columns or len(written_rows) != spot["n"]:
        raise SystemExit(json.dumps({"stop": "stage4_blind_verification_failed", "fields": written_fields, "rows": len(written_rows)}, indent=2))
    for row in written_rows:
        if forbidden_blind_fields & set(row):
            raise SystemExit(json.dumps({"stop": "stage4_blind_leak", "row": row["sample_id"]}, indent=2))

    return key_payload


def main() -> int:
    hashes_before = verify_hashes()
    config = load_config()
    loaded = load_records(config)
    stage3_report = build_stage3_report(loaded, hashes_before, hashes_before)
    stage3_markdown = build_stage3_markdown(stage3_report)
    stage4_key = build_spot_check(loaded["records"], config)
    hashes_after = verify_hashes()
    stage3_report["hashes"]["protected_paths_verified_after"] = hashes_after
    stage3_markdown = build_stage3_markdown(stage3_report)

    STAGE3_JSON_PATH.write_text(json.dumps(stage3_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    STAGE3_MD_PATH.write_text(stage3_markdown, encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "stage3_and_stage4_complete_pending_human_labels",
                "offline": True,
                "api_calls_made": 0,
                "protected_hashes_before": hashes_before,
                "protected_hashes_after": hashes_after,
                "stage3_report_json": str(STAGE3_JSON_PATH.relative_to(ROOT)),
                "stage3_report_md": str(STAGE3_MD_PATH.relative_to(ROOT)),
                "stage4_blind_csv": str(STAGE4_BLIND_PATH.relative_to(ROOT)),
                "stage4_key_json": str(STAGE4_KEY_PATH.relative_to(ROOT)),
                "stage4_rows": stage4_key["n"],
                "stage4_strata": stage4_key["strata_selected"],
                "stage4_arms": stage4_key["arm_counts"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
