"""Score the expanded double-coded human audit."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finalize_revision as fr

ROOT = Path(__file__).resolve().parents[2]
HUMAN_DIR = ROOT / "results" / "human_review"
DEFAULT_ANNOTATIONS = HUMAN_DIR / "expanded_double_coded_audit.csv"
DEFAULT_KEY = HUMAN_DIR / "expanded_double_coded_audit_key.json"
DEFAULT_OUTPUT = HUMAN_DIR / "expanded_double_coded_audit_scored.json"

CORRECT_LABELS = ("yes", "partly", "no", "abstained")
SUPPORTED_LABELS = ("yes", "partly", "no", "n/a")
POSITIVE_LABELS = {"yes", "partly"}
UNSUPPORTED_LABELS = {"no", "partly"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def normalize_correctness(raw: Any) -> str | None:
    value = str(raw or "").strip().lower()
    if value in {"", "nan"}:
        return None
    if value in {"yes", "y", "1"}:
        return "yes"
    if value in {"partly", "partial", "partially", "p"}:
        return "partly"
    if value in {"no", "n", "0"}:
        return "no"
    if value in {"abstained", "abstain", "abstention", "a"}:
        return "abstained"
    raise ValueError(f"invalid correctness label: {raw!r}")


def normalize_supported(raw: Any) -> str | None:
    value = str(raw or "").strip().lower()
    if value in {"", "nan"}:
        return None
    if value in {"yes", "y", "1"}:
        return "yes"
    if value in {"partly", "partial", "partially", "p"}:
        return "partly"
    if value in {"no", "n", "0"}:
        return "no"
    if value in {"n/a", "na", "n.a.", "n.a", "not applicable"}:
        return "n/a"
    if value in {"abstained", "abstain", "abstention"}:
        return "n/a"
    raise ValueError(f"invalid supported label: {raw!r}")


def load_key(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    payload = read_json(path)
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError(f"key has no rows list: {display_path(path)}")
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        audit_id = str(row.get("audit_id") or "").strip()
        if not audit_id:
            raise ValueError("key row without audit_id")
        if audit_id in by_id:
            raise ValueError(f"duplicate key audit_id: {audit_id}")
        by_id[audit_id] = row
    return payload, by_id


def load_annotations(path: Path) -> list[dict[str, Any]]:
    required = {
        "audit_id",
        "correctness_annotator_1",
        "supported_annotator_1",
        "correctness_annotator_2",
        "supported_annotator_2",
    }
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"annotations CSV has no header: {display_path(path)}")
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(
                "annotations CSV missing columns: " + ", ".join(sorted(missing))
            )
        rows = list(reader)
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in rows:
        audit_id = str(raw.get("audit_id") or "").strip()
        if not audit_id:
            raise ValueError("annotation row without audit_id")
        if audit_id in seen:
            raise ValueError(f"duplicate annotation audit_id: {audit_id}")
        seen.add(audit_id)
        item = dict(raw)
        item["audit_id"] = audit_id
        item["_correctness_1"] = normalize_correctness(
            raw.get("correctness_annotator_1")
        )
        item["_supported_1"] = normalize_supported(raw.get("supported_annotator_1"))
        item["_correctness_2"] = normalize_correctness(
            raw.get("correctness_annotator_2")
        )
        item["_supported_2"] = normalize_supported(raw.get("supported_annotator_2"))
        result.append(item)
    return result


def clopper_pearson(
    successes: int, total: int, alpha: float = 0.05
) -> tuple[float | None, float | None]:
    if total <= 0:
        return None, None
    low = (
        0.0
        if successes == 0
        else float(beta.ppf(alpha / 2.0, successes, total - successes + 1))
    )
    high = (
        1.0
        if successes == total
        else float(beta.ppf(1.0 - alpha / 2.0, successes + 1, total - successes))
    )
    return low, high


def cp_block(successes: int, total: int) -> dict[str, Any]:
    if total <= 0:
        return {"n": 0, "successes": 0, "rate": None, "cp95": None}
    low, high = clopper_pearson(successes, total)
    return {
        "n": total,
        "successes": successes,
        "rate": round(successes / total, 6),
        "cp95": [round(low, 6), round(high, 6)],
    }


def pair_values(
    rows: list[dict[str, Any]],
    left_key: str,
    right_key: str,
    allowed: set[str] | None = None,
) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for row in rows:
        left = row[left_key]
        right = row[right_key]
        if left is None or right is None:
            continue
        if allowed is not None and (left not in allowed or right not in allowed):
            continue
        pairs.append((left, right))
    return pairs


def iaa_block(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    if not pairs:
        return {
            "n": 0,
            "agrees": 0,
            "observed_agreement": None,
            "agreement_wilson95": None,
            "cohen_kappa": None,
            "kappa_bootstrap95": None,
        }
    left = [pair[0] for pair in pairs]
    right = [pair[1] for pair in pairs]
    return fr.agreement_block(left, right)


def accuracy_block(
    rows: list[dict[str, Any]],
    predicate: Callable[[dict[str, Any]], bool],
    metric: str,
) -> dict[str, Any]:
    total = len(rows)
    if total <= 0:
        return {
            "metric": metric,
            "n": 0,
            "agrees": 0,
            "accuracy": None,
            "wilson95": None,
        }
    agrees = sum(1 for row in rows if predicate(row))
    low, high = fr.wilson(agrees, total)
    return {
        "metric": metric,
        "n": total,
        "agrees": agrees,
        "accuracy": round(agrees / total, 6),
        "wilson95": [round(low, 6), round(high, 6)],
    }


def metric_bundle(rows: list[dict[str, Any]]) -> dict[str, Any]:
    correctness_rows = [
        row
        for row in rows
        if row["consensus_correct"] in CORRECT_LABELS
        and row["judge_correct"] in CORRECT_LABELS
    ]
    supported_rows = [
        row
        for row in rows
        if row["consensus_supported"] in {"yes", "partly", "no"}
        and row["judge_supported"] in {"yes", "partly", "no"}
    ]
    return {
        "n_correctness": len(correctness_rows),
        "n_supported": len(supported_rows),
        "correctness_exact": accuracy_block(
            correctness_rows,
            lambda row: row["judge_correct"] == row["consensus_correct"],
            "judge_correctness_exact",
        ),
        "correctness_strict_binary": accuracy_block(
            correctness_rows,
            lambda row: (row["judge_correct"] == "yes")
            == (row["consensus_correct"] == "yes"),
            "judge_correctness_strict_binary",
        ),
        "correctness_lenient_binary": accuracy_block(
            correctness_rows,
            lambda row: (row["judge_correct"] in POSITIVE_LABELS)
            == (row["consensus_correct"] in POSITIVE_LABELS),
            "judge_correctness_lenient_binary",
        ),
        "supported_exact": accuracy_block(
            supported_rows,
            lambda row: row["judge_supported"] == row["consensus_supported"],
            "judge_supported_exact",
        ),
        "supported_binary": accuracy_block(
            supported_rows,
            lambda row: (row["judge_supported"] in POSITIVE_LABELS)
            == (row["consensus_supported"] in POSITIVE_LABELS),
            "judge_supported_binary",
        ),
    }


def judge_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = metric_bundle(rows)
    result["by_pool"] = {
        pool: metric_bundle([row for row in rows if row["pool"] == pool])
        for pool in sorted({row["pool"] for row in rows})
    }
    result["by_generator"] = {
        generator: metric_bundle(
            [row for row in rows if row["generator_model"] == generator]
        )
        for generator in sorted({row["generator_model"] for row in rows})
    }
    result["by_selection_stratum"] = {
        stratum: metric_bundle(
            [row for row in rows if row["selection_stratum"] == stratum]
        )
        for stratum in sorted({row["selection_stratum"] for row in rows})
    }
    return result


def unsupported_for_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [
        row
        for row in rows
        if row["context_state"] == "WITH CONTEXT"
        and row["consensus_correct"] in {"yes", "partly", "no"}
        and row["consensus_supported"] in {"yes", "partly", "no"}
        and row["judge_supported"] in {"yes", "partly", "no"}
    ]
    human_unsupported = [
        row for row in eligible if row["consensus_supported"] in UNSUPPORTED_LABELS
    ]
    human_supported = [
        row for row in eligible if row["consensus_supported"] == "yes"
    ]
    flagged = [
        row
        for row in human_unsupported
        if row["judge_supported"] in UNSUPPORTED_LABELS
    ]
    not_flagged = [
        row
        for row in human_unsupported
        if row["judge_supported"] == "yes"
    ]
    true_negative = [
        row for row in human_supported if row["judge_supported"] == "yes"
    ]
    false_positive = [
        row
        for row in human_supported
        if row["judge_supported"] in UNSUPPORTED_LABELS
    ]
    judge_flagged = [
        row for row in eligible if row["judge_supported"] in UNSUPPORTED_LABELS
    ]
    judge_not_flagged = [
        row for row in eligible if row["judge_supported"] == "yes"
    ]
    flagged_unsupported = [
        row
        for row in judge_flagged
        if row["consensus_supported"] in UNSUPPORTED_LABELS
    ]
    not_flagged_supported = [
        row for row in judge_not_flagged if row["consensus_supported"] == "yes"
    ]
    return {
        "eligible_n": len(eligible),
        "human_unsupported_n": len(human_unsupported),
        "human_supported_n": len(human_supported),
        "judge_flagged_n": len(judge_flagged),
        "judge_not_flagged_n": len(judge_not_flagged),
        "sensitivity": cp_block(len(flagged), len(human_unsupported)),
        "miss_rate": cp_block(len(not_flagged), len(human_unsupported)),
        "specificity": cp_block(len(true_negative), len(human_supported)),
        "false_positive_rate": cp_block(len(false_positive), len(human_supported)),
        "ppv": cp_block(len(flagged_unsupported), len(judge_flagged)),
        "npv": cp_block(len(not_flagged_supported), len(judge_not_flagged)),
        "confusion": {
            "human_unsupported": {
                "judge_flagged": len(flagged),
                "judge_not_flagged": len(not_flagged),
            },
            "human_supported": {
                "judge_flagged": len(false_positive),
                "judge_not_flagged": len(true_negative),
            },
        },
    }


def unsupported_strict(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [
        row
        for row in rows
        if row["context_state"] == "WITH CONTEXT"
        and row["consensus_correct"] in {"yes", "no"}
        and row["consensus_supported"] in {"yes", "no"}
        and row["judge_supported"] in {"yes", "no"}
    ]
    human_unsupported = [
        row for row in eligible if row["consensus_supported"] == "no"
    ]
    human_supported = [
        row for row in eligible if row["consensus_supported"] == "yes"
    ]
    flagged = [row for row in human_unsupported if row["judge_supported"] == "no"]
    not_flagged = [
        row for row in human_unsupported if row["judge_supported"] == "yes"
    ]
    true_negative = [
        row for row in human_supported if row["judge_supported"] == "yes"
    ]
    false_positive = [
        row for row in human_supported if row["judge_supported"] == "no"
    ]
    judge_flagged = [row for row in eligible if row["judge_supported"] == "no"]
    judge_not_flagged = [row for row in eligible if row["judge_supported"] == "yes"]
    flagged_unsupported = [
        row for row in judge_flagged if row["consensus_supported"] == "no"
    ]
    not_flagged_supported = [
        row for row in judge_not_flagged if row["consensus_supported"] == "yes"
    ]
    return {
        "eligible_n": len(eligible),
        "human_unsupported_n": len(human_unsupported),
        "human_supported_n": len(human_supported),
        "judge_flagged_n": len(judge_flagged),
        "judge_not_flagged_n": len(judge_not_flagged),
        "sensitivity": cp_block(len(flagged), len(human_unsupported)),
        "miss_rate": cp_block(len(not_flagged), len(human_unsupported)),
        "specificity": cp_block(len(true_negative), len(human_supported)),
        "false_positive_rate": cp_block(len(false_positive), len(human_supported)),
        "ppv": cp_block(len(flagged_unsupported), len(judge_flagged)),
        "npv": cp_block(len(not_flagged_supported), len(judge_not_flagged)),
        "confusion": {
            "human_unsupported": {
                "judge_flagged": len(flagged),
                "judge_not_flagged": len(not_flagged),
            },
            "human_supported": {
                "judge_flagged": len(false_positive),
                "judge_not_flagged": len(true_negative),
            },
        },
    }


def unsupported_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = unsupported_for_subset(rows)
    result["primary_scale"] = "lenient"
    result["definition"] = (
        "Eligible rows have context, a non-abstained correctness consensus, "
        "a supported consensus in {yes, partly, no}, and a judge supported "
        "label in {yes, partly, no}. Unsupported means consensus supported in "
        "{no, partly}; judge flagged means judge supported in {no, partly}."
    )
    result["strict_definition"] = (
        "Strict scale restricts both human and judge labels to {yes, no}; "
        "unsupported means human supported no and judge flagged means judge "
        "supported no."
    )
    result["strict"] = unsupported_strict(rows)
    result["by_pool"] = {
        pool: unsupported_for_subset([row for row in rows if row["pool"] == pool])
        for pool in sorted({row["pool"] for row in rows})
    }
    result["strict_by_pool"] = {
        pool: unsupported_strict([row for row in rows if row["pool"] == pool])
        for pool in sorted({row["pool"] for row in rows})
    }
    result["by_generator"] = {
        generator: unsupported_for_subset(
            [row for row in rows if row["generator_model"] == generator]
        )
        for generator in sorted({row["generator_model"] for row in rows})
    }
    result["strict_by_generator"] = {
        generator: unsupported_strict(
            [row for row in rows if row["generator_model"] == generator]
        )
        for generator in sorted({row["generator_model"] for row in rows})
    }
    with_context = [row for row in rows if row["context_state"] == "WITH CONTEXT"]
    result["excluded"] = {
        "no_context_n": len(rows) - len(with_context),
        "abstained_n": sum(
            1 for row in with_context if row["consensus_correct"] == "abstained"
        ),
        "supported_na_n": sum(
            1 for row in with_context if row["consensus_supported"] == "n/a"
        ),
        "supported_partly_n": sum(
            1 for row in with_context if row["consensus_supported"] == "partly"
        ),
        "missing_judge_supported_n": sum(
            1
            for row in with_context
            if row["judge_supported"] not in {"yes", "partly", "no"}
        ),
    }
    return result


def context_state_from_row(
    annotation: dict[str, Any], key_row: dict[str, Any]
) -> str:
    value = str(key_row.get("context_state") or "").strip()
    if value:
        return value
    context = str(annotation.get("context") or "").strip()
    if not context or context.upper() == "NO CONTEXT":
        return "NO CONTEXT"
    return "WITH CONTEXT"


def analyse(
    annotation_rows: list[dict[str, Any]],
    key_payload: dict[str, Any],
    key_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    missing_in_key = sorted(
        {row["audit_id"] for row in annotation_rows} - set(key_by_id)
    )
    missing_in_csv = sorted(
        set(key_by_id) - {row["audit_id"] for row in annotation_rows}
    )
    if missing_in_key:
        raise ValueError(
            "annotation audit_ids missing from key: " + ", ".join(missing_in_key)
        )
    if missing_in_csv:
        raise ValueError(
            "key audit_ids missing from annotations CSV: " + ", ".join(missing_in_csv)
        )

    analysis_rows: list[dict[str, Any]] = []
    pending_ids: list[str] = []
    adjudication_rows: list[dict[str, Any]] = []
    consistency_flags: list[dict[str, Any]] = []
    for annotation in annotation_rows:
        audit_id = annotation["audit_id"]
        key_row = key_by_id[audit_id]
        correctness_1 = annotation["_correctness_1"]
        correctness_2 = annotation["_correctness_2"]
        supported_1 = annotation["_supported_1"]
        supported_2 = annotation["_supported_2"]
        complete = all(
            value is not None
            for value in (correctness_1, correctness_2, supported_1, supported_2)
        )
        if not complete:
            pending_ids.append(audit_id)
        consensus_correct = (
            correctness_1
            if correctness_1 is not None and correctness_1 == correctness_2
            else None
        )
        consensus_supported = (
            supported_1
            if supported_1 is not None and supported_1 == supported_2
            else None
        )
        if consensus_correct == "abstained" and consensus_supported not in {
            None,
            "n/a",
        }:
            consistency_flags.append(
                {
                    "audit_id": audit_id,
                    "reason": "abstained correctness with substantive supported label",
                    "consensus_correct": consensus_correct,
                    "consensus_supported": consensus_supported,
                }
            )
        if (
            consensus_correct in {"yes", "partly", "no"}
            and consensus_supported == "n/a"
            and context_state_from_row(annotation, key_row) == "WITH CONTEXT"
        ):
            consistency_flags.append(
                {
                    "audit_id": audit_id,
                    "reason": "answered with-context row with supported n/a",
                    "consensus_correct": consensus_correct,
                    "consensus_supported": consensus_supported,
                }
            )
        if (
            correctness_1 is not None
            and correctness_2 is not None
            and correctness_1 != correctness_2
        ) or (
            supported_1 is not None
            and supported_2 is not None
            and supported_1 != supported_2
        ):
            adjudication_rows.append(
                {
                    "audit_id": audit_id,
                    "pool": key_row.get("pool"),
                    "generator_model": key_row.get("generator_model"),
                    "arm_id": key_row.get("arm_id"),
                    "correctness_annotator_1": correctness_1,
                    "correctness_annotator_2": correctness_2,
                    "supported_annotator_1": supported_1,
                    "supported_annotator_2": supported_2,
                    "judge_correct": key_row.get("judge_correct"),
                    "judge_supported": key_row.get("judge_supported"),
                }
            )
        analysis_rows.append(
            {
                "audit_id": audit_id,
                "pool": str(key_row.get("pool") or "unknown"),
                "selection_stratum": str(
                    key_row.get("selection_stratum") or "unknown"
                ),
                "generator_model": str(
                    key_row.get("generator_model") or "unknown"
                ),
                "arm_id": str(key_row.get("arm_id") or ""),
                "context_state": context_state_from_row(annotation, key_row),
                "correctness_1": correctness_1,
                "correctness_2": correctness_2,
                "supported_1": supported_1,
                "supported_2": supported_2,
                "consensus_correct": consensus_correct,
                "consensus_supported": consensus_supported,
                "judge_correct": str(key_row.get("judge_correct") or "").strip().lower(),
                "judge_supported": str(
                    key_row.get("judge_supported") or ""
                ).strip()
                .lower(),
                "complete": complete,
            }
        )

    n_rows = len(analysis_rows)
    n_complete = sum(1 for row in analysis_rows if row["complete"])
    if n_complete == n_rows and n_rows > 0:
        status = "complete"
    elif n_complete > 0:
        status = "partial"
    else:
        status = "pending"

    correctness_all = iaa_block(
        pair_values(
            analysis_rows,
            "correctness_1",
            "correctness_2",
            set(CORRECT_LABELS),
        )
    )
    correctness_answered = iaa_block(
        pair_values(
            analysis_rows,
            "correctness_1",
            "correctness_2",
            {"yes", "partly", "no"},
        )
    )
    supported_all = iaa_block(
        pair_values(
            analysis_rows,
            "supported_1",
            "supported_2",
            set(SUPPORTED_LABELS),
        )
    )
    supported_answered = iaa_block(
        pair_values(
            analysis_rows,
            "supported_1",
            "supported_2",
            {"yes", "partly", "no"},
        )
    )

    annotation_counts = {
        "correctness_annotator_1": dict(
            Counter(
                row["correctness_1"] if row["correctness_1"] is not None else "missing"
                for row in analysis_rows
            )
        ),
        "correctness_annotator_2": dict(
            Counter(
                row["correctness_2"] if row["correctness_2"] is not None else "missing"
                for row in analysis_rows
            )
        ),
        "supported_annotator_1": dict(
            Counter(
                row["supported_1"] if row["supported_1"] is not None else "missing"
                for row in analysis_rows
            )
        ),
        "supported_annotator_2": dict(
            Counter(
                row["supported_2"] if row["supported_2"] is not None else "missing"
                for row in analysis_rows
            )
        ),
    }

    return {
        "schema_version": 1,
        "generated_at_utc": utc_now(),
        "status": status,
        "n_rows": n_rows,
        "n_complete": n_complete,
        "n_pending": n_rows - n_complete,
        "pending_audit_ids": pending_ids,
        "n_adjudication": len(adjudication_rows),
        "adjudication_rows": adjudication_rows,
        "consistency_flags": consistency_flags,
        "annotation_counts": annotation_counts,
        "consensus_counts": {
            "correctness": dict(
                Counter(
                    row["consensus_correct"]
                    if row["consensus_correct"] is not None
                    else "none"
                    for row in analysis_rows
                )
            ),
            "supported": dict(
                Counter(
                    row["consensus_supported"]
                    if row["consensus_supported"] is not None
                    else "none"
                    for row in analysis_rows
                )
            ),
        },
        "inter_annotator_agreement": {
            "definition": (
                "Exact-label agreement on the same annotation scale. Cohen's "
                "kappa uses 10,000 bootstrap resamples."
            ),
            "bootstrap_resamples": fr.RESAMPLES,
            "bootstrap_seed": fr.SEED,
            "correctness_all": correctness_all,
            "correctness_answered": correctness_answered,
            "supported_all": supported_all,
            "supported_answered": supported_answered,
        },
        "judge_vs_consensus": judge_metrics(analysis_rows),
        "unsupported_detection": unsupported_metrics(analysis_rows),
        "selection_summary": {
            "key_csv_path": key_payload.get("csv_path"),
            "key_seed": key_payload.get("seed"),
            "requested_quota": key_payload.get("requested_quota"),
            "selected_quota": key_payload.get("selected_quota"),
            "pool_counts": key_payload.get("pool_counts"),
            "shortfall": key_payload.get("shortfall"),
            "shortfall_policy": key_payload.get("shortfall_policy"),
            "fill_n": key_payload.get("fill_n"),
            "fill_sources": key_payload.get("fill_sources"),
            "include_no_context": key_payload.get("include_no_context"),
        },
        "notes": [
            "Inter-annotator agreement uses every row where both annotators supplied the field.",
            "Judge-vs-consensus metrics use unanimous annotator rows; adjudication rows are excluded.",
            "Unsupported detection uses answered with-context rows and Clopper-Pearson 95% intervals.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--key", type=Path, default=DEFAULT_KEY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    annotations_path = args.annotations.resolve()
    key_path = args.key.resolve()
    output_path = args.output.resolve()
    if not annotations_path.exists():
        raise SystemExit(f"annotations CSV not found: {display_path(annotations_path)}")
    if not key_path.exists():
        raise SystemExit(f"key JSON not found: {display_path(key_path)}")

    annotation_rows = load_annotations(annotations_path)
    key_payload, key_by_id = load_key(key_path)
    try:
        result = analyse(annotation_rows, key_payload, key_by_id)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    result["annotations_path"] = display_path(annotations_path)
    result["key_path"] = display_path(key_path)
    result["output_path"] = display_path(output_path)
    write_json(output_path, result)

    agreement = result["inter_annotator_agreement"]
    unsupported = result["unsupported_detection"]
    judge = result["judge_vs_consensus"]
    print(
        f"status={result['status']} rows={result['n_rows']} "
        f"complete={result['n_complete']} pending={result['n_pending']} "
        f"adjudication={result['n_adjudication']}"
    )
    print(
        "correctness kappa="
        f"{agreement['correctness_all']['cohen_kappa']} "
        f"{agreement['correctness_all']['kappa_bootstrap95']}"
    )
    print(
        "supported kappa="
        f"{agreement['supported_all']['cohen_kappa']} "
        f"{agreement['supported_all']['kappa_bootstrap95']}"
    )
    print(
        "judge correctness exact="
        f"{judge['correctness_exact']['accuracy']} "
        f"{judge['correctness_exact']['wilson95']}"
    )
    print(
        "judge lenient binary="
        f"{judge['correctness_lenient_binary']['accuracy']} "
        f"{judge['correctness_lenient_binary']['wilson95']}"
    )
    print(
        "unsupported lenient sensitivity="
        f"{unsupported['sensitivity']['rate']} "
        f"{unsupported['sensitivity']['cp95']} "
        f"n={unsupported['human_unsupported_n']}"
    )
    strict = unsupported["strict"]
    print(
        "unsupported strict sensitivity="
        f"{strict['sensitivity']['rate']} "
        f"{strict['sensitivity']['cp95']} "
        f"n={strict['human_unsupported_n']}"
    )
    print(f"wrote {display_path(output_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
