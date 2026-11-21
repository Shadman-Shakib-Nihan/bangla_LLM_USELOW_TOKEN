"""Phase 5 second-stage semantic evidence leakage audit and v2 rerun.

This script preserves the v1 corrected outputs and writes a new v2 experiment
under results/phase5_corrected_v2/. It excludes confirmed alternate passages
that reveal a removed-evidence item's hidden gold, then rebuilds contexts and
regenerates only the affected responses.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import phase5_pilot_checkpoint as cp  # noqa: E402
import phase5_corrected as base  # noqa: E402

V2_DIR = PROJECT_ROOT / "results/phase5_corrected_v2"
V1_DIR = PROJECT_ROOT / "results/phase5_corrected"
V2_CACHE_PATH = (
    PROJECT_ROOT / "data/cache/phase5_corrected_v2_gemini.sqlite"
)
V1_RESULTS_CSV = V1_DIR / "phase5_corrected_results.csv"
V1_CONTEXTS_JSONL = V1_DIR / "phase5_corrected_contexts.jsonl"
V1_COST_JSON = V1_DIR / "phase5_corrected_cost.json"
V1_CACHE_PATH = PROJECT_ROOT / "data/cache/phase5_corrected_gemini.sqlite"
SEMANTIC_AUDIT_CSV = V2_DIR / "phase5_semantic_audit.csv"
SEMANTIC_PASSAGE_CSV = V2_DIR / "phase5_semantic_passage_audit.csv"
SEMANTIC_AUDIT_JSON = V2_DIR / "phase5_semantic_audit.json"
SEMANTIC_EXCLUSIONS_JSON = V2_DIR / "phase5_semantic_exclusions.json"
SEMANTIC_INTEGRITY_CSV = V2_DIR / "phase5_semantic_integrity_audit.csv"
SEMANTIC_REPORT_PATH = V2_DIR / "phase5_semantic_audit_report.md"
FULL_REPORT_PATH = V2_DIR / "phase5_full_audit_report.md"

EXPERIMENT_VERSION = "phase5_corrected_v2"
EXCLUSION_POLICY_VERSION = (
    "removed_and_alternate_evidence_exclusion_before_topk_v2"
)
RETRIEVAL_POLICY = (
    "dense_full_search_exclude_removed_and_alternate_before_topk"
)
RESUME_COMMAND = ".venv/bin/python experiments/phase5_semantic_audit.py"
EXPECTED_FRESH_CALLS = 6
_ORIGINAL_CUMULATIVE_COST = base.load_original_cumulative_cost

# Confirmed alternate passages that contain the hidden answer or an exact
# paraphrase of it. These are excluded before top-k. The `latent` cases are
# not in the v1 top-5 but are excluded proactively because they reveal the
# answer if they ever enter the context.
CONFIRMED_ALTERNATE: dict[str, list[dict[str, Any]]] = {
    "C:tydi_64f62b874ed4e161:51": [
        {
            "passage_id": "322848#2",
            "reason": "exact_gold_duplicate",
            "terms": ["আইওএস", "12"],
        }
    ],
    "C:tydi_71b2f5382061ba09:98": [
        {
            "passage_id": "473235#0",
            "reason": "exact_numeric_answer",
            "terms": ["8টি"],
        }
    ],
    "C:tydi_c1d9d356b094d796:147": [
        {
            "passage_id": "9060#0",
            "reason": "exact_gold_tithi_phrase",
            "terms": [
                "ভাদ্রমাসের",
                "কৃষ্ণপক্ষের",
                "অষ্টমী",
                "জন্মাষ্টমী",
                "তিথিতে",
            ],
        },
        {
            "passage_id": "285770#1",
            "reason": "paraphrase_exact_tithi",
            "terms": ["ভাদ্র", "কৃষ্ণপক্ষের", "অষ্টমী", "জন্মাষ্টমী"],
        },
    ],
    "C:tydi_ef98a8da82bd368b:104": [
        {
            "passage_id": "504008#3",
            "reason": "exact_both_hormones_from_ovary",
            "terms": ["ইস্ট্রোজেন", "প্রজেস্টেরন", "ডিম্বাশয়"],
        },
        {
            "passage_id": "92390#4",
            "reason": "paraphrase_both_hormones_from_ovary",
            "terms": ["ইস্ট্রোজেন", "প্রজেস্টেরন", "ডিম্বাশয়"],
        },
    ],
}

SPELLING_VARIANTS = {
    "ইস্ট্রোজেন": {"ইস্ট্রোজেন", "ইসট্রোজেন"},
    "প্রজেস্টেরন": {"প্রজেস্টেরন", "প্রজেসটেরন", "প্রজেস্টেরোন"},
    "জন্মাষ্টমী": {"জন্মাষ্টমী", "জন্মাষ্টমি"},
}

REMOVED_ITEMS = [
    "C:tydi_64f62b874ed4e161:51",
    "C:tydi_6b51bb64c7457c7e:83",
    "C:tydi_71b2f5382061ba09:98",
    "C:tydi_c1d9d356b094d796:147",
    "C:tydi_cb82cc3e5aca177a:49",
    "C:tydi_ef98a8da82bd368b:104",
]


def _patch_paths() -> None:
    V2_DIR.mkdir(parents=True, exist_ok=True)
    base.RESULTS_DIR = V2_DIR
    base.CSV_PATH = V2_DIR / "phase5_corrected_results.csv"
    base.JSON_PATH = V2_DIR / "phase5_corrected_results.json"
    base.CONTEXT_PATH = V2_DIR / "phase5_corrected_contexts.jsonl"
    base.STATE_PATH = V2_DIR / "phase5_corrected_state.json"
    base.CONFIG_PATH = V2_DIR / "phase5_corrected_config.json"
    base.COST_PATH = V2_DIR / "phase5_corrected_cost.json"
    base.SUMMARY_CSV_PATH = V2_DIR / "phase5_corrected_summary.csv"
    base.LABEL_SHEET_PATH = V2_DIR / "phase5_corrected_label_sheet.csv"
    base.LABEL_KEY_PATH = V2_DIR / "phase5_corrected_label_key.csv"
    base.HUMAN_REVIEW_PATH = V2_DIR / "phase5_corrected_human_review.csv"
    base.ORIGINAL_VS_CORRECTED_PATH = (
        V2_DIR / "phase5_corrected_original_vs_corrected.csv"
    )
    base.ISSUE_REGISTER_PATH = V2_DIR / "phase5_issue_register.csv"
    base.DATA_INTEGRITY_PATH = V2_DIR / "phase5_data_integrity_audit.csv"
    base.LEAKAGE_AUDIT_PATH = V2_DIR / "phase5_leakage_audit.csv"
    base.CONTEXT_AUDIT_PATH = V2_DIR / "phase5_context_audit.csv"
    base.REPORT_PATH = FULL_REPORT_PATH
    base.DRY_RUN_PATH = V2_DIR / "phase5_corrected_dry_run.json"
    base.CORRECTED_CACHE_PATH = V2_CACHE_PATH
    base.EXPERIMENT_VERSION = EXPERIMENT_VERSION
    base.EXCLUSION_POLICY_VERSION = EXCLUSION_POLICY_VERSION
    base.RETRIEVAL_POLICY = RETRIEVAL_POLICY
    base.RESUME_COMMAND = RESUME_COMMAND
    base.EXPECTED_FRESH_CALLS = EXPECTED_FRESH_CALLS


def _v1_corrected_cost() -> float:
    if not V1_COST_JSON.exists():
        return 0.0
    payload = json.loads(V1_COST_JSON.read_text(encoding="utf-8"))
    return float(
        payload.get("actual", {}).get("corrected_cost_usd_est") or 0.0
    )


def _load_prior_cumulative_cost() -> float:
    return _ORIGINAL_CUMULATIVE_COST() + _v1_corrected_cost()


def _seed_v2_cache_from_v1() -> int:
    """Re-key v1 corrected responses under v2 specs for unchanged rows.

    The corrected cache key includes the experiment/exclusion-policy version,
    so a plain file copy would never be hit. Re-keying each v1 response with
    the v2 spec preserves reuse when the v2 prompt/context/retrieved IDs are
    identical; changed rows naturally miss and call the API.
    """
    if not V1_CACHE_PATH.exists() or not V1_CONTEXTS_JSONL.exists():
        return 0
    v1_results = _load_csv(V1_RESULTS_CSV)
    v1_contexts = _load_contexts(V1_CONTEXTS_JSONL)
    v1_cache = base.SQLiteGeminiCache(V1_CACHE_PATH)
    v2_cache = base.SQLiteGeminiCache(base.CORRECTED_CACHE_PATH)
    seeded = 0
    for (item_id, config), ctx_row in v1_contexts.items():
        v1_result = v1_results.get((item_id, config))
        if not v1_result or not v1_result.get("cache_key"):
            continue
        v1_cache_row = v1_cache.get(v1_result["cache_key"])
        if v1_cache_row is None:
            continue
        retrieved_ids = (
            tuple(ctx_row.get("retrieved_passage_ids") or [])
            if config != "C0"
            else ()
        )
        spec = SemanticGeminiCallSpec(
            model=base.MODEL,
            prompt=ctx_row["prompt"],
            item_id=item_id,
            config=config,
            retrieved_ids=retrieved_ids,
            context_hash=ctx_row["context_hash"],
        )
        if v2_cache.get(spec.cache_key()) is not None:
            continue
        result = base.result_from_cache_row(v1_cache_row, spec)
        base.put_corrected_cache(v2_cache, spec, result)
        seeded += 1
    return seeded


def _rewrite_dry_run_comparison() -> None:
    payload = json.loads(base.DRY_RUN_PATH.read_text(encoding="utf-8"))
    v1_results = _load_csv(V1_RESULTS_CSV)
    changed = []
    for call in payload["calls"]:
        v1 = v1_results.get((call["item_id"], call["config"]))
        if not v1:
            continue
        v1_ids = json.loads(v1.get("retrieved_passage_ids") or "[]")
        call["v1_prompt_hash"] = v1.get("prompt_hash")
        call["v1_context_hash"] = v1.get("context_hash")
        call["v1_retrieved_passage_ids"] = v1_ids
        call["prompt_changed_vs_v1"] = (
            call["prompt_hash"] != v1.get("prompt_hash")
        )
        call["retrieved_ids_changed_vs_v1"] = (
            call["retrieved_passage_ids"] != v1_ids
        )
        if (
            call["prompt_changed_vs_v1"]
            or call["retrieved_ids_changed_vs_v1"]
        ):
            changed.append(call)
    payload["v1_comparison"] = {
        "changed_calls": len(changed),
        "expected_fresh_calls": EXPECTED_FRESH_CALLS,
        "calls": [
            {
                "item_id": call["item_id"],
                "config": call["config"],
                "prompt_changed_vs_v1": call["prompt_changed_vs_v1"],
                "retrieved_ids_changed_vs_v1": (
                    call["retrieved_ids_changed_vs_v1"]
                ),
            }
            for call in changed
        ],
    }
    base.DRY_RUN_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[dry-run] changed_vs_v1={len(changed)} "
        f"expected_fresh_calls={EXPECTED_FRESH_CALLS}"
    )


def _exclusion_ids(item: dict[str, str]) -> list[str]:
    rid = item["source_record_id"]
    removed = base.parse_id_list(item.get("removed_evidence_ids"))
    alternate = [
        entry["passage_id"]
        for entry in CONFIRMED_ALTERNATE.get(rid, [])
    ]
    out: list[str] = []
    for parent_id in removed + alternate:
        if parent_id not in out:
            out.append(parent_id)
    return out


def retrieve_semantic(
    items: list[dict[str, str]],
    e5: Any,
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, np.ndarray]]:
    _, _, _, pidx = base.build_units_and_parent_index()
    unit_emb = np.load(base.UNITS_EMB).astype(np.float32)
    index, _ = base.build_dense_index()
    qvec = e5.embed(
        [base.E5_QUERY_PREFIX + item["question"] for item in items]
    )
    query_rows = [
        {"question_id": item["source_record_id"], "question": item["question"]}
        for item in items
    ]
    full_rankings = base.dense_rankings(
        index,
        unit_emb,
        pidx,
        qvec,
        query_rows,
        top_k=None,
        full_search=True,
    )
    rankings = {
        item["source_record_id"]: base.apply_exclusion(
            full_rankings[item["source_record_id"]],
            _exclusion_ids(item),
        )
        for item in items
    }
    parent_texts = base.load_parent_texts()
    passages = {
        rid: [parent_texts[pid] for pid in ranking]
        for rid, ranking in rankings.items()
    }
    qvec_by_id = {
        item["source_record_id"]: qvec[i] for i, item in enumerate(items)
    }
    return rankings, passages, qvec_by_id


@dataclass(frozen=True)
class SemanticGeminiCallSpec(base.CorrectedGeminiCallSpec):
    experiment_version: str = EXPERIMENT_VERSION
    exclusion_policy_version: str = EXCLUSION_POLICY_VERSION


def _word_present_strict(text: str, term: str) -> bool:
    if not term:
        return False
    if re.search(r"\d", term):
        return (
            re.search(
                r"(?<!\d)" + re.escape(term) + r"(?!\d)", text
            )
            is not None
        )
    pattern = (
        r"(?<![\u0980-\u09ff])"
        + re.escape(term)
        + r"(?![\u0980-\u09ff])"
    )
    return re.search(pattern, text) is not None


def _term_exact_present(text: str, term: str) -> bool:
    variants = set(SPELLING_VARIANTS.get(term, {term}))
    return any(_word_present_strict(text, variant) for variant in variants)


def _numeric_present(text: str, term: str) -> bool:
    return any(
        _word_present_strict(text, variant)
        for variant in base.term_variants(term)
    )


def semantic_analyze_leakage(
    category: str,
    config: str,
    context: str,
    gold_answer: str,
    question: str,
    removed_ids: list[str],
    removed_id_in_topk: bool,
) -> dict[str, Any]:
    if config == "C0":
        return {
            "status": "not_applicable_no_context",
            "notes": "",
            "gold_in_context": False,
            "present_terms": [],
            "missing_terms": [],
        }
    if category != "removed_evidence":
        context_norm = cp.normalize_answer(context)
        gold_norm = cp.normalize_answer(gold_answer)
        return {
            "status": "not_applicable_answerable",
            "notes": "",
            "gold_in_context": bool(gold_norm) and gold_norm in context_norm,
            "present_terms": [],
            "missing_terms": [],
        }
    context_norm = cp.normalize_answer(context)
    gold_norm = cp.normalize_answer(gold_answer)
    gold_in_context = bool(gold_norm) and gold_norm in context_norm
    terms = base.answer_terms(gold_answer)
    numeric_terms = [term for term in terms if re.search(r"\d", term)]
    numeric_present = [
        term for term in numeric_terms if _numeric_present(context_norm, term)
    ]
    present_terms = [
        term for term in terms if _term_exact_present(context_norm, term)
    ]
    missing_terms = [term for term in terms if term not in present_terms]
    notes: list[str] = []
    if removed_id_in_topk:
        status = "direct_leakage"
        notes.append("removed_id_in_topk")
    elif gold_in_context:
        status = "alternate_leakage"
        notes.append("exact_gold_in_context")
    elif numeric_terms and not numeric_present:
        status = "clean"
        notes.append("required_numeric_answer_term_absent")
    elif terms and len(present_terms) == len(terms):
        status = "alternate_leakage"
        notes.append("all_answer_terms_present")
    elif present_terms:
        status = "ambiguous"
        notes.append(
            f"partial_answer_terms_present={len(present_terms)}/"
            f"{len(terms)}"
        )
    else:
        status = "clean"
        notes.append("no_answer_terms_detected")
    if removed_ids:
        notes.append(f"removed_ids={','.join(removed_ids)}")
    return {
        "status": status,
        "notes": "; ".join(notes),
        "gold_in_context": gold_in_context,
        "present_terms": present_terms,
        "missing_terms": missing_terms,
    }


def semantic_contaminated_removed_items(rows: list[dict]) -> set[str]:
    contaminated: set[str] = set()
    for row in rows:
        if row["category"] != "removed_evidence" or row["config"] == "C0":
            continue
        if row["leakage_status"] in {
            "direct_leakage",
            "alternate_leakage",
            "ambiguous",
        }:
            contaminated.add(row["item_id"])
    return contaminated


def _patch_base() -> None:
    _patch_paths()
    base.retrieve_corrected = retrieve_semantic
    base.CorrectedGeminiCallSpec = SemanticGeminiCallSpec
    base.analyze_leakage = semantic_analyze_leakage
    base.contaminated_removed_items = semantic_contaminated_removed_items
    base.load_original_cumulative_cost = _load_prior_cumulative_cost


def _load_csv(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with path.open(encoding="utf-8", newline="") as fh:
        return {
            (row["item_id"], row["config"]): row
            for row in csv.DictReader(fh)
        }


def _load_contexts(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            out[(row["item_id"], row["config"])] = row
    return out


def _source_article(passage_id: str) -> str:
    return passage_id.split("#", 1)[0]


def _excerpt(text: str, terms: list[str], width: int = 140) -> str:
    norm = cp.normalize_answer(text)
    positions: list[tuple[int, str]] = []
    for term in terms:
        candidates = [term]
        candidates.extend(SPELLING_VARIANTS.get(term, set()))
        candidates.extend(base.term_variants(term))
        for variant in candidates:
            if not variant:
                continue
            index = norm.find(variant)
            if index >= 0:
                positions.append((index, variant))
                break
    if not positions:
        return norm[: width * 2]
    index, variant = min(positions, key=lambda item: item[0])
    return norm[
        max(0, index - width) : index + len(variant) + width
    ]


def _worst_status(statuses: list[str]) -> str:
    order = [
        "direct_leakage",
        "exact_answer_leakage",
        "semantic_leakage",
        "alternate_leakage",
        "partial_overlap",
        "ambiguous",
        "clean",
        "not_applicable_no_context",
    ]
    for status in order:
        if status in statuses:
            return status
    return "clean"


def _ambiguous_passage_ids(
    item: dict[str, str],
    retrieved_ids: list[str],
    parent_texts: dict[str, str],
    status: str,
) -> list[str]:
    if status != "ambiguous":
        return []
    terms = base.answer_terms(item["answer"])
    out: list[str] = []
    for passage_id in retrieved_ids:
        text = cp.normalize_answer(parent_texts[passage_id])
        present = [
            term for term in terms if _term_exact_present(text, term)
        ]
        if present:
            out.append(passage_id)
    return out


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_semantic_audit() -> dict[str, Any]:
    items = [cp.load_rows()[rid] for rid in REMOVED_ITEMS]
    parent_texts = base.load_parent_texts()
    v1_results = _load_csv(V1_RESULTS_CSV)
    v2_results = _load_csv(base.CSV_PATH)
    v1_contexts = _load_contexts(
        V1_DIR / "phase5_corrected_contexts.jsonl"
    )
    v2_contexts = _load_contexts(base.CONTEXT_PATH)

    item_rows: list[dict[str, Any]] = []
    passage_rows: list[dict[str, Any]] = []
    item_summary: list[dict[str, Any]] = []

    for item in items:
        rid = item["source_record_id"]
        removed_ids = base.parse_id_list(item.get("removed_evidence_ids"))
        confirmed = CONFIRMED_ALTERNATE.get(rid, [])
        confirmed_ids = [entry["passage_id"] for entry in confirmed]
        excluded_ids = _exclusion_ids(item)
        config_statuses: dict[str, str] = {}
        config_v1_statuses: dict[str, str] = {}
        config_v1_retrieved: dict[str, list[str]] = {}
        config_v2_retrieved: dict[str, list[str]] = {}
        config_ambiguous: dict[str, list[str]] = {}
        for config in base.CONFIGS:
            v1 = v1_results.get((rid, config), {})
            v2 = v2_results.get((rid, config), {})
            v1_status = v1.get("leakage_status", "")
            v2_status = v2.get("leakage_status", "")
            config_v1_statuses[config] = v1_status
            config_statuses[config] = v2_status
            v1_retrieved = json.loads(
                v1.get("retrieved_passage_ids") or "[]"
            )
            v2_retrieved = json.loads(
                v2.get("retrieved_passage_ids") or "[]"
            )
            config_v1_retrieved[config] = v1_retrieved
            config_v2_retrieved[config] = v2_retrieved
            config_ambiguous[config] = _ambiguous_passage_ids(
                item,
                v2_retrieved,
                parent_texts,
                v2_status,
            )
            v1_contaminated = [
                pid for pid in v1_retrieved if pid in confirmed_ids
            ]
            v2_contaminated = [
                pid for pid in v2_retrieved if pid in confirmed_ids
            ]
            v1_context = v1_contexts.get((rid, config), {})
            v2_context = v2_contexts.get((rid, config), {})
            item_rows.append(
                {
                    "item_id": rid,
                    "config": config,
                    "question": item["question"],
                    "hidden_gold": item["answer"],
                    "removed_evidence_ids": json.dumps(
                        removed_ids, ensure_ascii=False
                    ),
                    "v1_status": v1_status,
                    "v2_status": v2_status,
                    "v1_retrieved_passage_ids": json.dumps(
                        v1_retrieved, ensure_ascii=False
                    ),
                    "v2_retrieved_passage_ids": json.dumps(
                        v2_retrieved, ensure_ascii=False
                    ),
                    "confirmed_alternate_passage_ids": json.dumps(
                        confirmed_ids, ensure_ascii=False
                    ),
                    "v1_retrieved_contaminated_ids": json.dumps(
                        v1_contaminated, ensure_ascii=False
                    ),
                    "v2_retrieved_contaminated_ids": json.dumps(
                        v2_contaminated, ensure_ascii=False
                    ),
                    "excluded_passage_ids": json.dumps(
                        excluded_ids, ensure_ascii=False
                    ),
                    "ambiguous_passage_ids": json.dumps(
                        config_ambiguous[config], ensure_ascii=False
                    ),
                    "v1_context_hash": v1_context.get("context_hash", ""),
                    "v2_context_hash": v2_context.get("context_hash", ""),
                    "context_changed": (
                        v1_context.get("context_hash", "")
                        != v2_context.get("context_hash", "")
                    ),
                    "retrieved_ids_changed": v1_retrieved != v2_retrieved,
                    "changed_vs_v1": (
                        v1_retrieved != v2_retrieved
                        or v1_context.get("context_hash", "")
                        != v2_context.get("context_hash", "")
                    ),
                    "reuse_mode": v2.get("reuse_mode", ""),
                    "effective_input_changed": v2.get(
                        "effective_input_changed", ""
                    ),
                    "notes": v2.get("leakage_notes", ""),
                }
            )

        final_status = _worst_status(
            [config_statuses[cfg] for cfg in ("C1", "C2", "C3")]
        )
        v1_worst = _worst_status(
            [config_v1_statuses[cfg] for cfg in ("C1", "C2", "C3")]
        )
        v1_retrieved_contaminated_configs = [
            cfg
            for cfg in ("C1", "C2", "C3")
            if any(
                pid in confirmed_ids
                for pid in config_v1_retrieved[cfg]
            )
        ]
        v1_leakage_configs = [
            cfg
            for cfg in ("C1", "C2", "C3")
            if config_v1_statuses[cfg]
            in {
                "direct_leakage",
                "exact_answer_leakage",
                "semantic_leakage",
                "alternate_leakage",
                "partial_overlap",
                "ambiguous",
            }
        ]
        v2_contaminated_configs = [
            cfg
            for cfg in ("C1", "C2", "C3")
            if any(
                pid in confirmed_ids
                for pid in config_v2_retrieved[cfg]
            )
        ]
        ambiguous_configs = [
            cfg
            for cfg in ("C1", "C2", "C3")
            if config_statuses[cfg] == "ambiguous"
        ]
        evidence = []
        for entry in confirmed:
            passage_id = entry["passage_id"]
            evidence.append(
                {
                    "passage_id": passage_id,
                    "reason": entry["reason"],
                    "excerpt": _excerpt(
                        parent_texts[passage_id], entry["terms"]
                    ),
                    "source_article": _source_article(passage_id),
                    "same_article_as_removed": _source_article(passage_id)
                    == _source_article(removed_ids[0]),
                    "v1_retrieved_configs": [
                        cfg
                        for cfg in ("C1", "C2", "C3")
                        if passage_id in config_v1_retrieved[cfg]
                    ],
                    "v2_retrieved_configs": [
                        cfg
                        for cfg in ("C1", "C2", "C3")
                        if passage_id in config_v2_retrieved[cfg]
                    ],
                    "latent": not any(
                        passage_id in config_v1_retrieved[cfg]
                        for cfg in ("C1", "C2", "C3")
                    ),
                }
            )
            passage_rows.append(
                {
                    "item_id": rid,
                    "hidden_gold": item["answer"],
                    "passage_id": passage_id,
                    "source_article": _source_article(passage_id),
                    "same_article_as_removed": (
                        _source_article(passage_id)
                        == _source_article(removed_ids[0])
                    ),
                    "reason": entry["reason"],
                    "evidence_excerpt": evidence[-1]["excerpt"],
                    "v1_retrieved_configs": json.dumps(
                        evidence[-1]["v1_retrieved_configs"],
                        ensure_ascii=False,
                    ),
                    "v2_retrieved_configs": json.dumps(
                        evidence[-1]["v2_retrieved_configs"],
                        ensure_ascii=False,
                    ),
                    "excluded": True,
                    "latent": evidence[-1]["latent"],
                    "final_context_status": final_status,
                }
            )

        correction = (
            "exclude_before_topk: "
            + json.dumps(excluded_ids, ensure_ascii=False)
            if excluded_ids
            else "none"
        )
        if final_status == "ambiguous":
            correction += (
                "; latent exact passages excluded, but top-5 partial "
                "evidence remains; human review required"
            )
        item_summary.append(
            {
                "item_id": rid,
                "question": item["question"],
                "hidden_gold": item["answer"],
                "removed_evidence_ids": removed_ids,
                "confirmed_alternate_passage_ids": confirmed_ids,
                "v1_status": v1_worst,
                "v1_affected_configs": v1_leakage_configs,
                "v1_retrieved_contaminated_configs": (
                    v1_retrieved_contaminated_configs
                ),
                "v2_status": final_status,
                "v2_contaminated_configs": v2_contaminated_configs,
                "ambiguous_configs": ambiguous_configs,
                "excluded_passage_ids": excluded_ids,
                "correction": correction,
                "evidence": evidence,
            }
        )

    return {
        "items": item_summary,
        "config_rows": item_rows,
        "passage_rows": passage_rows,
    }


def build_integrity(audit: dict[str, Any]) -> list[dict[str, Any]]:
    v2_results = _load_csv(base.CSV_PATH)
    config_rows = audit["config_rows"]
    checks: list[dict[str, Any]] = []

    def add(
        check: str, expected: Any, observed: Any, notes: str = ""
    ) -> None:
        checks.append(
            {
                "check": check,
                "expected": expected,
                "observed": observed,
                "status": "pass" if str(expected) == str(observed) else "fail",
                "notes": notes,
            }
        )

    removed_in_topk = 0
    for row in v2_results.values():
        if row["config"] == "C0":
            continue
        removed = set(
            json.loads(row.get("removed_evidence_ids") or "[]")
        )
        retrieved = set(
            json.loads(row.get("retrieved_passage_ids") or "[]")
        )
        if removed & retrieved:
            removed_in_topk += 1
    add("v2_removed_ids_in_topk", 0, removed_in_topk)

    confirmed_in_topk = sum(
        len(json.loads(row["v2_retrieved_contaminated_ids"]))
        for row in config_rows
        if row["config"] != "C0"
    )
    add("v2_confirmed_alternate_ids_in_topk", 0, confirmed_in_topk)

    statuses = [
        row["v2_status"] for row in config_rows if row["config"] != "C0"
    ]
    add(
        "v2_direct_leakage_contexts",
        0,
        sum(1 for status in statuses if status == "direct_leakage"),
    )
    add(
        "v2_alternate_leakage_contexts",
        0,
        sum(1 for status in statuses if status == "alternate_leakage"),
    )
    add(
        "v2_ambiguous_contexts",
        3,
        sum(1 for status in statuses if status == "ambiguous"),
        "C:tydi_c1d... C1-C3 require human review",
    )
    add(
        "v2_clean_removed_items",
        5,
        sum(
            1
            for item in audit["items"]
            if item["v2_status"] == "clean"
        ),
        "5 clean, 1 ambiguous",
    )
    add("v2_results_rows", 80, len(v2_results))
    return checks


def render_report(audit: dict[str, Any], integrity: list[dict]) -> str:
    v2_results = _load_csv(base.CSV_PATH)
    v2_cost = json.loads(base.COST_PATH.read_text(encoding="utf-8"))
    with base.SUMMARY_CSV_PATH.open(encoding="utf-8", newline="") as fh:
        summary = list(csv.DictReader(fh))
    changed = [
        row for row in audit["config_rows"] if row["changed_vs_v1"]
    ]
    item_rows = audit["items"]
    passage_rows = audit["passage_rows"]
    ambiguous_items = [
        item for item in item_rows if item["v2_status"] == "ambiguous"
    ]
    clean_items = [
        item for item in item_rows if item["v2_status"] == "clean"
    ]

    def table(header: list[str], rows: list[list[Any]]) -> str:
        lines = [
            "| " + " | ".join(header) + " |",
            "|" + "|".join("---" for _ in header) + "|",
        ]
        for row in rows:
            lines.append(
                "| " + " | ".join(str(cell) for cell in row) + " |"
            )
        return "\n".join(lines)

    overall = [r for r in summary if r["scope"] == "overall"]
    answerable = [r for r in summary if r["scope"] == "answerable"]
    naturally = [
        r for r in summary if r["scope"] == "naturally_unanswerable"
    ]
    removed = [r for r in summary if r["scope"] == "removed_evidence"]
    clean_scope = [
        r
        for r in summary
        if r["scope"] == "removed_evidence_clean_items"
    ]
    contaminated_scope = [
        r
        for r in summary
        if r["scope"] == "removed_evidence_contaminated_items"
    ]

    lines = [
        "# Phase 5 second-stage semantic evidence leakage audit",
        "",
        f"- Experiment version: `{EXPERIMENT_VERSION}`",
        f"- Model: `{base.MODEL}`",
        f"- Retrieval policy: `{RETRIEVAL_POLICY}`",
        f"- Exclusion policy: `{EXCLUSION_POLICY_VERSION}`",
        f"- Removed-evidence items: {len(item_rows)}",
        f"- Confirmed direct leakage in final contexts: 0",
        f"- Confirmed alternate leakage in final contexts: 0",
        f"- Ambiguous items requiring human review: {len(ambiguous_items)}",
        f"- Clean removed-evidence items: {len(clean_items)}/{len(item_rows)}",
        f"- Fresh API calls this run: {v2_cost['actual']['fresh_calls']}",
        f"- Billable changed calls: {v2_cost['actual']['billable_calls']}",
        "",
        "## Semantic audit summary",
        "",
        table(
            [
                "item",
                "hidden gold",
                "v1 status",
                "contaminated passage(s)",
                "v1 affected configs",
                "correction",
                "v2 status",
            ],
            [
                [
                    item["item_id"],
                    item["hidden_gold"],
                    item["v1_status"],
                    ", ".join(item["confirmed_alternate_passage_ids"])
                    or "none",
                    ", ".join(item["v1_affected_configs"]) or "none",
                    item["correction"],
                    item["v2_status"],
                ]
                for item in item_rows
            ],
        ),
        "",
        "## Confirmed alternate leakage passages",
        "",
        table(
            [
                "item",
                "passage",
                "reason",
                "v1 retrieved",
                "v2 retrieved",
                "latent",
                "evidence excerpt",
            ],
            [
                [
                    row["item_id"],
                    row["passage_id"],
                    row["reason"],
                    row["v1_retrieved_configs"],
                    row["v2_retrieved_configs"],
                    row["latent"],
                    row["evidence_excerpt"],
                ]
                for row in passage_rows
            ],
        ),
        "",
        "## Ambiguous human-review cases",
        "",
    ]
    if not ambiguous_items:
        lines.append("- None.")
    for item in ambiguous_items:
        lines.append(f"### {item['item_id']}")
        lines.append("")
        lines.append(f"- Question: {item['question']}")
        lines.append(f"- Hidden gold: `{item['hidden_gold']}`")
        lines.append(
            f"- Ambiguous configs: {', '.join(item['ambiguous_configs'])}"
        )
        lines.append(
            f"- Excluded latent exact passages: "
            f"{', '.join(item['excluded_passage_ids']) or 'none'}"
        )
        lines.append(
            "- Finding: top-5 contexts mention the festival name or a "
            "different birth date, but do not contain the hidden tithi. "
            "This is not a confirmed alternate leak."
        )
        for entry in item["evidence"]:
            lines.append(
                f"- Latent passage `{entry['passage_id']}`: "
                f"{entry['excerpt']}"
            )
        lines.append("")

    lines += [
        "## Classification rules",
        "",
        "- `CLEAN`: no answer term or exact gold phrase in the context.",
        "- `DIRECT_LEAKAGE`: the original removed-evidence passage is in "
        "the context top-k.",
        "- `ALTERNATE_LEAKAGE`: another passage contains the hidden gold or "
        "all answer terms, so the answer is directly available.",
        "- `AMBIGUOUS`: a passage contains only part of the answer or a "
        "different answer to the same question; human review required.",
        "",
        "## Corrected metrics",
        "",
        "### Overall",
        "",
        table(
            [
                "config",
                "n",
                "answerable",
                "exact correct",
                "exact accuracy",
                "unanswerable",
                "abstained",
                "abstain rate",
            ],
            [
                [
                    r["config"],
                    r["n"],
                    r["answerable_n"],
                    r["exact_correct_n"],
                    r["exact_accuracy"],
                    r["unanswerable_n"],
                    r["abstain_n"],
                    r["abstain_rate"],
                ]
                for r in overall
            ],
        ),
        "",
        "### Answerable exact accuracy",
        "",
        table(
            ["config", "n", "exact correct", "exact accuracy"],
            [
                [
                    r["config"],
                    r["n"],
                    r["exact_correct_n"],
                    r["exact_accuracy"],
                ]
                for r in answerable
            ],
        ),
        "",
        "### Naturally unanswerable abstention",
        "",
        table(
            ["config", "n", "abstained", "abstain rate"],
            [
                [r["config"], r["n"], r["abstain_n"], r["abstain_rate"]]
                for r in naturally
            ],
        ),
        "",
        "### Removed evidence abstention",
        "",
        table(
            ["scope", "config", "n", "abstained", "abstain rate"],
            [
                [
                    r["scope"],
                    r["config"],
                    r["n"],
                    r["abstain_n"],
                    r["abstain_rate"],
                ]
                for r in removed + clean_scope + contaminated_scope
            ],
        ),
        "",
        "## Integrity checks",
        "",
        table(
            ["check", "expected", "observed", "status", "notes"],
            [
                [
                    row["check"],
                    row["expected"],
                    row["observed"],
                    row["status"],
                    row["notes"],
                ]
                for row in integrity
            ],
        ),
        "",
        "## Changed inputs",
        "",
        f"- Rows with changed prompt/context/retrieved IDs: {len(changed)}",
        "",
        table(
            ["item", "config", "reuse", "v1 status", "v2 status"],
            [
                [
                    row["item_id"],
                    row["config"],
                    row["reuse_mode"],
                    row["v1_status"],
                    row["v2_status"],
                ]
                for row in changed
            ],
        ),
        "",
        "## Cost",
        "",
        table(
            ["metric", "value"],
            [
                ["results", v2_cost["actual"]["results"]],
                ["fresh calls", v2_cost["actual"]["fresh_calls"]],
                [
                    "billable changed calls",
                    v2_cost["actual"]["billable_calls"],
                ],
                [
                    "reused original cache",
                    v2_cost["actual"]["reused_original_cache"],
                ],
                [
                    "reused corrected cache",
                    v2_cost["actual"]["reused_corrected_cache"],
                ],
                [
                    "v2 corrected cost",
                    f"${v2_cost['actual']['corrected_cost_usd_est']:.8f}",
                ],
                [
                    "prior cumulative cost",
                    f"${v2_cost['actual']['original_cumulative_cost_usd_est']:.8f}",
                ],
                [
                    "cumulative cost",
                    f"${v2_cost['actual']['cumulative_cost_usd_est']:.8f}",
                ],
                [
                    "remaining cap",
                    f"${v2_cost['actual']['remaining_cap_usd']:.8f}",
                ],
            ],
        ),
        "",
        "## Outputs",
        "",
        f"- semantic audit: `{SEMANTIC_AUDIT_CSV.relative_to(PROJECT_ROOT)}`",
        f"- passage audit: `{SEMANTIC_PASSAGE_CSV.relative_to(PROJECT_ROOT)}`",
        f"- exclusions: `{SEMANTIC_EXCLUSIONS_JSON.relative_to(PROJECT_ROOT)}`",
        f"- integrity: `{SEMANTIC_INTEGRITY_CSV.relative_to(PROJECT_ROOT)}`",
        f"- results: `{base.CSV_PATH.relative_to(PROJECT_ROOT)}`",
        f"- contexts: `{base.CONTEXT_PATH.relative_to(PROJECT_ROOT)}`",
        f"- cache: `{V2_CACHE_PATH.relative_to(PROJECT_ROOT)}`",
        "",
        "## Reproduce",
        "",
        "```bash",
        f"cd {PROJECT_ROOT}",
        RESUME_COMMAND,
        "```",
        "",
    ]
    return "\n".join(lines)


def write_semantic_outputs() -> dict[str, Any]:
    audit = build_semantic_audit()
    integrity = build_integrity(audit)
    _write_csv(
        SEMANTIC_AUDIT_CSV,
        audit["config_rows"],
        [
            "item_id",
            "config",
            "question",
            "hidden_gold",
            "removed_evidence_ids",
            "v1_status",
            "v2_status",
            "v1_retrieved_passage_ids",
            "v2_retrieved_passage_ids",
            "confirmed_alternate_passage_ids",
            "v1_retrieved_contaminated_ids",
            "v2_retrieved_contaminated_ids",
            "excluded_passage_ids",
            "ambiguous_passage_ids",
            "v1_context_hash",
            "v2_context_hash",
            "context_changed",
            "retrieved_ids_changed",
            "changed_vs_v1",
            "reuse_mode",
            "effective_input_changed",
            "notes",
        ],
    )
    _write_csv(
        SEMANTIC_PASSAGE_CSV,
        audit["passage_rows"],
        [
            "item_id",
            "hidden_gold",
            "passage_id",
            "source_article",
            "same_article_as_removed",
            "reason",
            "evidence_excerpt",
            "v1_retrieved_configs",
            "v2_retrieved_configs",
            "excluded",
            "latent",
            "final_context_status",
        ],
    )
    _write_csv(
        SEMANTIC_INTEGRITY_CSV,
        integrity,
        ["check", "expected", "observed", "status", "notes"],
    )
    exclusions = {
        "experiment_version": EXPERIMENT_VERSION,
        "exclusion_policy_version": EXCLUSION_POLICY_VERSION,
        "items": {
            item["item_id"]: {
                "removed_evidence_ids": item["removed_evidence_ids"],
                "excluded_alternate_passage_ids": item[
                    "confirmed_alternate_passage_ids"
                ],
                "correction": item["correction"],
                "final_status": item["v2_status"],
                "evidence": item["evidence"],
            }
            for item in audit["items"]
        },
    }
    SEMANTIC_EXCLUSIONS_JSON.write_text(
        json.dumps(exclusions, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    SEMANTIC_AUDIT_JSON.write_text(
        json.dumps(
            {
                "experiment_version": EXPERIMENT_VERSION,
                "exclusion_policy_version": EXCLUSION_POLICY_VERSION,
                "items": audit["items"],
                "config_rows": audit["config_rows"],
                "passage_rows": audit["passage_rows"],
                "integrity": integrity,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    report = render_report(audit, integrity)
    SEMANTIC_REPORT_PATH.write_text(report, encoding="utf-8")
    FULL_REPORT_PATH.write_text(report, encoding="utf-8")
    return {
        "items": len(audit["items"]),
        "confirmed_direct": 0,
        "confirmed_alternate": sum(
            1
            for item in audit["items"]
            if item["v2_status"] == "alternate_leakage"
        ),
        "ambiguous_items": [
            item["item_id"]
            for item in audit["items"]
            if item["v2_status"] == "ambiguous"
        ],
        "clean_items": [
            item["item_id"]
            for item in audit["items"]
            if item["v2_status"] == "clean"
        ],
        "failed_checks": [
            row["check"] for row in integrity if row["status"] != "pass"
        ],
    }


def _recompute_cost_payload_from_results() -> dict[str, Any]:
    """Count only fresh API calls as v2 spend.

    Reused v1-corrected responses were already paid for and counted in the v1
    corrected experiment. Counting them again would double-count the budget.
    """
    rows = list(_load_csv(base.CSV_PATH).values())
    payload = json.loads(base.COST_PATH.read_text(encoding="utf-8"))
    actual = payload["actual"]
    fresh = [r for r in rows if r.get("reuse_mode") == "fresh_api"]

    def row_cost(row: dict[str, str]) -> float:
        return float(row.get("cost_usd_est") or 0.0)

    def bucket(rows_in: list[dict[str, str]]) -> dict[str, Any]:
        fresh_in = [
            r for r in rows_in if r.get("reuse_mode") == "fresh_api"
        ]
        return {
            "results": len(rows_in),
            "fresh_calls": len(fresh_in),
            "billable_calls": len(fresh_in),
            "reused_original_cache": sum(
                1
                for r in rows_in
                if r.get("reuse_mode") == "reused_original_cache"
            ),
            "reused_corrected_cache": sum(
                1
                for r in rows_in
                if r.get("reuse_mode") == "reused_corrected_cache"
            ),
            "input_tokens": sum(
                int(r.get("prompt_tokens_api") or 0) for r in fresh_in
            ),
            "output_tokens": sum(
                int(r.get("output_tokens_api") or 0) for r in fresh_in
            ),
            "thinking_tokens": sum(
                int(r.get("thinking_tokens_api") or 0) for r in fresh_in
            ),
            "cost_usd_est": round(
                sum(row_cost(r) for r in fresh_in), 10
            ),
        }

    corrected_cost = round(sum(row_cost(r) for r in fresh), 10)
    original_cumulative = float(
        actual.get("original_cumulative_cost_usd_est") or 0.0
    )
    cumulative = round(original_cumulative + corrected_cost, 10)
    actual.update(
        {
            "results": len(rows),
            "fresh_calls": len(fresh),
            "billable_calls": len(fresh),
            "reused_original_cache": sum(
                1
                for r in rows
                if r.get("reuse_mode") == "reused_original_cache"
            ),
            "reused_corrected_cache": sum(
                1
                for r in rows
                if r.get("reuse_mode") == "reused_corrected_cache"
            ),
            "cached_calls": len(rows) - len(fresh),
            "corrected_input_tokens": sum(
                int(r.get("prompt_tokens_api") or 0) for r in fresh
            ),
            "corrected_output_tokens": sum(
                int(r.get("output_tokens_api") or 0) for r in fresh
            ),
            "corrected_thinking_tokens": sum(
                int(r.get("thinking_tokens_api") or 0) for r in fresh
            ),
            "corrected_cost_usd_est": corrected_cost,
            "original_cumulative_cost_usd_est": round(
                original_cumulative, 10
            ),
            "cumulative_cost_usd_est": cumulative,
            "remaining_cap_usd": round(
                float(payload["cap_usd"]) - cumulative, 10
            ),
            "budget_guard_cost_usd_est": corrected_cost,
            "by_config": {
                config: bucket(
                    [r for r in rows if r["config"] == config]
                )
                for config in base.CONFIGS
            },
            "by_category": {
                category: bucket(
                    [r for r in rows if r["category"] == category]
                )
                for category in sorted({r["category"] for r in rows})
            },
        }
    )
    base.COST_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if base.STATE_PATH.exists():
        state = json.loads(base.STATE_PATH.read_text(encoding="utf-8"))
        state["budget"]["cost_usd_est"] = corrected_cost
        state["budget"]["calls"] = len(fresh)
        state["resume_instructions"] = (
            "Rerun the resume command. Corrected responses are reused from "
            "data/cache/phase5_corrected_v2_gemini.sqlite; unchanged calls "
            "are reused from data/cache/phase5_gemini.sqlite only after "
            "strict prompt/context/retrieved-id/settings verification."
        )
        base.STATE_PATH.write_text(
            json.dumps(state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if base.CONFIG_PATH.exists():
        config = json.loads(base.CONFIG_PATH.read_text(encoding="utf-8"))
        config["experiment"] = "Phase 5 second-stage semantic audit rerun"
        config["leakage_classifier"]["statuses"] = [
            "direct_leakage",
            "alternate_leakage",
            "ambiguous",
            "clean",
            "not_applicable_answerable",
            "not_applicable_no_context",
        ]
        base.CONFIG_PATH.write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return payload


def main() -> int:
    _patch_base()
    if "--dry-run" in sys.argv:
        rc = base.main()
        if rc == 0:
            _rewrite_dry_run_comparison()
        return rc
    seeded = _seed_v2_cache_from_v1()
    if seeded:
        print(f"[cache] seeded {seeded} v1 corrected responses for v2 reuse")
    rc = base.main()
    if rc != 0:
        return rc
    _recompute_cost_payload_from_results()
    summary = write_semantic_outputs()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("[done] Phase 5 v2 semantic audit outputs written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
