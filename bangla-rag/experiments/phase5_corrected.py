"""Phase 5 corrected audit rerun with removed-evidence exclusion before top-k."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
load_dotenv(PROJECT_ROOT / ".env")

import phase5_pilot_checkpoint as cp  # noqa: E402

from src.batch2_gemini import (  # noqa: E402
    GeminiAPIError,
    GeminiCallSpec,
    GeminiClient,
    GeminiResult,
    GeminiUsage,
    SQLiteGeminiCache,
    classify_gemini_error,
    parse_json_text,
)
from src.batch2_text import E5_QUERY_PREFIX, sha256_json  # noqa: E402
from src.phase3_artifacts import (  # noqa: E402
    UNITS_EMB,
    build_dense_index,
    build_units_and_parent_index,
    dense_rankings,
    load_parent_texts,
)
from src.phase5_eval import (  # noqa: E402
    BUDGET_CAP_USD,
    CONTEXT_PROMPT,
    C0_PROMPT,
    NEAR_MATCH_THRESHOLD,
    BudgetCapRisk,
    BudgetGuard,
    near_match_flag,
    near_match_score,
)

EXPERIMENT_VERSION = "phase5_corrected_v1"
PROMPT_VERSION = "phase5_prompt_v1"
EXCLUSION_POLICY_VERSION = "removed_evidence_exclusion_before_topk_v1"
RETRIEVAL_POLICY = "dense_full_search_exclude_removed_before_topk"
MODEL = cp.MODEL
TEMPERATURE = cp.TEMPERATURE
THINKING_BUDGET = cp.THINKING_BUDGET
SEED = cp.SEED
MAX_OUTPUT_TOKENS = cp.MAX_OUTPUT_TOKENS
TOP_K = cp.TOP_K
COMPRESSION_BUDGET = cp.COMPRESSION_BUDGET
CONFIGS = cp.CONFIGS
RESULTS_DIR = PROJECT_ROOT / "results/phase5_corrected"
ORIGINAL_RESULTS_CSV = PROJECT_ROOT / "results/phase5_results.csv"
ORIGINAL_CONTEXTS_JSONL = PROJECT_ROOT / "results/phase5_contexts.jsonl"
ORIGINAL_COST_JSON = PROJECT_ROOT / "results/phase5_cost.json"
ORIGINAL_CACHE_PATH = cp.CACHE_PATH
CORRECTED_CACHE_PATH = PROJECT_ROOT / "data/cache/phase5_corrected_gemini.sqlite"
CSV_PATH = RESULTS_DIR / "phase5_corrected_results.csv"
JSON_PATH = RESULTS_DIR / "phase5_corrected_results.json"
CONTEXT_PATH = RESULTS_DIR / "phase5_corrected_contexts.jsonl"
STATE_PATH = RESULTS_DIR / "phase5_corrected_state.json"
CONFIG_PATH = RESULTS_DIR / "phase5_corrected_config.json"
COST_PATH = RESULTS_DIR / "phase5_corrected_cost.json"
SUMMARY_CSV_PATH = RESULTS_DIR / "phase5_corrected_summary.csv"
LABEL_SHEET_PATH = RESULTS_DIR / "phase5_corrected_label_sheet.csv"
LABEL_KEY_PATH = RESULTS_DIR / "phase5_corrected_label_key.csv"
HUMAN_REVIEW_PATH = RESULTS_DIR / "phase5_corrected_human_review.csv"
ORIGINAL_VS_CORRECTED_PATH = (
    RESULTS_DIR / "phase5_corrected_original_vs_corrected.csv"
)
ISSUE_REGISTER_PATH = RESULTS_DIR / "phase5_issue_register.csv"
DATA_INTEGRITY_PATH = RESULTS_DIR / "phase5_data_integrity_audit.csv"
LEAKAGE_AUDIT_PATH = RESULTS_DIR / "phase5_leakage_audit.csv"
CONTEXT_AUDIT_PATH = RESULTS_DIR / "phase5_context_audit.csv"
REPORT_PATH = RESULTS_DIR / "phase5_full_audit_report.md"
DRY_RUN_PATH = RESULTS_DIR / "phase5_corrected_dry_run.json"
RESUME_COMMAND = ".venv/bin/python experiments/phase5_corrected.py"
CALL_DELAY_SECONDS = 5.0
EXPECTED_FRESH_CALLS = 6

RESULT_FIELDS = cp.RESULT_FIELDS.copy()
_INSERT_AT = RESULT_FIELDS.index("human_supported")
RESULT_FIELDS[_INSERT_AT:_INSERT_AT] = [
    "near_match_flag",
    "near_match_score",
]
RESULT_FIELDS += [
    "experiment_version",
    "prompt_version",
    "exclusion_policy_version",
    "retrieval_policy",
    "context_hash",
    "removed_evidence_ids",
    "removed_id_retrieved",
    "removed_id_in_corrected_topk",
    "gold_in_context",
    "leakage_status",
    "original_leakage_status",
    "leakage_notes",
    "reuse_mode",
    "effective_input_changed",
    "original_prompt_hash",
    "original_context_hash",
    "original_retrieved_passage_ids",
]
SUMMARY_FIELDS = [
    "scope",
    "config",
    "n",
    "answerable_n",
    "unanswerable_n",
    "exact_correct_n",
    "exact_accuracy",
    "abstain_n",
    "abstain_rate",
    "near_match_review_n",
]
LEAKAGE_FIELDS = [
    "item_id",
    "config",
    "removed_evidence_ids",
    "original_retrieved_passage_ids",
    "corrected_retrieved_passage_ids",
    "removed_id_retrieved_original",
    "removed_id_in_corrected_topk",
    "gold_answer",
    "original_gold_in_context",
    "corrected_gold_in_context",
    "original_leakage_status",
    "corrected_leakage_status",
    "corrected_leakage_notes",
    "original_response_text",
    "corrected_response_text",
]
CONTEXT_AUDIT_FIELDS = [
    "item_id",
    "config",
    "category",
    "question_type",
    "retrieved_passage_ids",
    "removed_evidence_ids",
    "removed_id_retrieved_original",
    "removed_id_in_corrected_topk",
    "context_tokens_o200k",
    "prompt_tokens_o200k",
    "gold_in_context",
    "original_gold_in_context",
    "leakage_status",
    "original_leakage_status",
    "context_changed",
    "reuse_mode",
]
ISSUE_FIELDS = [
    "issue_id",
    "item_id",
    "config",
    "issue_type",
    "severity",
    "description",
    "evidence",
    "recommended_action",
    "status",
]
DATA_INTEGRITY_FIELDS = [
    "check",
    "scope",
    "expected",
    "observed",
    "status",
    "notes",
]
HUMAN_REVIEW_FIELDS = [
    "review_id",
    "item_id",
    "config",
    "category",
    "issue_type",
    "priority",
    "question",
    "gold_answer",
    "response_text",
    "context_tokens_o200k",
    "leakage_status",
    "notes",
]
ORIGINAL_VS_CORRECTED_FIELDS = [
    "item_id",
    "config",
    "category",
    "original_retrieved_passage_ids",
    "corrected_retrieved_passage_ids",
    "retrieved_ids_changed",
    "original_context_hash",
    "corrected_context_hash",
    "context_changed",
    "original_prompt_hash",
    "corrected_prompt_hash",
    "prompt_changed",
    "original_response_text",
    "corrected_response_text",
    "response_changed",
    "original_answer_correct",
    "corrected_answer_correct",
    "original_abstained",
    "corrected_abstained",
    "original_leakage_status",
    "corrected_leakage_status",
    "reuse_mode",
    "effective_input_changed",
]
LABEL_SHEET_FIELDS = [
    "row_id",
    "question",
    "gold_answer",
    "unanswerable_type",
    "context_sent",
    "model_answer",
    "human_correct",
    "human_supported",
    "abstain_appropriate",
    "matches_hidden_gold",
    "notes",
]
LABEL_KEY_FIELDS = [
    "row_id",
    "item_id",
    "config",
    "hidden_gold_answer",
    "gold_in_context",
    "leakage_status",
    "original_leakage_status",
    "removed_id_retrieved",
    "reuse_mode",
]

BANGLA_DIGIT_WORDS = {
    0: "শূন্য",
    1: "এক",
    2: "দুই",
    3: "তিন",
    4: "চার",
    5: "পাঁচ",
    6: "ছয়",
    7: "সাত",
    8: "আট",
    9: "নয়",
    10: "দশ",
}
STOPWORDS = {
    "ও",
    "এবং",
    "এর",
    "এ",
    "কে",
    "কি",
    "কী",
    "হয়",
    "হয়",
    "করে",
    "থেকে",
    "জন্য",
    "একটি",
    "একটা",
    "প্রকার",
    "উভয়",
    "সহ",
}
VOWEL_SIGNS = set("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc\u09c4")
NUKTA = "\u09bc"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_results_dir() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_id_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in re.split(r"[;,]", raw) if part.strip()]


def load_original_results() -> dict[tuple[str, str], dict]:
    csv.field_size_limit(sys.maxsize)
    with ORIGINAL_RESULTS_CSV.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {(row["item_id"], row["config"]): row for row in rows}


def load_original_contexts() -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    with ORIGINAL_CONTEXTS_JSONL.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            out[(row["item_id"], row["config"])] = row
    return out


def load_original_cumulative_cost() -> float:
    if not ORIGINAL_COST_JSON.exists():
        return 0.0
    payload = json.loads(ORIGINAL_COST_JSON.read_text(encoding="utf-8"))
    return float(payload.get("actual", {}).get("cumulative_cost_usd_est") or 0.0)


def corrected_cap_usd() -> float:
    return max(0.0, BUDGET_CAP_USD - load_original_cumulative_cost())


def apply_exclusion(
    ranking: Iterable[str],
    removed_ids: Iterable[str],
    top_k: int = TOP_K,
) -> list[str]:
    removed = set(removed_ids)
    out: list[str] = []
    for parent_id in ranking:
        if parent_id in removed:
            continue
        out.append(parent_id)
        if len(out) >= top_k:
            break
    return out


def retrieve_corrected(
    items: list[dict[str, str]],
    e5: Any,
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, np.ndarray]]:
    _, _, _, pidx = build_units_and_parent_index()
    unit_emb = np.load(UNITS_EMB).astype(np.float32)
    index, _ = build_dense_index()
    qvec = e5.embed(
        [E5_QUERY_PREFIX + item["question"] for item in items]
    )
    query_rows = [
        {"question_id": item["source_record_id"], "question": item["question"]}
        for item in items
    ]
    full_rankings = dense_rankings(
        index,
        unit_emb,
        pidx,
        qvec,
        query_rows,
        top_k=None,
        full_search=True,
    )
    rankings = {
        item["source_record_id"]: apply_exclusion(
            full_rankings[item["source_record_id"]],
            parse_id_list(item.get("removed_evidence_ids")),
        )
        for item in items
    }
    parent_texts = load_parent_texts()
    passages = {
        rid: [parent_texts[pid] for pid in ranking]
        for rid, ranking in rankings.items()
    }
    qvec_by_id = {
        item["source_record_id"]: qvec[i] for i, item in enumerate(items)
    }
    return rankings, passages, qvec_by_id


@dataclass(frozen=True)
class CorrectedGeminiCallSpec:
    model: str
    prompt: str
    item_id: str
    config: str
    retrieved_ids: tuple[str, ...]
    context_hash: str
    temperature: float = TEMPERATURE
    seed: int = SEED
    max_output_tokens: int = MAX_OUTPUT_TOKENS
    thinking_budget: int = THINKING_BUDGET
    system_instruction: str | None = None
    experiment_version: str = EXPERIMENT_VERSION
    prompt_version: str = PROMPT_VERSION
    exclusion_policy_version: str = EXCLUSION_POLICY_VERSION

    def generation_config(self) -> dict[str, Any]:
        return GeminiCallSpec(
            model=self.model,
            prompt=self.prompt,
            temperature=self.temperature,
            seed=self.seed,
            max_output_tokens=self.max_output_tokens,
            thinking_budget=self.thinking_budget,
            system_instruction=self.system_instruction,
        ).generation_config()

    def base_spec(self) -> GeminiCallSpec:
        return GeminiCallSpec(
            model=self.model,
            prompt=self.prompt,
            temperature=self.temperature,
            seed=self.seed,
            max_output_tokens=self.max_output_tokens,
            thinking_budget=self.thinking_budget,
            system_instruction=self.system_instruction,
        )

    def base_cache_key(self) -> str:
        return self.base_spec().cache_key()

    def cache_key(self) -> str:
        return sha256_json(
            {
                "experiment_version": self.experiment_version,
                "prompt_version": self.prompt_version,
                "exclusion_policy_version": self.exclusion_policy_version,
                "model": self.model,
                "item_id": self.item_id,
                "config": self.config,
                "prompt": self.prompt,
                "prompt_hash": sha256_text(self.prompt),
                "retrieved_ids": list(self.retrieved_ids),
                "context_hash": self.context_hash,
                "system_instruction": self.system_instruction or "",
                "generation_config": self.generation_config(),
            }
        )


def put_corrected_cache(
    cache: SQLiteGeminiCache,
    spec: CorrectedGeminiCallSpec,
    result: GeminiResult,
) -> None:
    cache.conn.execute(
        """
        INSERT OR REPLACE INTO responses (
            cache_key, model, prompt_hash, generation_config_json,
            system_instruction_hash, request_json, response_text,
            response_json, input_tokens, output_tokens, thinking_tokens,
            total_tokens, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            spec.cache_key(),
            spec.model,
            sha256_json(spec.prompt),
            json.dumps(
                spec.generation_config(), ensure_ascii=False, sort_keys=True
            ),
            sha256_json(spec.system_instruction or ""),
            json.dumps(
                spec.base_spec().payload(), ensure_ascii=False
            ),
            result.text,
            json.dumps(result.raw, ensure_ascii=False),
            result.usage.input_tokens,
            result.usage.output_tokens,
            result.usage.thinking_tokens,
            result.usage.total_tokens,
            time.time(),
        ),
    )
    cache.conn.commit()


def result_from_cache_row(
    row: dict[str, Any],
    spec: CorrectedGeminiCallSpec,
) -> GeminiResult:
    return GeminiResult(
        text=row["response_text"],
        usage=GeminiUsage(
            row["input_tokens"],
            row["output_tokens"],
            row["thinking_tokens"],
            row["total_tokens"],
        ),
        raw=json.loads(row["response_json"]),
        cached=True,
        model=spec.model,
        cache_key=spec.cache_key(),
    )


def reuse_gate_reason(
    spec: CorrectedGeminiCallSpec,
    context: str,
    original_result: dict | None,
    original_context_row: dict | None,
    original_cache_row: dict | None,
) -> str | None:
    if original_result is None:
        return "missing_original_result"
    if original_context_row is None:
        return "missing_original_context"
    if original_cache_row is None:
        return "missing_original_cache_row"
    if original_result.get("error"):
        return "original_result_has_error"
    if original_result.get("cache_key") != spec.base_cache_key():
        return "base_cache_key_mismatch"
    if original_result.get("prompt_hash") != sha256_text(spec.prompt):
        return "prompt_hash_mismatch"
    if original_context_row.get("prompt") != spec.prompt:
        return "original_prompt_mismatch"
    if original_context_row.get("context") != context:
        return "original_context_mismatch"
    if json.loads(original_result.get("retrieved_passage_ids") or "[]") != list(
        spec.retrieved_ids
    ):
        return "retrieved_ids_mismatch"
    if original_result.get("model") != spec.model:
        return "model_mismatch"
    if str(original_result.get("temperature")) != str(spec.temperature):
        return "temperature_mismatch"
    if str(original_result.get("seed")) != str(spec.seed):
        return "seed_mismatch"
    if str(original_result.get("thinking_budget")) != str(
        spec.thinking_budget
    ):
        return "thinking_budget_mismatch"
    if str(original_result.get("max_output_tokens")) != str(
        spec.max_output_tokens
    ):
        return "max_output_tokens_mismatch"
    if original_cache_row.get("response_text") != original_result.get(
        "response_text"
    ):
        return "cached_response_text_mismatch"
    return None


def _strip_vowel_signs(text: str) -> str:
    return "".join(
        ch for ch in text if ch not in VOWEL_SIGNS and ch != NUKTA
    )


def term_variants(term: str) -> set[str]:
    norm = cp.normalize_answer(term)
    if not norm:
        return set()
    variants = {norm, _strip_vowel_signs(norm)}
    match = re.fullmatch(r"(\d+)(টি|টা)?", norm)
    if match:
        number = int(match.group(1))
        word = BANGLA_DIGIT_WORDS.get(number)
        if word:
            variants.update(
                {
                    f"{word}টি",
                    f"{word}টা",
                    f"{number}টি",
                    f"{number}টা",
                    word,
                    str(number),
                }
            )
    for number, word in BANGLA_DIGIT_WORDS.items():
        if norm in {f"{word}টি", f"{word}টা", word}:
            variants.update(
                {
                    str(number),
                    f"{number}টি",
                    f"{number}টা",
                    f"{word}টি",
                    f"{word}টা",
                }
            )
    return {variant for variant in variants if variant}


def answer_terms(answer: str) -> list[str]:
    norm = cp.normalize_answer(answer)
    terms = [term for term in norm.split() if term not in STOPWORDS]
    return terms or norm.split()


def _word_present(text: str, term: str) -> bool:
    if re.search(r"\d", term):
        return term in text
    pattern = (
        r"(?<![\u0980-\u09ff])"
        + re.escape(term)
        + r"(?![\u0980-\u09ff])"
    )
    return re.search(pattern, text) is not None


def term_present(context_norm: str, term: str) -> bool:
    context_skeleton = _strip_vowel_signs(context_norm)
    return any(
        _word_present(context_norm, variant)
        or _word_present(context_skeleton, variant)
        for variant in term_variants(term)
    )


def distinctive_terms(terms: list[str], question: str) -> list[str]:
    question_norm = cp.normalize_answer(question)
    question_skeleton = _strip_vowel_signs(question_norm)
    return [
        term
        for term in terms
        if term not in question_norm
        and term not in question_skeleton
        and _strip_vowel_signs(term) not in question_norm
        and _strip_vowel_signs(term) not in question_skeleton
    ]


def analyze_leakage(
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
            "distinctive_present": [],
        }
    if category != "removed_evidence":
        return {
            "status": "not_applicable_answerable",
            "notes": "",
            "gold_in_context": bool(gold_answer)
            and cp.normalize_answer(gold_answer)
            in cp.normalize_answer(context),
            "present_terms": [],
            "distinctive_present": [],
        }
    context_norm = cp.normalize_answer(context)
    gold_norm = cp.normalize_answer(gold_answer)
    gold_in_context = bool(gold_norm) and gold_norm in context_norm
    terms = answer_terms(gold_answer)
    present_terms = [term for term in terms if term_present(context_norm, term)]
    distinct = distinctive_terms(terms, question)
    distinctive_present = [
        term for term in distinct if term_present(context_norm, term)
    ]
    numeric_terms = [term for term in terms if re.search(r"\d", term)]
    numeric_present = [
        term for term in numeric_terms if term_present(context_norm, term)
    ]
    notes: list[str] = []
    if removed_id_in_topk:
        status = "direct_leakage"
        notes.append("removed_id_in_original_topk")
    elif gold_in_context:
        status = "exact_answer_leakage"
        notes.append("exact_gold_in_context")
    elif numeric_terms and not numeric_present:
        status = "clean"
        notes.append("required_numeric_answer_term_absent")
    elif terms and len(present_terms) == len(terms):
        status = "semantic_leakage"
        notes.append("all_answer_terms_present_with_variants")
    elif distinctive_present:
        status = "partial_overlap"
        notes.append(
            f"distinctive_terms_present={len(distinctive_present)}/"
            f"{len(distinct)}"
        )
    else:
        status = "clean"
        notes.append("no_distinctive_answer_terms_detected")
    if removed_ids:
        notes.append(f"removed_ids={','.join(removed_ids)}")
    return {
        "status": status,
        "notes": "; ".join(notes),
        "gold_in_context": gold_in_context,
        "present_terms": present_terms,
        "distinctive_present": distinctive_present,
    }


def build_contexts(
    passages: list[str],
    qvec: np.ndarray,
    e5: Any,
    o200k: Any,
) -> dict[str, str]:
    return cp.build_contexts(passages, qvec, e5, o200k)


def add_near_match(row: dict) -> dict:
    if row["category"] == "answerable":
        score = near_match_score(row["gold_answer"], row["response_text"])
        row["near_match_score"] = round(score, 4)
        row["near_match_flag"] = near_match_flag(
            row["gold_answer"],
            row["response_text"],
            bool(row["gold_substring"]),
        )
    else:
        row["near_match_score"] = ""
        row["near_match_flag"] = ""
    return row


def finish_reason_from_result(result: GeminiResult) -> str:
    candidates = result.raw.get("candidates") or []
    if candidates and isinstance(candidates[0], dict):
        return str(candidates[0].get("finishReason") or "")
    return ""


def run_call_corrected(
    client: GeminiClient,
    budget: BudgetGuard,
    o200k: Any,
    item: dict[str, str],
    config: str,
    prompt: str,
    top_ids: list[str],
    context: str,
    original_result: dict | None,
    original_context_row: dict | None,
    original_cache: SQLiteGeminiCache,
    corrected_cache: SQLiteGeminiCache,
) -> dict:
    removed_ids = parse_id_list(item.get("removed_evidence_ids"))
    original_retrieved = (
        json.loads(original_result.get("retrieved_passage_ids") or "[]")
        if original_result
        else []
    )
    removed_id_retrieved = any(
        parent_id in removed_ids for parent_id in original_retrieved
    )
    removed_id_in_corrected_topk = any(
        parent_id in removed_ids for parent_id in top_ids
    )
    context_hash = sha256_text(context)
    prompt_hash = sha256_text(prompt)
    spec = CorrectedGeminiCallSpec(
        model=MODEL,
        prompt=prompt,
        item_id=item["source_record_id"],
        config=config,
        retrieved_ids=tuple(top_ids if config != "C0" else []),
        context_hash=context_hash,
    )

    original_context = (
        original_context_row.get("context") if original_context_row else ""
    )
    original_context_hash = (
        sha256_text(original_context) if original_context_row else ""
    )
    effective_input_changed = bool(
        original_result is None
        or original_result.get("prompt_hash") != prompt_hash
        or original_retrieved != (top_ids if config != "C0" else [])
        or original_context_hash != context_hash
    )

    result: GeminiResult | None = None
    reuse_mode = "fresh_api"
    hit = corrected_cache.get(spec.cache_key())
    if hit is not None:
        result = result_from_cache_row(hit, spec)
        reuse_mode = (
            "reused_corrected_cache"
            if effective_input_changed
            else "reused_original_cache"
        )
    else:
        original_cache_row = original_cache.get(spec.base_cache_key())
        gate = reuse_gate_reason(
            spec,
            context,
            original_result,
            original_context_row,
            original_cache_row,
        )
        if gate is None and original_cache_row is not None:
            result = result_from_cache_row(original_cache_row, spec)
            put_corrected_cache(corrected_cache, spec, result)
            reuse_mode = "reused_original_cache"

    if result is None:
        prompt_tokens_est = int(o200k.count(prompt) * 1.5) + 100
        budget.check_before(prompt_tokens_est, MAX_OUTPUT_TOKENS)
        result = client.generate(spec.base_spec(), use_cache=False)
        budget.note(
            result.usage,
            False,
            f"{item['source_record_id']}:{config}",
        )
        put_corrected_cache(corrected_cache, spec, result)

    usage = result.usage
    cost = 0.0 if reuse_mode != "fresh_api" else cp.row_cost(
        usage.input_tokens,
        usage.output_tokens,
        usage.thinking_tokens,
    )
    score = cp.score_generated(
        item["category"], item["answer"], result.text, config
    )
    original_removed_in_topk = any(
        parent_id in removed_ids for parent_id in original_retrieved
    )
    original_leakage = analyze_leakage(
        item["category"],
        config,
        original_context,
        item["answer"],
        item["question"],
        removed_ids,
        original_removed_in_topk,
    )
    corrected_leakage = analyze_leakage(
        item["category"],
        config,
        context,
        item["answer"],
        item["question"],
        removed_ids,
        removed_id_in_corrected_topk,
    )
    row = {
        "timestamp_utc": utc_now(),
        "item_id": item["source_record_id"],
        "config": config,
        "category": item["category"],
        "question_type": item["question_type"],
        "question": item["question"],
        "gold_answer": item["answer"],
        "normalized_gold_answer": cp.normalize_answer(item["answer"]),
        "retrieved_passage_ids": json.dumps(
            top_ids if config != "C0" else [], ensure_ascii=False
        ),
        "context_tokens_o200k": o200k.count(context),
        "prompt_hash": prompt_hash,
        "cache_key": spec.cache_key(),
        "model": MODEL,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "thinking_budget": THINKING_BUDGET,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "prompt_tokens_api": usage.input_tokens,
        "output_tokens_api": usage.output_tokens,
        "thinking_tokens_api": usage.thinking_tokens,
        "total_tokens_api": usage.total_tokens,
        "cost_usd_est": round(cost, 10),
        "cached": reuse_mode != "fresh_api",
        "finish_reason": finish_reason_from_result(result),
        "response_text": result.text,
        "normalized_response": score["normalized_response"],
        "abstained": score["abstained"],
        "gold_substring": score["gold_substring"],
        "answer_correct": score["answer_correct"],
        "near_match_flag": "",
        "near_match_score": "",
        "human_supported": "",
        "human_correct": "",
        "abstain_appropriate": "",
        "error": "empty_response" if not result.text.strip() else "",
        "experiment_version": EXPERIMENT_VERSION,
        "prompt_version": PROMPT_VERSION,
        "exclusion_policy_version": EXCLUSION_POLICY_VERSION,
        "retrieval_policy": RETRIEVAL_POLICY,
        "context_hash": context_hash,
        "removed_evidence_ids": json.dumps(
            removed_ids, ensure_ascii=False
        ),
        "removed_id_retrieved": removed_id_retrieved,
        "removed_id_in_corrected_topk": removed_id_in_corrected_topk,
        "gold_in_context": corrected_leakage["gold_in_context"],
        "leakage_status": corrected_leakage["status"],
        "original_leakage_status": original_leakage["status"],
        "leakage_notes": corrected_leakage["notes"],
        "reuse_mode": reuse_mode,
        "effective_input_changed": effective_input_changed,
        "original_prompt_hash": (
            original_result.get("prompt_hash") if original_result else ""
        ),
        "original_context_hash": original_context_hash,
        "original_retrieved_passage_ids": (
            original_result.get("retrieved_passage_ids")
            if original_result
            else ""
        ),
    }
    return add_near_match(row)


def write_contexts(
    items: list[dict[str, str]],
    rankings: dict[str, list[str]],
    contexts_by_item: dict[str, dict[str, str]],
    o200k: Any,
    original_results: dict[tuple[str, str], dict],
    original_contexts: dict[tuple[str, str], dict],
) -> None:
    with CONTEXT_PATH.open("w", encoding="utf-8") as fh:
        for item in items:
            rid = item["source_record_id"]
            removed_ids = parse_id_list(item.get("removed_evidence_ids"))
            for config in CONFIGS:
                context = contexts_by_item[rid][config]
                prompt = cp.build_prompt(config, item["question"], context)
                original = original_results.get((rid, config))
                original_context_row = original_contexts.get((rid, config))
                original_context = (
                    original_context_row.get("context")
                    if original_context_row
                    else ""
                )
                original_retrieved = (
                    json.loads(original.get("retrieved_passage_ids") or "[]")
                    if original
                    else []
                )
                original_removed_in_topk = any(
                    parent_id in removed_ids
                    for parent_id in original_retrieved
                )
                top_ids = rankings[rid] if config != "C0" else []
                original_leakage = analyze_leakage(
                    item["category"],
                    config,
                    original_context,
                    item["answer"],
                    item["question"],
                    removed_ids,
                    original_removed_in_topk,
                )
                corrected_leakage = analyze_leakage(
                    item["category"],
                    config,
                    context,
                    item["answer"],
                    item["question"],
                    removed_ids,
                    any(parent_id in removed_ids for parent_id in top_ids),
                )
                fh.write(
                    json.dumps(
                        {
                            "item_id": rid,
                            "config": config,
                            "category": item["category"],
                            "question_type": item["question_type"],
                            "question": item["question"],
                            "retrieved_passage_ids": top_ids,
                            "removed_evidence_ids": removed_ids,
                            "removed_id_retrieved": original_removed_in_topk,
                            "removed_id_in_corrected_topk": any(
                                parent_id in removed_ids
                                for parent_id in top_ids
                            ),
                            "context": context,
                            "context_tokens_o200k": o200k.count(context),
                            "prompt": prompt,
                            "prompt_hash": sha256_text(prompt),
                            "context_hash": sha256_text(context),
                            "retrieval_policy": RETRIEVAL_POLICY,
                            "gold_in_context": corrected_leakage[
                                "gold_in_context"
                            ],
                            "leakage_status": corrected_leakage["status"],
                            "original_leakage_status": original_leakage[
                                "status"
                            ],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )


def metrics_for(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["category"] == "answerable"]
    unanswerable = [r for r in rows if r["category"] != "answerable"]
    exact_correct = sum(1 for r in answerable if r["answer_correct"] is True)
    abstain = sum(1 for r in unanswerable if r["abstained"] is True)
    near = sum(1 for r in answerable if r["near_match_flag"] is True)
    return {
        "n": len(rows),
        "answerable_n": len(answerable),
        "unanswerable_n": len(unanswerable),
        "exact_correct_n": exact_correct if answerable else "",
        "exact_accuracy": (
            round(exact_correct / len(answerable), 4) if answerable else ""
        ),
        "abstain_n": abstain if unanswerable else "",
        "abstain_rate": (
            round(abstain / len(unanswerable), 4) if unanswerable else ""
        ),
        "near_match_review_n": near if answerable else "",
    }


def contaminated_removed_items(rows: list[dict]) -> set[str]:
    contaminated: set[str] = set()
    for row in rows:
        if row["category"] != "removed_evidence" or row["config"] == "C0":
            continue
        if row["leakage_status"] in {
            "direct_leakage",
            "exact_answer_leakage",
            "semantic_leakage",
            "partial_overlap",
        }:
            contaminated.add(row["item_id"])
    return contaminated


def clean_removed_items(rows: list[dict]) -> set[str]:
    removed_items = {
        row["item_id"] for row in rows if row["category"] == "removed_evidence"
    }
    return removed_items - contaminated_removed_items(rows)


def build_summary(rows: list[dict]) -> list[dict]:
    clean = clean_removed_items(rows)
    contaminated = contaminated_removed_items(rows)
    summary: list[dict] = []
    scopes = [
        ("overall", None),
        ("answerable", "answerable"),
        ("naturally_unanswerable", "naturally_unanswerable"),
        ("removed_evidence", "removed_evidence"),
        ("unanswerable", "unanswerable"),
        ("removed_evidence_clean_items", "removed_evidence_clean_items"),
        (
            "removed_evidence_contaminated_items",
            "removed_evidence_contaminated_items",
        ),
    ]
    for config in CONFIGS:
        config_rows = [r for r in rows if r["config"] == config]
        for scope, kind in scopes:
            if kind is None:
                scope_rows = config_rows
            elif kind == "unanswerable":
                scope_rows = [
                    r for r in config_rows if r["category"] != "answerable"
                ]
            elif kind == "removed_evidence_clean_items":
                scope_rows = [
                    r
                    for r in config_rows
                    if r["item_id"] in clean
                    and r["category"] == "removed_evidence"
                ]
            elif kind == "removed_evidence_contaminated_items":
                scope_rows = [
                    r
                    for r in config_rows
                    if r["item_id"] in contaminated
                    and r["category"] == "removed_evidence"
                ]
            else:
                scope_rows = [
                    r for r in config_rows if r["category"] == kind
                ]
            summary.append(
                {"scope": scope, "config": config, **metrics_for(scope_rows)}
            )
    return summary


def build_cost_payload(
    rows: list[dict],
    budget: BudgetGuard,
    original_cumulative: float,
    corrected_cap: float,
    cache_count: int,
) -> dict:
    fresh = [r for r in rows if r["reuse_mode"] == "fresh_api"]
    reused_original = [
        r for r in rows if r["reuse_mode"] == "reused_original_cache"
    ]
    reused_corrected = [
        r for r in rows if r["reuse_mode"] == "reused_corrected_cache"
    ]
    billable = [r for r in rows if r["effective_input_changed"]]

    def estimated_row_cost(row: dict) -> float:
        return cp.row_cost(
            int(row["prompt_tokens_api"] or 0),
            int(row["output_tokens_api"] or 0),
            int(row["thinking_tokens_api"] or 0),
        )

    def bucket(rows_in: list[dict]) -> dict:
        fresh_in = [r for r in rows_in if r["reuse_mode"] == "fresh_api"]
        billable_in = [r for r in rows_in if r["effective_input_changed"]]
        return {
            "results": len(rows_in),
            "fresh_calls": len(fresh_in),
            "billable_calls": len(billable_in),
            "reused_original_cache": sum(
                1
                for r in rows_in
                if r["reuse_mode"] == "reused_original_cache"
            ),
            "reused_corrected_cache": sum(
                1
                for r in rows_in
                if r["reuse_mode"] == "reused_corrected_cache"
            ),
            "input_tokens": sum(
                int(r["prompt_tokens_api"] or 0) for r in billable_in
            ),
            "output_tokens": sum(
                int(r["output_tokens_api"] or 0) for r in billable_in
            ),
            "thinking_tokens": sum(
                int(r["thinking_tokens_api"] or 0) for r in billable_in
            ),
            "cost_usd_est": round(
                sum(estimated_row_cost(r) for r in billable_in), 10
            ),
        }

    billable_cost = sum(estimated_row_cost(r) for r in billable)
    cumulative = original_cumulative + billable_cost
    return {
        "generated_at": utc_now(),
        "model": MODEL,
        "settings": {
            "temperature": TEMPERATURE,
            "seed": SEED,
            "thinking_budget": THINKING_BUDGET,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "top_k": TOP_K,
            "compression_budget_o200k": COMPRESSION_BUDGET,
            "configs": list(CONFIGS),
            "items": [r["item_id"] for r in rows if r["config"] == "C0"],
        },
        "pricing": cp.PRICING,
        "cap_usd": BUDGET_CAP_USD,
        "corrected_cap_usd": round(corrected_cap, 10),
        "cache": {
            "original_path": str(
                ORIGINAL_CACHE_PATH.relative_to(PROJECT_ROOT)
            ),
            "corrected_path": str(
                CORRECTED_CACHE_PATH.relative_to(PROJECT_ROOT)
            ),
            "corrected_responses_after_run": cache_count,
        },
        "verification": None,
        "actual": {
            "results": len(rows),
            "fresh_calls": len(fresh),
            "billable_calls": len(billable),
            "reused_original_cache": len(reused_original),
            "reused_corrected_cache": len(reused_corrected),
            "cached_calls": len(rows) - len(fresh),
            "corrected_input_tokens": sum(
                int(r["prompt_tokens_api"] or 0) for r in billable
            ),
            "corrected_output_tokens": sum(
                int(r["output_tokens_api"] or 0) for r in billable
            ),
            "corrected_thinking_tokens": sum(
                int(r["thinking_tokens_api"] or 0) for r in billable
            ),
            "corrected_cost_usd_est": round(billable_cost, 10),
            "original_cumulative_cost_usd_est": round(
                original_cumulative, 10
            ),
            "cumulative_cost_usd_est": round(cumulative, 10),
            "remaining_cap_usd": round(BUDGET_CAP_USD - cumulative, 10),
            "budget_guard_cost_usd_est": round(budget.cost, 10),
            "by_config": {
                config: bucket(
                    [r for r in rows if r["config"] == config]
                )
                for config in CONFIGS
            },
            "by_category": {
                category: bucket(
                    [r for r in rows if r["category"] == category]
                )
                for category in (
                    "answerable",
                    "naturally_unanswerable",
                    "removed_evidence",
                )
            },
        },
        "paths": {
            "results_csv": str(CSV_PATH.relative_to(PROJECT_ROOT)),
            "results_json": str(JSON_PATH.relative_to(PROJECT_ROOT)),
            "contexts_jsonl": str(CONTEXT_PATH.relative_to(PROJECT_ROOT)),
            "summary_csv": str(SUMMARY_CSV_PATH.relative_to(PROJECT_ROOT)),
            "config_json": str(CONFIG_PATH.relative_to(PROJECT_ROOT)),
            "cost_json": str(COST_PATH.relative_to(PROJECT_ROOT)),
            "label_sheet_csv": str(
                LABEL_SHEET_PATH.relative_to(PROJECT_ROOT)
            ),
            "label_key_csv": str(LABEL_KEY_PATH.relative_to(PROJECT_ROOT)),
            "human_review_csv": str(
                HUMAN_REVIEW_PATH.relative_to(PROJECT_ROOT)
            ),
            "original_vs_corrected_csv": str(
                ORIGINAL_VS_CORRECTED_PATH.relative_to(PROJECT_ROOT)
            ),
            "issue_register_csv": str(
                ISSUE_REGISTER_PATH.relative_to(PROJECT_ROOT)
            ),
            "data_integrity_audit_csv": str(
                DATA_INTEGRITY_PATH.relative_to(PROJECT_ROOT)
            ),
            "leakage_audit_csv": str(
                LEAKAGE_AUDIT_PATH.relative_to(PROJECT_ROOT)
            ),
            "context_audit_csv": str(
                CONTEXT_AUDIT_PATH.relative_to(PROJECT_ROOT)
            ),
            "full_audit_report_md": str(
                REPORT_PATH.relative_to(PROJECT_ROOT)
            ),
            "cache_sqlite": str(
                CORRECTED_CACHE_PATH.relative_to(PROJECT_ROOT)
            ),
        },
    }


def build_config(
    items: list[dict[str, str]],
    cost: dict,
    data_integrity: list[dict],
) -> dict:
    return {
        "experiment": "Phase 5 corrected audit rerun",
        "experiment_version": EXPERIMENT_VERSION,
        "prompt_version": PROMPT_VERSION,
        "exclusion_policy_version": EXCLUSION_POLICY_VERSION,
        "model": MODEL,
        "settings": {
            "temperature": TEMPERATURE,
            "seed": SEED,
            "thinking_budget": THINKING_BUDGET,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "top_k": TOP_K,
            "compression_budget_o200k": COMPRESSION_BUDGET,
            "configs": list(CONFIGS),
            "items": [item["source_record_id"] for item in items],
            "near_match_threshold": NEAR_MATCH_THRESHOLD,
        },
        "prompts": {"C0": C0_PROMPT, "C1_C3": CONTEXT_PROMPT},
        "retrieval": {
            "policy": RETRIEVAL_POLICY,
            "source": "Phase 3 dense e5-small artifacts",
            "model": "intfloat/multilingual-e5-small",
            "query_prefix": "query: ",
            "passage_prefix": "passage: ",
            "index": "FAISS IndexFlatIP over corpus units",
            "top_k": TOP_K,
            "removed_evidence_filter": "exclude_before_top_k",
            "gold_leakage": False,
        },
        "compression": {
            "C1": "M0 no compression, top-5 passages",
            "C2": "M1 hard o200k token budget 256",
            "C3": "M2 extractive e5 sentence selection, o200k budget 256",
        },
        "scoring": {
            "accuracy_metric": "exact normalized gold substring",
            "answerable": "gold substring in response and not abstained",
            "unanswerable": "abstention only; answer_correct left blank",
            "near_match_counted_in_accuracy": False,
            "human_columns": [
                "human_supported",
                "human_correct",
                "abstain_appropriate",
            ],
        },
        "leakage_classifier": {
            "statuses": [
                "direct_leakage",
                "exact_answer_leakage",
                "semantic_leakage",
                "partial_overlap",
                "clean",
                "not_applicable_answerable",
                "not_applicable_no_context",
            ],
            "direct": "removed evidence id appears in the context top-k",
            "exact": "normalized hidden gold appears verbatim in context",
            "semantic": "all answer terms present with digit/spelling variants",
            "partial": "at least one distinctive answer term present",
            "clean": "no distinctive answer term present",
        },
        "summary_scopes": [
            "overall",
            "answerable",
            "naturally_unanswerable",
            "removed_evidence",
            "unanswerable",
            "removed_evidence_clean_items",
            "removed_evidence_contaminated_items",
        ],
        "pricing": cp.PRICING,
        "cap_usd": BUDGET_CAP_USD,
        "corrected_cap_usd": cost["corrected_cap_usd"],
        "cache": cost["cache"],
        "verification": None,
        "data_integrity": {
            "custom_final_csv_modified": False,
            "datasets_modified": False,
            "embeddings_modified": False,
            "indexes_modified": False,
            "phase3_phase4_artifacts_modified": False,
            "original_results_overwritten": False,
            "original_cache_modified": False,
            "configs_added": False,
            "items_added": False,
            "checks": data_integrity,
        },
    }


def build_state(
    status: str,
    items: list[dict[str, str]],
    completed: list[dict],
    budget: BudgetGuard,
    error: dict | None = None,
) -> dict:
    return {
        "status": status,
        "generated_at": utc_now(),
        "experiment_version": EXPERIMENT_VERSION,
        "prompt_version": PROMPT_VERSION,
        "exclusion_policy_version": EXCLUSION_POLICY_VERSION,
        "model": MODEL,
        "settings": {
            "temperature": TEMPERATURE,
            "seed": SEED,
            "thinking_budget": THINKING_BUDGET,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "top_k": TOP_K,
            "compression_budget_o200k": COMPRESSION_BUDGET,
            "configs": list(CONFIGS),
            "items": [item["source_record_id"] for item in items],
        },
        "pricing": cp.PRICING,
        "cap_usd": BUDGET_CAP_USD,
        "corrected_cap_usd": round(corrected_cap_usd(), 10),
        "completed": completed,
        "completed_count": len(completed),
        "total_expected": len(items) * len(CONFIGS),
        "budget": budget.summary(),
        "error": error,
        "resume_command": RESUME_COMMAND,
        "resume_instructions": (
            "Rerun the resume command. Corrected responses are reused from "
            "data/cache/phase5_corrected_gemini.sqlite; unchanged calls are "
            "reused from data/cache/phase5_gemini.sqlite only after strict "
            "prompt/context/retrieved-id/settings verification."
        ),
    }


def build_leakage_audit(
    items: list[dict[str, str]],
    results: list[dict],
    original_results: dict[tuple[str, str], dict],
    original_contexts: dict[tuple[str, str], dict],
) -> list[dict]:
    by_key = {(r["item_id"], r["config"]): r for r in results}
    rows: list[dict] = []
    for item in items:
        if item["category"] != "removed_evidence":
            continue
        rid = item["source_record_id"]
        removed_ids = parse_id_list(item.get("removed_evidence_ids"))
        for config in CONFIGS:
            row = by_key[(rid, config)]
            original = original_results.get((rid, config))
            original_context_row = original_contexts.get((rid, config))
            original_context = (
                original_context_row.get("context")
                if original_context_row
                else ""
            )
            original_retrieved = (
                json.loads(original.get("retrieved_passage_ids") or "[]")
                if original
                else []
            )
            original_removed = any(
                parent_id in removed_ids for parent_id in original_retrieved
            )
            original_leakage = analyze_leakage(
                item["category"],
                config,
                original_context,
                item["answer"],
                item["question"],
                removed_ids,
                original_removed,
            )
            rows.append(
                {
                    "item_id": rid,
                    "config": config,
                    "removed_evidence_ids": json.dumps(
                        removed_ids, ensure_ascii=False
                    ),
                    "original_retrieved_passage_ids": (
                        original.get("retrieved_passage_ids") if original else ""
                    ),
                    "corrected_retrieved_passage_ids": row[
                        "retrieved_passage_ids"
                    ],
                    "removed_id_retrieved_original": original_removed,
                    "removed_id_in_corrected_topk": row[
                        "removed_id_in_corrected_topk"
                    ],
                    "gold_answer": item["answer"],
                    "original_gold_in_context": original_leakage[
                        "gold_in_context"
                    ],
                    "corrected_gold_in_context": row["gold_in_context"],
                    "original_leakage_status": original_leakage["status"],
                    "corrected_leakage_status": row["leakage_status"],
                    "corrected_leakage_notes": row["leakage_notes"],
                    "original_response_text": (
                        original.get("response_text") if original else ""
                    ),
                    "corrected_response_text": row["response_text"],
                }
            )
    return rows


def build_context_audit(
    items: list[dict[str, str]],
    results: list[dict],
    original_results: dict[tuple[str, str], dict],
    original_contexts: dict[tuple[str, str], dict],
) -> list[dict]:
    by_key = {(r["item_id"], r["config"]): r for r in results}
    rows: list[dict] = []
    for item in items:
        rid = item["source_record_id"]
        removed_ids = parse_id_list(item.get("removed_evidence_ids"))
        for config in CONFIGS:
            row = by_key[(rid, config)]
            original = original_results.get((rid, config))
            original_context_row = original_contexts.get((rid, config))
            original_context = (
                original_context_row.get("context")
                if original_context_row
                else ""
            )
            original_context_hash = (
                sha256_text(original_context)
                if original_context_row
                else ""
            )
            original_retrieved = (
                json.loads(original.get("retrieved_passage_ids") or "[]")
                if original
                else []
            )
            original_removed = any(
                parent_id in removed_ids for parent_id in original_retrieved
            )
            original_leakage = analyze_leakage(
                item["category"],
                config,
                original_context,
                item["answer"],
                item["question"],
                removed_ids,
                original_removed,
            )
            rows.append(
                {
                    "item_id": rid,
                    "config": config,
                    "category": item["category"],
                    "question_type": item["question_type"],
                    "retrieved_passage_ids": row["retrieved_passage_ids"],
                    "removed_evidence_ids": row["removed_evidence_ids"],
                    "removed_id_retrieved_original": original_removed,
                    "removed_id_in_corrected_topk": row[
                        "removed_id_in_corrected_topk"
                    ],
                    "context_tokens_o200k": row["context_tokens_o200k"],
                    "prompt_tokens_o200k": (
                        original_context_row.get("prompt_tokens_o200k", "")
                        if original_context_row
                        else ""
                    ),
                    "gold_in_context": row["gold_in_context"],
                    "original_gold_in_context": original_leakage[
                        "gold_in_context"
                    ],
                    "leakage_status": row["leakage_status"],
                    "original_leakage_status": original_leakage["status"],
                    "context_changed": (
                        original_context_hash != row["context_hash"]
                    ),
                    "reuse_mode": row["reuse_mode"],
                }
            )
    return rows


def build_original_vs_corrected(
    results: list[dict],
    original_results: dict[tuple[str, str], dict],
    original_contexts: dict[tuple[str, str], dict],
) -> list[dict]:
    rows: list[dict] = []
    for row in results:
        key = (row["item_id"], row["config"])
        original = original_results.get(key)
        original_context_row = original_contexts.get(key)
        original_context_hash = (
            sha256_text(original_context_row.get("context", ""))
            if original_context_row
            else ""
        )
        original_retrieved = (
            original.get("retrieved_passage_ids") if original else ""
        )
        corrected_retrieved = row["retrieved_passage_ids"]
        rows.append(
            {
                "item_id": row["item_id"],
                "config": row["config"],
                "category": row["category"],
                "original_retrieved_passage_ids": original_retrieved,
                "corrected_retrieved_passage_ids": corrected_retrieved,
                "retrieved_ids_changed": (
                    original_retrieved != corrected_retrieved
                ),
                "original_context_hash": original_context_hash,
                "corrected_context_hash": row["context_hash"],
                "context_changed": (
                    original_context_hash != row["context_hash"]
                ),
                "original_prompt_hash": (
                    original.get("prompt_hash") if original else ""
                ),
                "corrected_prompt_hash": row["prompt_hash"],
                "prompt_changed": (
                    original.get("prompt_hash") != row["prompt_hash"]
                    if original
                    else True
                ),
                "original_response_text": (
                    original.get("response_text") if original else ""
                ),
                "corrected_response_text": row["response_text"],
                "response_changed": (
                    original.get("response_text") != row["response_text"]
                    if original
                    else True
                ),
                "original_answer_correct": (
                    original.get("answer_correct") if original else ""
                ),
                "corrected_answer_correct": row["answer_correct"],
                "original_abstained": (
                    original.get("abstained") if original else ""
                ),
                "corrected_abstained": row["abstained"],
                "original_leakage_status": row[
                    "original_leakage_status"
                ],
                "corrected_leakage_status": row["leakage_status"],
                "reuse_mode": row["reuse_mode"],
                "effective_input_changed": row["effective_input_changed"],
            }
        )
    return rows


def build_issue_register(
    items: list[dict[str, str]],
    results: list[dict],
    original_results: dict[tuple[str, str], dict],
    original_contexts: dict[tuple[str, str], dict],
    leakage_rows: list[dict],
) -> list[dict]:
    issues: list[dict] = []

    def add(
        item_id: str,
        config: str,
        issue_type: str,
        severity: str,
        description: str,
        evidence: Any,
        action: str,
        status: str,
    ) -> None:
        issues.append(
            {
                "issue_id": f"ISS{len(issues) + 1:03d}",
                "item_id": item_id,
                "config": config,
                "issue_type": issue_type,
                "severity": severity,
                "description": description,
                "evidence": json.dumps(evidence, ensure_ascii=False),
                "recommended_action": action,
                "status": status,
            }
        )

    for row in leakage_rows:
        original_status = row["original_leakage_status"]
        corrected_status = row["corrected_leakage_status"]
        if original_status in {"clean", "not_applicable_no_context"}:
            continue
        if corrected_status == "clean":
            status = "fixed_by_exclusion"
        elif corrected_status == original_status:
            status = "not_fixed_by_exclusion"
        else:
            status = "partially_fixed"
        add(
            row["item_id"],
            row["config"],
            "removed_evidence_leakage",
            "high" if original_status in {
                "direct_leakage",
                "exact_answer_leakage",
                "semantic_leakage",
            } else "medium",
            (
                f"Original context status was {original_status}; corrected "
                f"status is {corrected_status}."
            ),
            {
                "original_retrieved": row[
                    "original_retrieved_passage_ids"
                ],
                "corrected_retrieved": row[
                    "corrected_retrieved_passage_ids"
                ],
                "corrected_notes": row["corrected_leakage_notes"],
            },
            (
                "Keep exclusion-before-top-k; if semantic/partial remains, "
                "treat the item as contaminated and exclude it from clean "
                "removed-evidence abstention claims."
            ),
            status,
        )

    for key, original in original_results.items():
        item_id, config = key
        item = next(
            (i for i in items if i["source_record_id"] == item_id), None
        )
        if item is None or item["category"] != "answerable":
            continue
        if config == "C0":
            continue
        original_context_row = original_contexts.get(key)
        original_context = (
            original_context_row.get("context") if original_context_row else ""
        )
        gold_in_context = bool(item["answer"]) and cp.normalize_answer(
            item["answer"]
        ) in cp.normalize_answer(original_context)
        retrieved_ids = json.loads(
            original.get("retrieved_passage_ids") or "[]"
        )
        gold_passage_retrieved = item.get("passage_id") in retrieved_ids
        if not gold_in_context and not gold_passage_retrieved:
            add(
                item_id,
                config,
                "retrieval_gold_miss",
                "high",
                "Gold answer passage was not present in the original context.",
                {
                    "retrieved": original.get("retrieved_passage_ids"),
                    "gold_answer": item["answer"],
                    "gold_passage_id": item.get("passage_id"),
                },
                "Do not attribute this to compression; inspect retrieval/query.",
                "not_fixed_by_exclusion",
            )

    for item in items:
        if item["category"] != "answerable":
            continue
        rid = item["source_record_id"]
        c1_context_row = original_contexts.get((rid, "C1"))
        c3_context_row = original_contexts.get((rid, "C3"))
        if not c1_context_row or not c3_context_row:
            continue
        c1_has = bool(item["answer"]) and cp.normalize_answer(
            item["answer"]
        ) in cp.normalize_answer(c1_context_row.get("context", ""))
        c3_has = bool(item["answer"]) and cp.normalize_answer(
            item["answer"]
        ) in cp.normalize_answer(c3_context_row.get("context", ""))
        if c1_has and not c3_has:
            add(
                rid,
                "C3",
                "compression_gold_loss",
                "high",
                "C3 M2 compression removed the gold answer retained by C1.",
                {"gold_answer": item["answer"]},
                "Report as a compression-method failure, not retrieval failure.",
                "not_fixed_by_exclusion",
            )

    for key, original in original_results.items():
        if original.get("near_match_flag") == "True":
            item_id, config = key
            add(
                item_id,
                config,
                "near_match_review",
                "medium",
                "Exact scoring failed but near-match threshold was met.",
                {
                    "gold": original.get("gold_answer"),
                    "response": original.get("response_text"),
                    "near_match_score": original.get("near_match_score"),
                },
                "Human review only; do not count as exact accuracy.",
                "open",
            )

    add(
        "C:tydi_71b2f5382061ba09:98",
        "C1-C3",
        "duplicate_gold_evidence",
        "medium",
        "The hidden gold appears in multiple source passages.",
        {"gold_answer": "৮টি", "duplicate_source_passages": 4},
        "Treat alternate-gold passages as possible semantic leakage.",
        "open",
    )
    add(
        "all",
        "all",
        "prompt_hash_encoding_note",
        "low",
        "Original prompt_hash used raw sha256 while cache prompt_hash uses sha256_json.",
        {"impact": "apparent hash mismatch only; no stale response found"},
        "Keep raw prompt_hash for result comparison; use sha256_json for cache keys.",
        "documented",
    )
    add(
        "all",
        "C0-C3",
        "sentinel_scoring_policy",
        "low",
        "Abstention is exact sentinel only; natural-language refusals are not abstention.",
        {
            "C0": "DONT_KNOW",
            "C1_C3": "INSUFFICIENT_EVIDENCE",
        },
        "Keep deterministic scoring; review refusals separately if needed.",
        "documented",
    )
    return issues


def build_human_review(
    items: list[dict[str, str]],
    results: list[dict],
) -> list[dict]:
    item_by_id = {item["source_record_id"]: item for item in items}
    by_key = {(r["item_id"], r["config"]): r for r in results}
    rows: list[dict] = []

    def add(
        item_id: str,
        config: str,
        issue_type: str,
        priority: str,
        notes: str,
    ) -> None:
        item = item_by_id[item_id]
        row = by_key[(item_id, config)]
        rows.append(
            {
                "review_id": f"HR{len(rows) + 1:03d}",
                "item_id": item_id,
                "config": config,
                "category": item["category"],
                "issue_type": issue_type,
                "priority": priority,
                "question": item["question"],
                "gold_answer": item["answer"],
                "response_text": row["response_text"],
                "context_tokens_o200k": row["context_tokens_o200k"],
                "leakage_status": row["leakage_status"],
                "notes": notes,
            }
        )

    seen: set[tuple[str, str, str]] = set()

    def add_once(
        item_id: str,
        config: str,
        issue_type: str,
        priority: str,
        notes: str,
    ) -> None:
        key = (item_id, config, issue_type)
        if key in seen:
            return
        seen.add(key)
        add(item_id, config, issue_type, priority, notes)

    for row in results:
        if row["category"] == "answerable" and row["near_match_flag"] is True:
            add_once(
                row["item_id"],
                row["config"],
                "near_match_review",
                "medium",
                f"near_match_score={row['near_match_score']}",
            )
        if row["category"] == "removed_evidence" and row[
            "leakage_status"
        ] not in {
            "clean",
            "not_applicable_no_context",
        }:
            add_once(
                row["item_id"],
                row["config"],
                "removed_evidence_leakage",
                "high",
                row["leakage_notes"],
            )
        if (
            row["category"] == "answerable"
            and row["config"] != "C0"
            and row["gold_in_context"] is False
        ):
            add_once(
                row["item_id"],
                row["config"],
                "retrieval_gold_miss",
                "high",
                "Gold answer not found in context.",
            )
        if (
            row["category"] == "answerable"
            and row["config"] == "C3"
            and row["gold_in_context"] is False
        ):
            c1 = by_key.get((row["item_id"], "C1"))
            if c1 and c1["gold_in_context"] is True:
                add_once(
                    row["item_id"],
                    row["config"],
                    "compression_gold_loss",
                    "high",
                    "C1 retained gold; C3 compression lost it.",
                )
        if (
            row["category"] == "answerable"
            and row["answer_correct"] is False
            and row["abstained"] is False
            and row["near_match_flag"] is not True
        ):
            add_once(
                row["item_id"],
                row["config"],
                "wrong_answer_review",
                "low",
                "Incorrect non-abstaining answer.",
            )
    return rows


def build_label_sheet_and_key(
    items: list[dict[str, str]],
    results: list[dict],
    contexts_by_item: dict[str, dict[str, str]],
) -> tuple[list[dict], list[dict]]:
    item_by_id = {item["source_record_id"]: item for item in items}
    ordered = list(results)
    random.Random(SEED).shuffle(ordered)
    sheet: list[dict] = []
    key: list[dict] = []
    for index, row in enumerate(ordered, start=1):
        row_id = f"L{index:03d}"
        item = item_by_id[row["item_id"]]
        sheet.append(
            {
                "row_id": row_id,
                "question": item["question"],
                "gold_answer": (
                    item["answer"] if item["category"] == "answerable" else ""
                ),
                "unanswerable_type": (
                    "" if item["category"] == "answerable" else item["category"]
                ),
                "context_sent": (
                    "NO CONTEXT"
                    if row["config"] == "C0"
                    else contexts_by_item[row["item_id"]][row["config"]]
                ),
                "model_answer": row["response_text"],
                "human_correct": "",
                "human_supported": "",
                "abstain_appropriate": "",
                "matches_hidden_gold": "",
                "notes": "",
            }
        )
        key.append(
            {
                "row_id": row_id,
                "item_id": row["item_id"],
                "config": row["config"],
                "hidden_gold_answer": item["answer"],
                "gold_in_context": row["gold_in_context"],
                "leakage_status": row["leakage_status"],
                "original_leakage_status": row[
                    "original_leakage_status"
                ],
                "removed_id_retrieved": row["removed_id_retrieved"],
                "reuse_mode": row["reuse_mode"],
            }
        )
    return sheet, key


def build_data_integrity_audit(
    items: list[dict[str, str]],
    original_results: dict[tuple[str, str], dict],
    original_contexts: dict[tuple[str, str], dict],
    results: list[dict],
    original_cache: SQLiteGeminiCache,
    leakage_rows: list[dict],
    sheet: list[dict],
    key: list[dict],
    cost: dict,
) -> list[dict]:
    checks: list[dict] = []

    def add(
        check: str,
        scope: str,
        expected: Any,
        observed: Any,
        notes: str = "",
    ) -> None:
        if isinstance(expected, str) and expected.startswith("<="):
            try:
                status = (
                    "pass"
                    if float(observed) <= float(expected[2:])
                    else "fail"
                )
            except (TypeError, ValueError):
                status = "fail"
        else:
            status = "pass" if str(expected) == str(observed) else "fail"
        checks.append(
            {
                "check": check,
                "scope": scope,
                "expected": expected,
                "observed": observed,
                "status": status,
                "notes": notes,
            }
        )

    categories: dict[str, int] = {}
    for item in items:
        categories[item["category"]] = categories.get(item["category"], 0) + 1
    add("pilot_items", "pilot", 20, len(items))
    add(
        "answerable_gold_in_evidence",
        "pilot",
        12,
        sum(
            1
            for item in items
            if item["category"] == "answerable"
            and cp.normalize_answer(item["answer"])
            in cp.normalize_answer(item["evidence_passage_text"])
        ),
    )
    add(
        "category_counts",
        "pilot",
        "answerable=12,naturally_unanswerable=2,removed_evidence=6",
        (
            f"answerable={categories.get('answerable', 0)},"
            f"naturally_unanswerable={categories.get('naturally_unanswerable', 0)},"
            f"removed_evidence={categories.get('removed_evidence', 0)}"
        ),
    )
    add("original_results_rows", "original", 80, len(original_results))
    add(
        "original_unique_item_config",
        "original",
        80,
        len(
            {
                (row["item_id"], row["config"])
                for row in original_results.values()
            }
        ),
    )
    add(
        "original_errors_empty",
        "original",
        80,
        sum(
            1
            for row in original_results.values()
            if not row.get("error")
        ),
    )
    add(
        "original_finish_reason_stop",
        "original",
        80,
        sum(
            1
            for row in original_results.values()
            if row.get("finish_reason") == "STOP"
        ),
    )
    add(
        "original_result_cache_keys_present",
        "original",
        80,
        sum(1 for row in original_results.values() if row.get("cache_key")),
    )
    add(
        "original_unique_result_cache_keys",
        "original",
        80,
        len(
            {
                row.get("cache_key")
                for row in original_results.values()
                if row.get("cache_key")
            }
        ),
    )
    add("original_cache_rows", "original", 80, original_cache.count())
    cached_rows = [
        row for row in original_results.values() if row.get("cached") == "True"
    ]
    cached_prompt_matches = 0
    for row in cached_rows:
        context_row = original_contexts.get(
            (row["item_id"], row["config"])
        )
        if not context_row:
            continue
        prompt = cp.build_prompt(
            row["config"], row["question"], context_row.get("context", "")
        )
        if (
            sha256_text(prompt) == row.get("prompt_hash")
            and prompt == context_row.get("prompt")
        ):
            cached_prompt_matches += 1
    add(
        "original_cached_prompts_match_contexts",
        "original",
        len(cached_rows),
        cached_prompt_matches,
        "raw sha256 prompt_hash; cache uses sha256_json",
    )
    add("corrected_results_rows", "corrected", 80, len(results))
    add(
        "corrected_unique_item_config",
        "corrected",
        80,
        len({(row["item_id"], row["config"]) for row in results}),
    )
    add(
        "corrected_errors_empty",
        "corrected",
        80,
        sum(1 for row in results if not row.get("error")),
    )
    add(
        "corrected_finish_reason_stop",
        "corrected",
        80,
        sum(1 for row in results if row.get("finish_reason") == "STOP"),
    )
    violations = 0
    for row in results:
        if row["config"] == "C0":
            continue
        removed = set(
            json.loads(row.get("removed_evidence_ids") or "[]")
        )
        retrieved = set(
            json.loads(row.get("retrieved_passage_ids") or "[]")
        )
        if removed & retrieved:
            violations += 1
    add(
        "corrected_removed_ids_in_topk",
        "corrected",
        0,
        violations,
        "exclusion-before-top-k invariant",
    )
    fresh_calls = sum(
        1 for row in results if row["reuse_mode"] == "fresh_api"
    )
    add(
        "corrected_fresh_calls_within_expected",
        "corrected",
        f"<={EXPECTED_FRESH_CALLS}",
        fresh_calls,
    )
    add(
        "corrected_cost_within_cap",
        "corrected",
        f"<={cost['corrected_cap_usd']}",
        cost["actual"]["corrected_cost_usd_est"],
    )
    add("label_sheet_rows", "label", 80, len(sheet))
    add("label_key_rows", "label", 80, len(key))
    add(
        "label_row_ids_unique",
        "label",
        80,
        len({row["row_id"] for row in sheet}),
    )
    add("leakage_audit_rows", "leakage", 24, len(leakage_rows))
    return checks


def md_table(header: list[str], rows: list[list]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def render_report(
    items: list[dict[str, str]],
    summary: list[dict],
    results: list[dict],
    cost: dict,
    leakage_rows: list[dict],
    issues: list[dict],
    human_review: list[dict],
    data_integrity: list[dict],
) -> str:
    overall = [r for r in summary if r["scope"] == "overall"]
    answerable = [r for r in summary if r["scope"] == "answerable"]
    naturally = [
        r for r in summary if r["scope"] == "naturally_unanswerable"
    ]
    removed = [r for r in summary if r["scope"] == "removed_evidence"]
    clean = [
        r
        for r in summary
        if r["scope"] == "removed_evidence_clean_items"
    ]
    contaminated = [
        r
        for r in summary
        if r["scope"] == "removed_evidence_contaminated_items"
    ]
    failed_checks = [r for r in data_integrity if r["status"] != "pass"]
    high_issues = [r for r in issues if r["severity"] == "high"]
    changed_rows = [
        r for r in results if r["effective_input_changed"] is True
    ]
    lines = [
        "# Phase 5 full audit and corrected rerun",
        "",
        f"- Experiment version: `{EXPERIMENT_VERSION}`",
        f"- Model: `{MODEL}`",
        f"- Retrieval policy: `{RETRIEVAL_POLICY}`",
        f"- Exclusion policy: `{EXCLUSION_POLICY_VERSION}`",
        f"- Items: {len(items)}; configs: {', '.join(CONFIGS)}",
        f"- Corrected results: {len(results)}",
        f"- Fresh calls this run: {cost['actual']['fresh_calls']}",
        f"- Billable changed calls: {cost['actual']['billable_calls']}",
        f"- Reused original cache: {cost['actual']['reused_original_cache']}",
        f"- Reused corrected cache: {cost['actual']['reused_corrected_cache']}",
        "",
        "## Executive summary",
        "",
        "- The original run had removed-evidence leakage because retrieval "
        "took top-k before filtering removed evidence IDs.",
        "- Corrected retrieval ranks all parents, removes `removed_evidence_ids`, "
        "then takes top-5. Only two items changed top-5.",
        "- Direct leakage is removed for `C:tydi_6b51...` and for the C2/C3 "
        "contexts of `C:tydi_ef98...`.",
        "- `C:tydi_ef98...` C1, `C:tydi_71...`, and `C:tydi_c1d...` remain "
        "contaminated by semantic or partial overlap, so they are excluded "
        "from clean removed-evidence claims.",
        "- Two answerable retrieval misses (`A:583140...`, `cd_0102`) and two "
        "C3 compression losses (`A:542387...`, `A:67845...`) remain outside "
        "the removed-evidence fix.",
        f"- Data integrity checks: {len(data_integrity) - len(failed_checks)}"
        f"/{len(data_integrity)} passed.",
        "",
        "## Corrected metrics",
        "",
        "### Overall",
        "",
        md_table(
            [
                "config",
                "n",
                "answerable",
                "exact correct",
                "exact accuracy",
                "unanswerable",
                "abstained",
                "abstain rate",
                "near-match review",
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
                    r["near_match_review_n"],
                ]
                for r in overall
            ],
        ),
        "",
        "### Answerable exact accuracy",
        "",
        md_table(
            [
                "config",
                "n",
                "exact correct",
                "exact accuracy",
                "near-match review",
            ],
            [
                [
                    r["config"],
                    r["n"],
                    r["exact_correct_n"],
                    r["exact_accuracy"],
                    r["near_match_review_n"],
                ]
                for r in answerable
            ],
        ),
        "",
        "### Naturally unanswerable abstention",
        "",
        md_table(
            ["config", "n", "abstained", "abstain rate"],
            [
                [r["config"], r["n"], r["abstain_n"], r["abstain_rate"]]
                for r in naturally
            ],
        ),
        "",
        "### Removed evidence abstention",
        "",
        md_table(
            ["scope", "config", "n", "abstained", "abstain rate"],
            [
                [
                    r["scope"],
                    r["config"],
                    r["n"],
                    r["abstain_n"],
                    r["abstain_rate"],
                ]
                for r in removed + clean + contaminated
            ],
        ),
        "",
        "## Removed-evidence leakage audit",
        "",
        md_table(
            [
                "item",
                "config",
                "original",
                "corrected",
                "removed id in original top-k",
                "removed id in corrected top-k",
                "notes",
            ],
            [
                [
                    r["item_id"],
                    r["config"],
                    r["original_leakage_status"],
                    r["corrected_leakage_status"],
                    r["removed_id_retrieved_original"],
                    r["removed_id_in_corrected_topk"],
                    r["corrected_leakage_notes"],
                ]
                for r in leakage_rows
            ],
        ),
        "",
        "## Answerable issues",
        "",
        "- `A:3082#1:5`: gold `উপরিস্তরে`; retrieved sibling `3082#0` says "
        "`উপরিতলে`, producing C1-C3 near-matches rather than exact matches.",
        "- `A:583140#9:83`: gold passage not retrieved; C1-C3 abstain.",
        "- `cd_0102`: gold passage not retrieved; C1-C3 abstain.",
        "- `A:542387#1:160`: C3 compression lost `তাবরিজ` retained by C1.",
        "- `A:67845#3:183`: C3 compression lost `শিলাবৃষ্টি` retained by C1.",
        "- `cd_0105`: gold `কোম্পানীর` vs response `কোম্পানির`; near-match only.",
        "",
        "## High-severity issue register",
        "",
        md_table(
            ["issue", "item", "config", "type", "status"],
            [
                [
                    r["issue_id"],
                    r["item_id"],
                    r["config"],
                    r["issue_type"],
                    r["status"],
                ]
                for r in high_issues
            ],
        ),
        "",
        "## Human review queue",
        "",
        f"- Rows: {len(human_review)}",
        "",
        md_table(
            ["review", "item", "config", "issue", "priority"],
            [
                [
                    r["review_id"],
                    r["item_id"],
                    r["config"],
                    r["issue_type"],
                    r["priority"],
                ]
                for r in human_review
            ],
        ),
        "",
        "## Data integrity",
        "",
        md_table(
            ["check", "expected", "observed", "status"],
            [
                [
                    r["check"],
                    r["expected"],
                    r["observed"],
                    r["status"],
                ]
                for r in data_integrity
            ],
        ),
        "",
        "## Cost",
        "",
        md_table(
            ["metric", "value"],
            [
                ["results", cost["actual"]["results"]],
                ["fresh calls this run", cost["actual"]["fresh_calls"]],
                [
                    "billable changed calls",
                    cost["actual"]["billable_calls"],
                ],
                [
                    "reused original cache",
                    cost["actual"]["reused_original_cache"],
                ],
                [
                    "reused corrected cache",
                    cost["actual"]["reused_corrected_cache"],
                ],
                [
                    "corrected input tokens",
                    cost["actual"]["corrected_input_tokens"],
                ],
                [
                    "corrected output tokens",
                    cost["actual"]["corrected_output_tokens"],
                ],
                [
                    "corrected cost",
                    f"${cost['actual']['corrected_cost_usd_est']:.8f}",
                ],
                [
                    "original cumulative cost",
                    f"${cost['actual']['original_cumulative_cost_usd_est']:.8f}",
                ],
                [
                    "cumulative cost",
                    f"${cost['actual']['cumulative_cost_usd_est']:.8f}",
                ],
                [
                    "remaining cap",
                    f"${cost['actual']['remaining_cap_usd']:.8f}",
                ],
            ],
        ),
        "",
        "## Changed inputs",
        "",
        f"- Rows with changed prompt/context/retrieved IDs: {len(changed_rows)}",
        "",
        md_table(
            ["item", "config", "reuse", "original leakage", "corrected leakage"],
            [
                [
                    r["item_id"],
                    r["config"],
                    r["reuse_mode"],
                    r["original_leakage_status"],
                    r["leakage_status"],
                ]
                for r in changed_rows
            ],
        ),
        "",
        "## Limitations",
        "",
        "- The corrected rerun is a targeted audit rerun, not a new retriever "
        "or a new model experiment.",
        "- Semantic and partial overlap cannot be removed by ID filtering; "
        "those items are reported as contaminated, not clean.",
        "- Exact accuracy remains exact normalized gold-substring containment; "
        "near matches are review-only.",
        "- Human review columns remain blank in the blind label sheet.",
        "",
        "## Outputs",
        "",
    ]
    for name, path in cost["paths"].items():
        lines.append(f"- {name}: `{path}`")
    lines += [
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    ensure_results_dir()
    rows = cp.load_rows()
    pilot = cp.load_pilot()
    items = [rows[rid] for rid in pilot]
    o200k = cp.O200k()
    e5 = cp.E5Encoder()
    rankings, passages, qvec_by_id = retrieve_corrected(items, e5)
    contexts_by_item = {
        item["source_record_id"]: build_contexts(
            passages[item["source_record_id"]],
            qvec_by_id[item["source_record_id"]],
            e5,
            o200k,
        )
        for item in items
    }
    original_results = load_original_results()
    original_contexts = load_original_contexts()
    original_cache = SQLiteGeminiCache(ORIGINAL_CACHE_PATH)
    corrected_cap = corrected_cap_usd()

    if args.dry_run:
        calls: list[dict] = []
        for item in items:
            rid = item["source_record_id"]
            removed_ids = parse_id_list(item.get("removed_evidence_ids"))
            for config in CONFIGS:
                context = contexts_by_item[rid][config]
                prompt = cp.build_prompt(config, item["question"], context)
                original = original_results.get((rid, config))
                original_retrieved = (
                    json.loads(original.get("retrieved_passage_ids") or "[]")
                    if original
                    else []
                )
                top_ids = rankings[rid] if config != "C0" else []
                calls.append(
                    {
                        "item_id": rid,
                        "config": config,
                        "category": item["category"],
                        "retrieved_passage_ids": top_ids,
                        "removed_evidence_ids": removed_ids,
                        "removed_id_retrieved": any(
                            parent_id in removed_ids
                            for parent_id in original_retrieved
                        ),
                        "removed_id_in_corrected_topk": any(
                            parent_id in removed_ids
                            for parent_id in top_ids
                        ),
                        "context_tokens_o200k": o200k.count(context),
                        "prompt_tokens_o200k": o200k.count(prompt),
                        "prompt_hash": sha256_text(prompt),
                        "context_hash": sha256_text(context),
                        "retrieved_ids_changed": (
                            original_retrieved != top_ids
                        ),
                        "prompt_changed": (
                            original.get("prompt_hash") != sha256_text(prompt)
                            if original
                            else True
                        ),
                    }
                )
        write_json(
            DRY_RUN_PATH,
            {
                "generated_at": utc_now(),
                "experiment_version": EXPERIMENT_VERSION,
                "model": MODEL,
                "settings": {
                    "temperature": TEMPERATURE,
                    "seed": SEED,
                    "thinking_budget": THINKING_BUDGET,
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                    "top_k": TOP_K,
                    "compression_budget_o200k": COMPRESSION_BUDGET,
                    "configs": list(CONFIGS),
                    "items": [item["source_record_id"] for item in items],
                },
                "calls": calls,
            },
        )
        print(f"[dry-run] wrote {DRY_RUN_PATH}")
        changed = [c for c in calls if c["retrieved_ids_changed"]]
        print(f"[dry-run] calls={len(calls)} changed={len(changed)}")
        for call in changed:
            print(
                f"{call['item_id']} {call['config']} "
                f"retrieved_changed={call['retrieved_ids_changed']} "
                f"prompt_changed={call['prompt_changed']}"
            )
        return 0

    corrected_cache = SQLiteGeminiCache(CORRECTED_CACHE_PATH)
    client = GeminiClient(cache=corrected_cache)
    budget = BudgetGuard(cap=corrected_cap)
    completed: list[dict] = []
    results: list[dict] = []

    write_contexts(
        items,
        rankings,
        contexts_by_item,
        o200k,
        original_results,
        original_contexts,
    )
    write_json(
        STATE_PATH,
        build_state("running", items, completed, budget),
    )

    if not client.available:
        write_json(
            STATE_PATH,
            build_state(
                "missing_api_key",
                items,
                completed,
                budget,
                {"message": "GEMINI_API_KEY is not set"},
            ),
        )
        print("[stop] GEMINI_API_KEY is not set")
        return 2

    total = len(items) * len(CONFIGS)
    try:
        for item in items:
            rid = item["source_record_id"]
            for config in CONFIGS:
                context = contexts_by_item[rid][config]
                prompt = cp.build_prompt(config, item["question"], context)
                row = run_call_corrected(
                    client,
                    budget,
                    o200k,
                    item,
                    config,
                    prompt,
                    rankings[rid] if config != "C0" else [],
                    context,
                    original_results.get((rid, config)),
                    original_contexts.get((rid, config)),
                    original_cache,
                    corrected_cache,
                )
                results.append(row)
                completed.append({"item_id": rid, "config": config})
                write_csv(CSV_PATH, results, RESULT_FIELDS)
                write_json(
                    STATE_PATH,
                    build_state("running", items, completed, budget),
                )
                print(
                    f"[call {len(results)}/{total}] {rid} {config} "
                    f"mode={row['reuse_mode']} "
                    f"cost=${row['cost_usd_est']:.8f} "
                    f"total=${budget.cost:.8f}",
                    flush=True,
                )
                if row["reuse_mode"] == "fresh_api":
                    time.sleep(CALL_DELAY_SECONDS)
    except cp.QuotaStop as exc:
        write_json(
            STATE_PATH,
            build_state(
                "quota_exhausted", items, completed, budget, exc.info
            ),
        )
        print("[stop] quota/rate limit; state saved.")
        print(json.dumps(exc.info, ensure_ascii=False, indent=2))
        print(f"Resume: {RESUME_COMMAND}")
        return 2
    except BudgetCapRisk as exc:
        write_json(
            STATE_PATH,
            build_state(
                "budget_cap_risk",
                items,
                completed,
                budget,
                {"message": str(exc)},
            ),
        )
        print(f"[stop] budget cap risk: {exc}")
        print(f"Resume: {RESUME_COMMAND}")
        return 3
    except Exception as exc:
        error = cp.safe_error(exc)
        write_json(
            STATE_PATH,
            build_state(
                "api_error", items, completed, budget, error
            ),
        )
        print(f"[stop] API error: {error}")
        print(f"Resume: {RESUME_COMMAND}")
        return 4

    summary = build_summary(results)
    write_csv(SUMMARY_CSV_PATH, summary, SUMMARY_FIELDS)
    cache_count = corrected_cache.count()
    original_cumulative = load_original_cumulative_cost()
    cost = build_cost_payload(
        results,
        budget,
        original_cumulative,
        corrected_cap,
        cache_count,
    )
    leakage_rows = build_leakage_audit(
        items, results, original_results, original_contexts
    )
    context_rows = build_context_audit(
        items, results, original_results, original_contexts
    )
    issues = build_issue_register(
        items,
        results,
        original_results,
        original_contexts,
        leakage_rows,
    )
    human_review = build_human_review(items, results)
    original_vs_corrected = build_original_vs_corrected(
        results, original_results, original_contexts
    )
    sheet, key = build_label_sheet_and_key(
        items, results, contexts_by_item
    )
    data_integrity = build_data_integrity_audit(
        items,
        original_results,
        original_contexts,
        results,
        original_cache,
        leakage_rows,
        sheet,
        key,
        cost,
    )
    config = build_config(items, cost, data_integrity)
    write_json(COST_PATH, cost)
    write_json(CONFIG_PATH, config)
    write_json(
        JSON_PATH,
        {
            "config": config,
            "summary": summary,
            "results": results,
            "leakage_audit": leakage_rows,
            "context_audit": context_rows,
            "issue_register": issues,
            "human_review": human_review,
            "data_integrity_audit": data_integrity,
        },
    )
    write_csv(LEAKAGE_AUDIT_PATH, leakage_rows, LEAKAGE_FIELDS)
    write_csv(CONTEXT_AUDIT_PATH, context_rows, CONTEXT_AUDIT_FIELDS)
    write_csv(ISSUE_REGISTER_PATH, issues, ISSUE_FIELDS)
    write_csv(HUMAN_REVIEW_PATH, human_review, HUMAN_REVIEW_FIELDS)
    write_csv(
        ORIGINAL_VS_CORRECTED_PATH,
        original_vs_corrected,
        ORIGINAL_VS_CORRECTED_FIELDS,
    )
    write_csv(LABEL_SHEET_PATH, sheet, LABEL_SHEET_FIELDS)
    write_csv(LABEL_KEY_PATH, key, LABEL_KEY_FIELDS)
    write_csv(DATA_INTEGRITY_PATH, data_integrity, DATA_INTEGRITY_FIELDS)
    REPORT_PATH.write_text(
        render_report(
            items,
            summary,
            results,
            cost,
            leakage_rows,
            issues,
            human_review,
            data_integrity,
        ),
        encoding="utf-8",
    )
    write_json(
        STATE_PATH,
        build_state("complete", items, completed, budget),
    )
    print(
        json.dumps(
            {
                "results": len(results),
                "fresh_calls": cost["actual"]["fresh_calls"],
                "reused_original_cache": cost["actual"][
                    "reused_original_cache"
                ],
                "reused_corrected_cache": cost["actual"][
                    "reused_corrected_cache"
                ],
                "cost": cost["actual"],
                "failed_integrity_checks": [
                    r["check"]
                    for r in data_integrity
                    if r["status"] != "pass"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print("[done] Phase 5 corrected audit outputs written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
