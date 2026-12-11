"""Telugu second-language test for the MDPI compression study."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import random
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
BANGLA_ROOT = REPO_ROOT / "bangla-rag"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(BANGLA_ROOT))

os.environ.setdefault(
    "HF_HOME", str(BANGLA_ROOT / "data" / "cache" / "huggingface")
)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(BANGLA_ROOT / ".env")

from common import (  # noqa: E402
    OUT_ROOT,
    DailyQuotaExceeded,
    append_jsonl,
    read_json,
    read_jsonl,
    sha256_text,
    utc_now,
    write_json,
)
from clients import GeminiCaller, RawCache  # noqa: E402
from finalize_revision import RESAMPLES, SEED as FINALIZE_SEED, rate  # noqa: E402
from src.batch2_gemini import parse_json_text, parse_usage  # noqa: E402
from src.compression import contains_answer, m1_hard_budget  # noqa: E402
from src.phase5_eval import C0_PROMPT, CONTEXT_PROMPT, normalize_answer  # noqa: E402
from src.tokenizers import (  # noqa: E402
    GeminiCounter,
    QwenCounter,
    TiktokenCounter,
    compute_fertility,
    load_flores_pairs,
)

RAW = BANGLA_ROOT / "data" / "raw"
PROCESSED = BANGLA_ROOT / "data" / "processed"
HF_CACHE = BANGLA_ROOT / "data" / "cache" / "huggingface"
HF_REPO = "google-research-datasets/tydiqa"
FLORES_TAR = RAW / "flores200_dataset.tar.gz"
FLORES_ROOT = RAW / "flores200_dataset"
TYDI_SECONDARY = RAW / "tydiqa_goldp"
PRIMARY_CACHE = RAW / "tydiqa_primary"
BANGLA_FERTILITY = BANGLA_ROOT / "results" / "phase1_fertility_summary.csv"
SUMMARY_PATH = OUT_ROOT / "second_language_summary.json"
PLAN_PATH = OUT_ROOT / "second_language_plan.json"
CHECKPOINT_DIR = OUT_ROOT / "second_language_checkpoints"
GENERATION_PATH = CHECKPOINT_DIR / "generations.jsonl"
JUDGE_PATH = CHECKPOINT_DIR / "judges.jsonl"
JUDGE_PROMPT_PATH = (
    REPO_ROOT
    / "results"
    / "judge_validation"
    / "model_judge_v1"
    / "judge_prompt_FROZEN.md"
)
JUDGE_CONFIG_PATH = (
    REPO_ROOT / "results" / "judge_validation" / "model_judge_v1" / "judge_config.json"
)
PROMPT_TEMPLATES_PATH = REPO_ROOT / "results" / "final_run" / "hash_checks" / "prompt_templates.json"
EXPECTED_JUDGE_SHA256 = (
    "8b1457fc6f396e158274aa69716a3b28357e35706dd51158c3f58da45b2f2607"
)
GEN_MODEL = "gemini-3.1-flash-lite"
JUDGE_MODEL = "gemini-3.5-flash-lite"
GEN_MAX_OUTPUT_TOKENS = 512
JUDGE_MAX_OUTPUT_TOKENS = 256
E5_MODEL = "intfloat/multilingual-e5-small"
E5_QUERY_PREFIX = "query: "
E5_PASSAGE_PREFIX = "passage: "
ARMS = ("C0", "dense_top5", "M1_B512")
M1_BUDGET = 512
TOP_K = 10
MAX_ROW_ATTEMPTS = 3

JUDGE_EXPECTED = {
    "correct": {"yes", "partly", "no", "abstained"},
    "supported": {"yes", "partly", "no", "n/a"},
    "abstain_appropriate": {"yes", "no", "n/a"},
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def latest_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        call_id = row.get("call_id")
        if call_id:
            latest[str(call_id)] = row
    return list(latest.values())


def call_id_for(arm_id: str, item_id: str, kind: str) -> str:
    return f"second_language|{arm_id}|{item_id}|{kind}"


def load_secondary_rows(split: str) -> list[dict[str, Any]]:
    path = TYDI_SECONDARY / f"{split}.parquet"
    import pyarrow.parquet as pq

    rows = pq.read_table(path).to_pylist()
    return [row for row in rows if str(row.get("id") or "").startswith("telugu-")]


def primary_task_paths(split: str) -> list[Path]:
    matches = sorted(
        Path(path)
        for path in glob.glob(
            str(
                HF_CACHE
                / "datasets--google-research-datasets--tydiqa"
                / "snapshots"
                / "*"
                / "primary_task"
                / f"{split}-*.parquet"
            )
        )
    )
    if matches:
        return matches
    local = sorted(PRIMARY_CACHE.glob(f"{split}-*.parquet"))
    if local:
        return local

    from huggingface_hub import hf_hub_download, list_repo_files

    if split == "validation":
        names = ["primary_task/validation-00000-of-00001.parquet"]
    else:
        names = sorted(
            name
            for name in list_repo_files(HF_REPO, repo_type="dataset")
            if name.startswith(f"primary_task/{split}-") and name.endswith(".parquet")
        )
    if not names:
        raise FileNotFoundError(f"no primary_task {split} parquet files found")
    return [
        Path(
            hf_hub_download(
                HF_REPO,
                name,
                repo_type="dataset",
                cache_dir=str(HF_CACHE),
            )
        )
        for name in names
    ]


def load_primary_rows(split: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    rows: list[dict[str, Any]] = []
    for path in primary_task_paths(split):
        for row in pq.read_table(path).to_pylist():
            if str(row.get("language") or "") == "telugu":
                rows.append(row)
    return rows


def passage_from_primary_row(row: dict[str, Any]) -> str:
    candidates = row.get("passage_answer_candidates") or {}
    starts = list(candidates.get("plaintext_start_byte") or [])
    ends = list(candidates.get("plaintext_end_byte") or [])
    document = str(row.get("document_plaintext") or "")
    document_bytes = document.encode("utf-8")
    for start, end in zip(starts, ends):
        if start is None or end is None or int(end) <= int(start):
            continue
        try:
            piece = document_bytes[int(start) : int(end)].decode("utf-8")
        except UnicodeDecodeError:
            piece = document_bytes[int(start) : int(end)].decode(
                "utf-8", errors="ignore"
            )
        piece = piece.strip()
        if len(piece) >= 40:
            return piece
    return document[:4000].strip()


def primary_unanswerable(row: dict[str, Any], index: int) -> bool:
    annotations = row.get("annotations") or {}
    candidates = [
        int(value)
        for value in (annotations.get("passage_answer_candidate_index") or [])
        if value is not None
    ]
    starts = [
        int(value)
        for value in (annotations.get("minimal_answers_start_byte") or [])
        if value is not None
    ]
    if not candidates and not starts:
        return False
    return all(value == -1 for value in candidates + starts)


def answerable_item(row: dict[str, Any]) -> dict[str, Any]:
    answers = list((row.get("answers") or {}).get("text") or [])
    question = str(row.get("question") or "").strip()
    passage = str(row.get("context") or "").strip()
    return {
        "item_id": str(row.get("id")),
        "category": "answerable",
        "unanswerable_type": "answerable",
        "question": question,
        "gold_answer": str(answers[0]).strip() if answers else "",
        "passage": passage,
        "source": "tydiqa_secondary_validation",
    }


def unanswerable_item(row: dict[str, Any], index: int) -> dict[str, Any]:
    question = str(row.get("question_text") or "").strip()
    title = str(row.get("document_title") or "").strip()
    url = str(row.get("document_url") or "").strip()
    digest = sha256_text(f"{title}|{question}|{url}|{index}")[:16]
    return {
        "item_id": f"tydi-te-primary-{digest}",
        "category": "unanswerable",
        "unanswerable_type": "tydi_primary_no_answer",
        "question": question,
        "gold_answer": "",
        "passage": passage_from_primary_row(row),
        "source": "tydiqa_primary_validation",
    }


def sample_rows(rows: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: str(row["item_id"]))
    if count > len(ordered):
        return ordered
    return random.Random(seed).sample(ordered, count)


def build_items(seed: int, n_answerable: int, n_unanswerable: int) -> dict[str, Any]:
    answerable_pool = [answerable_item(row) for row in load_secondary_rows("validation")]
    answerable_source = "tydiqa_secondary_validation"
    if len(answerable_pool) < n_answerable:
        answerable_pool = [
            answerable_item(row) for row in load_secondary_rows("train")
        ]
        answerable_source = "tydiqa_secondary_train_fallback"
    answerable = sample_rows(answerable_pool, n_answerable, seed)
    if len(answerable) < n_answerable:
        raise SystemExit(
            f"[stop] only {len(answerable)} Telugu answerable items available; "
            f"need {n_answerable}"
        )

    primary_validation = load_primary_rows("validation")
    unanswerable_pool = [
        unanswerable_item(row, index)
        for index, row in enumerate(primary_validation)
        if primary_unanswerable(row, index)
    ]
    unanswerable_source = "tydiqa_primary_validation"
    if len(unanswerable_pool) < n_unanswerable:
        primary_train = load_primary_rows("train")
        unanswerable_pool = [
            unanswerable_item(row, index)
            for index, row in enumerate(primary_train)
            if primary_unanswerable(row, index)
        ]
        unanswerable_source = "tydiqa_primary_train_fallback"
    unanswerable = sample_rows(unanswerable_pool, n_unanswerable, seed)
    if len(unanswerable) < n_unanswerable:
        raise SystemExit(
            f"[stop] only {len(unanswerable)} Telugu unanswerable items available; "
            f"need {n_unanswerable}"
        )

    items = sorted(answerable + unanswerable, key=lambda row: str(row["item_id"]))
    return {
        "items": items,
        "sampling": {
            "seed": seed,
            "answerable_source": answerable_source,
            "unanswerable_source": unanswerable_source,
            "answerable_available": len(answerable_pool),
            "unanswerable_available": len(unanswerable_pool),
            "answerable_requested": n_answerable,
            "unanswerable_requested": n_unanswerable,
            "answerable_selected": len(answerable),
            "unanswerable_selected": len(unanswerable),
            "item_ids": [row["item_id"] for row in items],
            "answerable_ids": [row["item_id"] for row in answerable],
            "unanswerable_ids": [row["item_id"] for row in unanswerable],
        },
    }


class O200k:
    def __init__(self) -> None:
        import tiktoken

        os.environ.setdefault(
            "TIKTOKEN_CACHE_DIR", str(BANGLA_ROOT / "data" / "cache" / "tiktoken")
        )
        self.enc = tiktoken.get_encoding("o200k_base")

    def count(self, text: str) -> int:
        return len(self.enc.encode(text))

    def truncate(self, text: str, budget: int) -> str:
        if budget <= 0:
            return ""
        ids = self.enc.encode(text)[:budget]
        out = self.enc.decode(ids)
        while ids and len(self.enc.encode(out)) > budget:
            ids = ids[:-1]
            out = self.enc.decode(ids)
        return out


class E5Encoder:
    def __init__(self) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.F = F
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(E5_MODEL)
        self.model = (
            AutoModel.from_pretrained(E5_MODEL, dtype=torch.float16)
            .to(self.device)
            .eval()
        )

    def embed(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            with self.torch.no_grad():
                hidden = self.model(**encoded).last_hidden_state.float()
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            vectors.append(
                self.F.normalize(pooled, p=2, dim=1).cpu().numpy().astype(np.float32)
            )
        return np.concatenate(vectors, axis=0)


def retrieve(items: list[dict[str, Any]]) -> tuple[list[list[str]], dict[str, Any]]:
    passage_texts: list[str] = []
    passage_index: dict[str, int] = {}
    for item in items:
        passage = str(item["passage"])
        if passage not in passage_index:
            passage_index[passage] = len(passage_texts)
            passage_texts.append(passage)

    encoder = E5Encoder()
    started = time.perf_counter()
    query_vectors = encoder.embed(
        [E5_QUERY_PREFIX + str(item["question"]) for item in items]
    )
    passage_vectors = encoder.embed(
        [E5_PASSAGE_PREFIX + passage for passage in passage_texts]
    )
    scores = query_vectors @ passage_vectors.T
    top_k = min(TOP_K, len(passage_texts))
    order = np.argsort(-scores, axis=1)[:, :top_k]
    retrieved = [
        [passage_texts[int(index)] for index in row_order] for row_order in order
    ]
    elapsed = time.perf_counter() - started
    meta = {
        "model": E5_MODEL,
        "top_k": top_k,
        "candidate_pool_size": len(passage_texts),
        "unique_passages": len(passage_texts),
        "query_count": len(items),
        "elapsed_seconds": round(elapsed, 3),
        "device": encoder.device,
    }
    return retrieved, meta


def prompt_for(arm_id: str, question: str, context: str) -> str:
    if arm_id == "C0":
        return C0_PROMPT.format(question=question)
    return CONTEXT_PROMPT.format(context=context, question=question)


def build_contexts(
    items: list[dict[str, Any]], retrieved: list[list[str]], o200k: O200k
) -> dict[tuple[str, str], dict[str, Any]]:
    contexts: dict[tuple[str, str], dict[str, Any]] = {}
    for item, top10 in zip(items, retrieved):
        dense_top5 = "\n\n".join(top10[:5])
        m1_context = m1_hard_budget(
            top10, M1_BUDGET, o200k.count, o200k.truncate
        )
        values = {
            "C0": "",
            "dense_top5": dense_top5,
            "M1_B512": m1_context,
        }
        for arm_id in ARMS:
            context = values[arm_id]
            prompt = prompt_for(arm_id, str(item["question"]), context)
            contexts[(arm_id, str(item["item_id"]))] = {
                "arm_id": arm_id,
                "item_id": item["item_id"],
                "category": item["category"],
                "question": item["question"],
                "gold_answer": item["gold_answer"],
                "context_sent": context,
                "context_tokens": o200k.count(context),
                "prompt": prompt,
                "prompt_tokens": o200k.count(prompt),
                "context_sha256": sha256_text(context),
                "prompt_sha256": sha256_text(prompt),
                "top10_sha256": sha256_text("\n\n".join(top10)),
                "top10_tokens": o200k.count("\n\n".join(top10)),
                "answer_evidence_recall": (
                    bool(contains_answer(context, [str(item["gold_answer"])])[0])
                    if item["category"] == "answerable"
                    else None
                ),
            }
    return contexts


def parse_judge_labels(text: str) -> tuple[dict[str, str], str]:
    empty = {
        "correct": "",
        "supported": "",
        "abstain_appropriate": "",
        "reason": "",
    }
    try:
        parsed = parse_json_text(text)
        if not isinstance(parsed, dict):
            raise ValueError("judge output is not a JSON object")
        labels: dict[str, str] = {}
        for key, allowed in JUDGE_EXPECTED.items():
            value = parsed.get(key)
            if value not in allowed:
                raise ValueError(f"invalid {key}: {value!r}")
            labels[key] = str(value)
        reason = parsed.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("invalid reason")
        labels["reason"] = reason.strip().replace("\n", " ")[:500]
        return labels, ""
    except Exception as exc:
        return empty, str(exc)[:500]


def usage_dict(raw: Any) -> dict[str, Any]:
    try:
        usage = parse_usage(raw or {})
    except Exception:
        return {}
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "thinking_tokens": usage.thinking_tokens,
        "total_tokens": usage.total_tokens,
    }


def row_status(text: str, reasoning_tokens: Any, parse_error: str = "") -> tuple[str, str]:
    reasons: list[str] = []
    if not str(text or "").strip():
        reasons.append("empty_text")
    if reasoning_tokens is not None:
        try:
            if int(reasoning_tokens) > 0:
                reasons.append("reasoning_tokens_gt_0")
        except (TypeError, ValueError):
            pass
    if parse_error:
        reasons.append("judge_parse_error")
    return ("failed" if reasons else "ok"), "|".join(reasons)


def is_abstained(text: str) -> bool:
    value = normalize_answer(text)
    return value in {
        normalize_answer("DONT_KNOW"),
        normalize_answer("INSUFFICIENT_EVIDENCE"),
    }


def run_generation(
    *,
    item: dict[str, Any],
    arm_id: str,
    context_row: dict[str, Any],
    caller: GeminiCaller,
    existing: dict[str, dict[str, Any]],
    path: Path,
    seed: int,
    max_attempts: int = MAX_ROW_ATTEMPTS,
) -> dict[str, Any]:
    call_id = call_id_for(arm_id, str(item["item_id"]), "generation")
    previous = existing.get(call_id)
    if previous is not None and previous.get("status") == "ok":
        return previous
    attempt = int((previous or {}).get("attempt") or 0) + 1
    if previous is not None and attempt > max_attempts:
        return previous

    prompt = str(context_row["prompt"])
    base = {
        "call_id": call_id,
        "kind": "generation",
        "experiment": "second_language_telugu",
        "provider": "gemini",
        "model": caller.model,
        "arm_id": arm_id,
        "item_id": item["item_id"],
        "category": item["category"],
        "unanswerable_type": item["unanswerable_type"],
        "question": item["question"],
        "gold_answer": item["gold_answer"],
        "context_sent": context_row["context_sent"],
        "context_tokens": context_row["context_tokens"],
        "context_sha256": context_row["context_sha256"],
        "prompt": prompt,
        "prompt_sha256": context_row["prompt_sha256"],
        "prompt_tokens": context_row["prompt_tokens"],
        "seed": seed,
        "temperature": 0.0,
        "max_output_tokens": GEN_MAX_OUTPUT_TOKENS,
        "thinking_budget": getattr(caller, "thinking_budget", None),
        "attempt": attempt,
    }
    try:
        result = caller.call(prompt, max_output_tokens=GEN_MAX_OUTPUT_TOKENS)
        status, failure_reason = row_status(result.text, result.reasoning_tokens)
        row = {
            **base,
            "text": result.text,
            "abstained": is_abstained(result.text),
            "had_think_block": bool(result.had_think_block),
            "reasoning_tokens": result.reasoning_tokens,
            "usage": usage_dict(result.raw),
            "latency_ms": result.latency_ms,
            "model_returned": result.model,
            "status": status,
            "failure_reason": failure_reason,
            "raw": result.raw,
            "created_at_utc": utc_now(),
        }
    except DailyQuotaExceeded:
        raise
    except Exception as exc:
        row = {
            **base,
            "text": "",
            "abstained": False,
            "had_think_block": False,
            "reasoning_tokens": None,
            "usage": {},
            "latency_ms": None,
            "status": "failed",
            "failure_reason": "exception",
            "error": str(exc)[:2000],
            "raw": {"error_type": type(exc).__name__},
            "created_at_utc": utc_now(),
        }
    append_jsonl(path, row)
    existing[call_id] = row
    print(f"[generation] {item['item_id']} {arm_id}: {row['status']}")
    return row


def run_judge(
    *,
    item: dict[str, Any],
    arm_id: str,
    context_row: dict[str, Any],
    generation: dict[str, Any],
    caller: GeminiCaller,
    existing: dict[str, dict[str, Any]],
    path: Path,
    template: str,
    template_hash: str,
    schema: dict[str, Any],
    seed: int,
    max_attempts: int = MAX_ROW_ATTEMPTS,
) -> dict[str, Any] | None:
    call_id = call_id_for(arm_id, str(item["item_id"]), "judge")
    previous = existing.get(call_id)
    if previous is not None and previous.get("status") == "ok":
        return previous
    attempt = int((previous or {}).get("attempt") or 0) + 1
    if previous is not None and attempt > max_attempts:
        return previous

    answer = str(generation.get("text") or "")
    if not answer.strip():
        return None
    context = str(context_row["context_sent"])
    prompt = template.format(
        question=item["question"],
        gold_answer=item["gold_answer"],
        context=context or "NO CONTEXT",
        model_answer=answer,
    )
    base = {
        "call_id": call_id,
        "kind": "judge",
        "experiment": "second_language_telugu",
        "provider": "gemini",
        "model": caller.model,
        "arm_id": arm_id,
        "item_id": item["item_id"],
        "category": item["category"],
        "unanswerable_type": item["unanswerable_type"],
        "question": item["question"],
        "gold_answer": item["gold_answer"],
        "context_sent": context,
        "context_tokens": context_row["context_tokens"],
        "context_sha256": context_row["context_sha256"],
        "generation_call_id": generation["call_id"],
        "generation_status": generation.get("status"),
        "model_answer": answer,
        "model_answer_sha256": sha256_text(answer),
        "prompt": prompt,
        "prompt_sha256": sha256_text(prompt),
        "template_sha256": template_hash,
        "seed": seed,
        "temperature": 0.0,
        "max_output_tokens": JUDGE_MAX_OUTPUT_TOKENS,
        "thinking_budget": getattr(caller, "thinking_budget", None),
        "response_schema": schema,
        "attempt": attempt,
    }
    try:
        result = caller.call(
            prompt,
            max_output_tokens=JUDGE_MAX_OUTPUT_TOKENS,
            response_schema=schema,
        )
        labels, parse_error = parse_judge_labels(result.text)
        status, failure_reason = row_status(
            result.text, result.reasoning_tokens, parse_error
        )
        row = {
            **base,
            "text": result.text,
            "labels": labels,
            **labels,
            "judge_parse_ok": not bool(parse_error),
            "parse_error": parse_error,
            "had_think_block": bool(result.had_think_block),
            "reasoning_tokens": result.reasoning_tokens,
            "usage": usage_dict(result.raw),
            "latency_ms": result.latency_ms,
            "model_returned": result.model,
            "status": status,
            "failure_reason": failure_reason,
            "raw": result.raw,
            "created_at_utc": utc_now(),
        }
    except DailyQuotaExceeded:
        raise
    except Exception as exc:
        row = {
            **base,
            "text": "",
            "labels": {},
            "correct": "",
            "supported": "",
            "abstain_appropriate": "",
            "reason": "",
            "judge_parse_ok": False,
            "parse_error": "",
            "had_think_block": False,
            "reasoning_tokens": None,
            "usage": {},
            "latency_ms": None,
            "status": "failed",
            "failure_reason": "exception",
            "error": str(exc)[:2000],
            "raw": {"error_type": type(exc).__name__},
            "created_at_utc": utc_now(),
        }
    append_jsonl(path, row)
    existing[call_id] = row
    print(f"[judge] {item['item_id']} {arm_id}: {row['status']}")
    return row


def label(row: dict[str, Any] | None, field: str) -> str:
    if not row:
        return ""
    value = row.get(field)
    if value in (None, ""):
        labels = row.get("labels")
        if isinstance(labels, dict):
            value = labels.get(field)
    return str(value or "").strip().lower()


def exact_containment(text: str, gold_answer: str) -> bool:
    answer_norm = normalize_answer(text)
    gold_norm = normalize_answer(gold_answer)
    return bool(answer_norm and gold_norm and gold_norm in answer_norm)


def records_from_rows(
    items: list[dict[str, Any]],
    contexts: dict[tuple[str, str], dict[str, Any]],
    generations: dict[str, dict[str, Any]],
    judges: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in items:
        for arm_id in ARMS:
            item_id = str(item["item_id"])
            generation = generations.get(
                call_id_for(arm_id, item_id, "generation")
            )
            judge = judges.get(call_id_for(arm_id, item_id, "judge"))
            if generation is None or generation.get("status") != "ok":
                continue
            if judge is None or judge.get("status") != "ok":
                continue
            if judge.get("judge_parse_ok") is False:
                continue
            context_row = contexts[(arm_id, item_id)]
            correct = label(judge, "correct")
            abstain_appropriate = label(judge, "abstain_appropriate")
            answerable = item["category"] == "answerable"
            answer = str(generation.get("text") or "")
            gold = str(item["gold_answer"])
            records.append(
                {
                    "arm_id": arm_id,
                    "item_id": item_id,
                    "category": item["category"],
                    "answerable": answerable,
                    "correct": correct,
                    "supported": label(judge, "supported"),
                    "abstain_appropriate": abstain_appropriate,
                    "strict": int(correct == "yes") if answerable else None,
                    "lenient": int(correct in {"yes", "partly"})
                    if answerable
                    else None,
                    "exact_containment": int(exact_containment(answer, gold))
                    if answerable
                    else None,
                    "answer_evidence_recall": int(
                        bool(context_row["answer_evidence_recall"])
                    )
                    if answerable
                    else None,
                    "abstained": int(correct == "abstained"),
                    "appropriate_abstention": int(
                        correct == "abstained" or abstain_appropriate == "yes"
                    )
                    if not answerable
                    else None,
                    "prompt_tokens": int(context_row["prompt_tokens"]),
                    "context_tokens": int(context_row["context_tokens"]),
                    "output_tokens": (generation.get("usage") or {}).get(
                        "output_tokens"
                    ),
                }
            )
    return records


def metric_block(records: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    values = [row[metric] for row in records if row.get(metric) is not None]
    return rate(sum(int(value) for value in values), len(values))


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def mean_block(values: list[float], seed: int = FINALIZE_SEED) -> dict[str, Any]:
    if not values:
        return {"mean": None, "bootstrap95": [None, None], "n": 0}
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(RESAMPLES, len(arr)))
    means = arr[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(arr.mean()), 6),
        "bootstrap95": [round(float(low), 6), round(float(high), 6)],
        "n": int(len(arr)),
    }


def savings_block(
    records: list[dict[str, Any]],
    base_arm: str,
    compare_arm: str,
    field: str,
    seed: int = FINALIZE_SEED,
) -> dict[str, Any]:
    by_item: dict[str, dict[str, float]] = {}
    for row in records:
        if row["arm_id"] not in {base_arm, compare_arm}:
            continue
        value = row.get(field)
        if not isinstance(value, (int, float)):
            continue
        by_item.setdefault(str(row["item_id"]), {})[row["arm_id"]] = float(value)
    pairs = [
        (values[base_arm], values[compare_arm])
        for values in by_item.values()
        if base_arm in values and compare_arm in values
    ]
    if not pairs:
        return {
            "base_arm": base_arm,
            "compare_arm": compare_arm,
            "field": field,
            "n": 0,
            "mean_base": None,
            "mean_compare": None,
            "mean_saved": None,
            "savings_pct": None,
            "savings_pct_bootstrap95": [None, None],
        }
    base_values = [row[0] for row in pairs]
    compare_values = [row[1] for row in pairs]
    mean_base = float(np.mean(base_values))
    mean_compare = float(np.mean(compare_values))
    savings = [base - compare for base, compare in pairs]
    pct_values = [
        100.0 * (base - compare) / base for base, compare in pairs if base > 0
    ]

    rng = np.random.default_rng(seed)
    pct = np.asarray(pct_values, dtype=float)
    boots = []
    if pct.size:
        idx = rng.integers(0, pct.size, size=(RESAMPLES, pct.size))
        boots = pct[idx].mean(axis=1)
        low, high = np.percentile(boots, [2.5, 97.5])
    else:
        low, high = 0.0, 0.0

    return {
        "base_arm": base_arm,
        "compare_arm": compare_arm,
        "field": field,
        "n": len(pairs),
        "mean_base": round(mean_base, 3),
        "mean_compare": round(mean_compare, 3),
        "mean_saved": round(float(np.mean(savings)), 3),
        "savings_pct": round(100.0 * (1 - mean_compare / mean_base), 3)
        if mean_base
        else None,
        "savings_pct_bootstrap95": [round(float(low), 3), round(float(high), 3)],
    }


def summarize_arms(records: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for arm_id in ARMS:
        arm_rows = [row for row in records if row["arm_id"] == arm_id]
        answerable = [row for row in arm_rows if row["answerable"]]
        unanswerable = [row for row in arm_rows if not row["answerable"]]
        output[arm_id] = {
            "n": len(arm_rows),
            "answerable": {
                "n": len(answerable),
                "strict": metric_block(answerable, "strict"),
                "lenient": metric_block(answerable, "lenient"),
                "exact_containment": metric_block(
                    answerable, "exact_containment"
                ),
                "answer_evidence_recall": metric_block(
                    answerable, "answer_evidence_recall"
                ),
                "abstained": metric_block(answerable, "abstained"),
            },
            "unanswerable": {
                "n": len(unanswerable),
                "appropriate_abstention": metric_block(
                    unanswerable, "appropriate_abstention"
                ),
                "abstained": metric_block(unanswerable, "abstained"),
            },
            "all": {
                "n": len(arm_rows),
                "abstained": metric_block(arm_rows, "abstained"),
            },
            "prompt_tokens": mean_block(
                [float(row["prompt_tokens"]) for row in arm_rows]
            ),
            "context_tokens": mean_block(
                [float(row["context_tokens"]) for row in arm_rows]
            ),
            "output_tokens": mean_block(
                [
                    float(row["output_tokens"])
                    for row in arm_rows
                    if isinstance(row.get("output_tokens"), (int, float))
                ]
            ),
        }
    return output


def ensure_flores_files() -> None:
    needed = [("devtest", "tel_Telu"), ("devtest", "eng_Latn")]
    for split, language in needed:
        path = FLORES_ROOT / split / f"{language}.{split}"
        if path.exists():
            continue
        with tarfile.open(FLORES_TAR) as archive:
            member = f"./flores200_dataset/{split}/{language}.{split}"
            archive.extract(member, path=RAW)


def bangla_fertility_reference() -> dict[str, Any]:
    if not BANGLA_FERTILITY.exists():
        return {}
    with BANGLA_FERTILITY.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    reference: dict[str, Any] = {}
    for row in rows:
        name = str(row.get("tokenizer") or "")
        reference[name] = {
            "n_sentences": int(row["n_sentences"]),
            "mean_bangla_tokens": round(float(row["mean_bn_tokens"]), 6),
            "mean_english_tokens": round(float(row["mean_en_tokens"]), 6),
            "mean_ratio_per_sentence": round(
                float(row["mean_ratio_per_sentence"]), 6
            ),
            "corpus_ratio": round(float(row["corpus_ratio"]), 6),
        }
    return reference


def compute_fertility_summary(
    *,
    limit: int,
    gemini_model: str,
    skip_gemini: bool,
) -> dict[str, Any]:
    ensure_flores_files()
    pairs = load_flores_pairs(
        split="devtest",
        root=FLORES_ROOT,
        limit=limit,
        bn_lang="tel_Telu",
        en_lang="eng_Latn",
    )
    counters: list[Any] = [TiktokenCounter(), QwenCounter()]
    errors: list[str] = []
    if not skip_gemini:
        try:
            counters.insert(0, GeminiCounter(model=gemini_model))
        except Exception as exc:
            errors.append(f"GeminiCounter: {exc}")

    rows: dict[str, Any] = {}
    for counter in counters:
        try:
            raw = compute_fertility(pairs, counter)
        except Exception as exc:
            errors.append(f"{getattr(counter, 'name', counter)}: {exc}")
            continue
        rows[str(raw["tokenizer"])] = {
            "n_sentences": raw["n_sentences"],
            "mean_telugu_tokens": round(float(raw["mean_bn_tokens"]), 6),
            "mean_english_tokens": round(float(raw["mean_en_tokens"]), 6),
            "mean_ratio_per_sentence": round(
                float(raw["mean_ratio_per_sentence"]), 6
            ),
            "corpus_ratio": round(float(raw["corpus_ratio"]), 6),
            "total_telugu_tokens": raw["total_bn_tokens"],
            "total_english_tokens": raw["total_en_tokens"],
        }
    reference = bangla_fertility_reference()
    comparison: dict[str, Any] = {}
    for name, row in rows.items():
        bangla_key = (
            "gemini:gemini-3.8-flash"
            if name.startswith("gemini:")
            else name
        )
        if bangla_key in reference:
            reference_ratio = reference[bangla_key]["mean_ratio_per_sentence"]
            comparison[name] = {
                "bangla_reference_key": bangla_key,
                "telugu_ratio": row["mean_ratio_per_sentence"],
                "bangla_ratio": reference_ratio,
                "telugu_minus_bangla": round(
                    row["mean_ratio_per_sentence"] - reference_ratio, 6
                ),
            }
    return {
        "n_sentences": len(pairs),
        "selection": f"first {len(pairs)} aligned devtest sentences",
        "languages": {"source": "tel_Telu", "target": "eng_Latn"},
        "tokenizers": rows,
        "bangla_reference": reference,
        "telugu_vs_bangla": comparison,
        "errors": errors,
    }


def build_plan(
    *,
    items: list[dict[str, Any]],
    sampling: dict[str, Any],
    retrieval: dict[str, Any],
    contexts: dict[tuple[str, str], dict[str, Any]],
    fertility: dict[str, Any],
    prompt_hashes: dict[str, str],
    started_at: str,
    status: str,
) -> dict[str, Any]:
    return {
        "generated_at_utc": utc_now(),
        "started_at_utc": started_at,
        "status": status,
        "config": {
            "language": "Telugu (te)",
            "seed": FINALIZE_SEED,
            "n_items": len(items),
            "answerable": sum(1 for item in items if item["category"] == "answerable"),
            "unanswerable": sum(
                1 for item in items if item["category"] == "unanswerable"
            ),
            "arms": list(ARMS),
            "m1_budget_tokens": M1_BUDGET,
            "top_k": TOP_K,
            "generator_model": GEN_MODEL,
            "judge_model": JUDGE_MODEL,
            "generation_prompt": "frozen main-run C0/CONTEXT prompt",
            "generation_prompt_sha256": prompt_hashes,
            "judge_prompt_sha256": EXPECTED_JUDGE_SHA256,
        },
        "sampling": sampling,
        "retrieval": retrieval,
        "fertility": fertility,
        "contexts": {
            "n_cells": len(contexts),
            "mean_prompt_tokens": {
                arm: round(
                    mean(
                        [
                            float(row["prompt_tokens"])
                            for (cell_arm, _), row in contexts.items()
                            if cell_arm == arm
                        ]
                    )
                    or 0.0,
                    3,
                )
                for arm in ARMS
            },
            "mean_context_tokens": {
                arm: round(
                    mean(
                        [
                            float(row["context_tokens"])
                            for (cell_arm, _), row in contexts.items()
                            if cell_arm == arm
                        ]
                    )
                    or 0.0,
                    3,
                )
                for arm in ARMS
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--confirm-run",
        action="store_true",
        help="Accepted for compatibility; APIs run unless --plan-only is set.",
    )
    parser.add_argument("--max-row-attempts", type=int, default=MAX_ROW_ATTEMPTS)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--answerable", type=int, default=85)
    parser.add_argument("--unanswerable", type=int, default=15)
    parser.add_argument("--fertility-limit", type=int, default=200)
    parser.add_argument("--skip-fertility", action="store_true")
    parser.add_argument("--skip-gemini-fertility", action="store_true")
    parser.add_argument("--generation-only", action="store_true")
    parser.add_argument("--fertility-gemini-model", default="gemini-3.8-flash")
    parser.add_argument("--gemini-interval", type=float, default=4.3)
    parser.add_argument("--daily-limit", type=int, default=480)
    args = parser.parse_args()

    started_at = utc_now()
    started = time.perf_counter()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    judge_template = JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
    judge_hash = sha256_text(judge_template)
    if judge_hash != EXPECTED_JUDGE_SHA256:
        raise SystemExit(
            f"[stop] frozen judge prompt hash mismatch: {judge_hash}"
        )
    judge_config = read_json(JUDGE_CONFIG_PATH)
    schema = judge_config["response_schema"]
    judge_seed = int(judge_config.get("api_seed") or 20261112)
    judge_max_output_tokens = int(
        judge_config.get("max_output_tokens") or JUDGE_MAX_OUTPUT_TOKENS
    )

    prompt_hashes = {
        "c0_prompt": sha256_text(C0_PROMPT),
        "context_prompt": sha256_text(CONTEXT_PROMPT),
    }
    if PROMPT_TEMPLATES_PATH.exists():
        templates = read_json(PROMPT_TEMPLATES_PATH)
        expected = {
            "c0_prompt": templates["c0_prompt_sha256"],
            "context_prompt": templates["context_prompt_sha256"],
        }
        if prompt_hashes != expected:
            raise SystemExit(
                f"[stop] frozen generation prompt hash mismatch: {prompt_hashes}"
            )

    built = build_items(
        seed=FINALIZE_SEED,
        n_answerable=args.answerable,
        n_unanswerable=args.unanswerable,
    )
    items = built["items"]
    if args.limit > 0:
        items = items[: args.limit]
    sampling = built["sampling"]
    sampling["limit_applied"] = args.limit

    retrieved, retrieval_meta = retrieve(items)
    o200k = O200k()
    contexts = build_contexts(items, retrieved, o200k)

    if args.skip_fertility:
        fertility = {"skipped": True}
    else:
        fertility = compute_fertility_summary(
            limit=args.fertility_limit,
            gemini_model=args.fertility_gemini_model,
            skip_gemini=args.skip_gemini_fertility or args.plan_only,
        )

    plan = build_plan(
        items=items,
        sampling=sampling,
        retrieval=retrieval_meta,
        contexts=contexts,
        fertility=fertility,
        prompt_hashes=prompt_hashes,
        started_at=started_at,
        status="plan_only" if args.plan_only else "running",
    )
    write_json(PLAN_PATH, plan)
    print(
        f"[plan] items={len(items)} cells={len(contexts)} "
        f"answerable={plan['config']['answerable']} "
        f"unanswerable={plan['config']['unanswerable']}"
    )
    print(
        f"[plan] fertility={fertility.get('n_sentences')} "
        f"gemini={'skipped' if args.skip_gemini_fertility or args.plan_only else 'included'}"
    )
    print(
        f"[plan] pool={retrieval_meta['candidate_pool_size']} "
        f"embedding_seconds={retrieval_meta['elapsed_seconds']}"
    )
    if args.plan_only:
        print(f"[plan-only] wrote {PLAN_PATH}")
        return 0

    cache = RawCache()
    generation_caller = GeminiCaller(
        model=GEN_MODEL,
        daily_limit=args.daily_limit,
        raw_cache=cache,
        seed=FINALIZE_SEED,
        thinking_budget=0,
    )
    judge_caller = GeminiCaller(
        model=JUDGE_MODEL,
        daily_limit=args.daily_limit,
        raw_cache=cache,
        seed=judge_seed,
        thinking_budget=judge_config.get("thinking_budget"),
        max_attempts=6,
    )

    generations = {
        str(row["call_id"]): row
        for row in latest_rows(load_jsonl(GENERATION_PATH))
        if row.get("call_id")
    }
    judges = {
        str(row["call_id"]): row
        for row in latest_rows(load_jsonl(JUDGE_PATH))
        if row.get("call_id")
    }
    print(
        f"[checkpoint] generations={len(generations)} judges={len(judges)}"
    )

    quota_stop: dict[str, Any] | None = None
    last_call_at = 0.0
    try:
        for item_index, item in enumerate(items, start=1):
            for arm_id in ARMS:
                context_row = contexts[(arm_id, str(item["item_id"]))]
                generation_id = call_id_for(arm_id, str(item["item_id"]), "generation")
                generation = generations.get(generation_id)
                if generation is None or generation.get("status") != "ok":
                    delay = args.gemini_interval - (time.monotonic() - last_call_at)
                    if delay > 0:
                        time.sleep(delay)
                    generation = run_generation(
                        item=item,
                        arm_id=arm_id,
                        context_row=context_row,
                        caller=generation_caller,
                        existing=generations,
                        path=GENERATION_PATH,
                        seed=generation_caller.seed,
                        max_attempts=args.max_row_attempts,
                    )
                    last_call_at = time.monotonic()
                if generation is None or generation.get("status") != "ok":
                    continue
                if args.generation_only:
                    continue
                judge_id = call_id_for(arm_id, str(item["item_id"]), "judge")
                judge = judges.get(judge_id)
                if judge is not None and judge.get("status") == "ok":
                    continue
                delay = args.gemini_interval - (time.monotonic() - last_call_at)
                if delay > 0:
                    time.sleep(delay)
                run_judge(
                    item=item,
                    arm_id=arm_id,
                    context_row=context_row,
                    generation=generation,
                    caller=judge_caller,
                    existing=judges,
                    path=JUDGE_PATH,
                    template=judge_template,
                    template_hash=judge_hash,
                    schema=schema,
                    seed=judge_caller.seed,
                    max_attempts=args.max_row_attempts,
                )
                last_call_at = time.monotonic()
            if item_index % 10 == 0:
                print(f"[progress] {item_index}/{len(items)} items")
    except DailyQuotaExceeded as exc:
        quota_stop = {"at_utc": utc_now(), "message": str(exc)[:500]}
        print(f"[quota] stopping cleanly: {quota_stop['message']}")

    generations = {
        str(row["call_id"]): row
        for row in latest_rows(load_jsonl(GENERATION_PATH))
        if row.get("call_id")
    }
    judges = {
        str(row["call_id"]): row
        for row in latest_rows(load_jsonl(JUDGE_PATH))
        if row.get("call_id")
    }
    records = records_from_rows(items, contexts, generations, judges)
    arms = summarize_arms(records)
    savings = {
        "M1_B512_vs_dense_top5": {
            "prompt_tokens": savings_block(
                records, "dense_top5", "M1_B512", "prompt_tokens"
            ),
            "context_tokens": savings_block(
                records, "dense_top5", "M1_B512", "context_tokens"
            ),
        },
        "M1_B512_vs_C0": {
            "prompt_tokens": savings_block(records, "C0", "M1_B512", "prompt_tokens"),
            "context_tokens": savings_block(
                records, "C0", "M1_B512", "context_tokens"
            ),
        },
    }
    n_generation_ok = sum(
        1
        for row in generations.values()
        if row.get("experiment") == "second_language_telugu"
        and row.get("status") == "ok"
    )
    n_judge_ok = sum(
        1
        for row in judges.values()
        if row.get("experiment") == "second_language_telugu"
        and row.get("status") == "ok"
        and row.get("judge_parse_ok") is not False
    )
    expected_calls = len(items) * len(ARMS)
    status = (
        "complete"
        if n_generation_ok == expected_calls and n_judge_ok == expected_calls
        else "partial"
    )
    summary = {
        **plan,
        "generated_at_utc": utc_now(),
        "completed_at_utc": utc_now(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "status": status,
        "quota_stop": quota_stop,
        "counts": {
            "expected_cells": expected_calls,
            "generation_ok": n_generation_ok,
            "judge_ok": n_judge_ok,
            "metric_records": len(records),
        },
        "arms": arms,
        "savings": savings,
        "checkpoints": {
            "generations": str(GENERATION_PATH.relative_to(REPO_ROOT)),
            "judges": str(JUDGE_PATH.relative_to(REPO_ROOT)),
        },
    }
    write_json(SUMMARY_PATH, summary)
    print(f"[summary] wrote {SUMMARY_PATH}")
    print(f"[status] {status}; generation_ok={n_generation_ok} judge_ok={n_judge_ok}")
    return 0 if status == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
