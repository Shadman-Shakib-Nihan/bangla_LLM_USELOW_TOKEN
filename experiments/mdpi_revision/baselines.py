"""Deterministic reranking and LLMLingua-2 compression baselines."""

from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")

from common import append_jsonl, read_jsonl, sha256_text, utc_now

BGE_MODEL = "BAAI/bge-reranker-v2-m3"
LLMLINGUA_MODEL = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
BUDGET = 512
SEED = 20261110
CACHE_DIR = Path(__file__).resolve().parent / "cache"
CACHE_PATH = CACHE_DIR / "baseline_contexts.jsonl"

_RERANKER = None
_COMPRESSOR = None


def _device() -> str:
    override = os.environ.get("BASELINE_DEVICE")
    if override:
        return override
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _versions() -> dict[str, str]:
    return {
        "transformers": importlib.metadata.version("transformers"),
        "torch": importlib.metadata.version("torch"),
        "llmlingua": importlib.metadata.version("llmlingua"),
    }


def reranker() -> Any:
    global _RERANKER
    if _RERANKER is None:
        from sentence_transformers import CrossEncoder

        _RERANKER = CrossEncoder(
            BGE_MODEL,
            device=_device(),
            max_length=1024,
        )
    return _RERANKER


def compressor() -> Any:
    global _COMPRESSOR
    if _COMPRESSOR is None:
        from llmlingua import PromptCompressor

        try:
            _COMPRESSOR = PromptCompressor(
                model_name=LLMLINGUA_MODEL,
                use_llmlingua2=True,
                device_map=_device(),
            )
        except Exception:
            _COMPRESSOR = PromptCompressor(
                model_name=LLMLINGUA_MODEL,
                use_llmlingua2=True,
                device_map="cpu",
            )
    return _COMPRESSOR


class BaselineContextCache:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or Path(os.environ.get("BASELINE_CACHE_PATH", CACHE_PATH))
        self.rows: dict[str, dict[str, Any]] = {}
        for row in read_jsonl(self.path):
            self.rows[str(row["cache_key"])] = row

    @staticmethod
    def key(
        *,
        split: str,
        arm_id: str,
        item_id: str,
        question: str,
        passages: list[str],
    ) -> str:
        raw = "\n".join(
            [
                split,
                arm_id,
                item_id,
                sha256_text(question),
                sha256_text("\n\n".join(passages)),
            ]
        )
        return sha256_text(raw)

    def get(self, key: str) -> dict[str, Any] | None:
        return self.rows.get(key)

    def put(self, row: dict[str, Any]) -> None:
        self.rows[str(row["cache_key"])] = row
        append_jsonl(self.path, row)


def _m3_context(
    *,
    question: str,
    passages: list[str],
    o200k: Any,
    strict_truncate: Callable[[str, int, Any], tuple[str, dict[str, Any]]],
) -> tuple[str, dict[str, Any]]:
    top10 = passages[:10]
    if not top10:
        return "", {"order": [], "scores": []}
    model = reranker()
    pairs = [(question, passage) for passage in top10]
    scores = np.asarray(
        model.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    ).reshape(-1)
    order = sorted(range(len(top10)), key=lambda index: (-float(scores[index]), index))
    reranked = [top10[index] for index in order]
    context, truncation = strict_truncate("\n\n".join(reranked), BUDGET, o200k)
    return context, {
        "order": order,
        "scores": [round(float(scores[index]), 6) for index in order],
        "truncation": truncation,
        "source_passages": len(top10),
    }


def _m4_context(
    *,
    question: str,
    passages: list[str],
    o200k: Any,
    strict_truncate: Callable[[str, int, Any], tuple[str, dict[str, Any]]],
) -> tuple[str, dict[str, Any]]:
    top5 = passages[:5]
    raw = "\n\n".join(top5)
    if not raw.strip():
        return "", {"compressed": False, "reason": "empty"}
    raw_tokens = o200k.count(raw)
    if raw_tokens <= BUDGET:
        return raw, {
            "compressed": False,
            "raw_o200k_tokens": raw_tokens,
            "llmlingua_target_token": None,
        }
    model = compressor()
    origin_compressor_tokens = int(
        model.get_token_length(raw, use_oai_tokenizer=True)
    )
    origin_xlm_tokens = int(model.get_token_length(raw))
    target_xlm = max(
        1, int(round(BUDGET * origin_compressor_tokens / raw_tokens))
    )
    target_xlm = min(target_xlm, origin_compressor_tokens)
    result = model.compress_prompt(
        [raw],
        target_token=target_xlm,
        use_context_level_filter=False,
        use_token_level_filter=True,
        force_tokens=["।", "?", "\n"],
        chunk_end_tokens=["।", "?", "\n", "."],
        drop_consecutive=True,
    )
    compressed = str(result.get("compressed_prompt") or "").strip()
    if not compressed:
        compressed = raw
    context, truncation = strict_truncate(compressed, BUDGET, o200k)
    return context, {
        "compressed": True,
        "raw_o200k_tokens": raw_tokens,
        "llmlingua_target_token": target_xlm,
        "llmlingua_origin_xlm_tokens": origin_xlm_tokens,
        "llmlingua_origin_compressor_tokens": origin_compressor_tokens,
        "llmlingua_origin_tokens": result.get("origin_tokens"),
        "llmlingua_compressed_tokens": result.get("compressed_tokens"),
        "llmlingua_ratio": result.get("ratio"),
        "truncation": truncation,
        "source_passages": len(top5),
        "question_arg": question,
    }


def build_context(
    *,
    arm_id: str,
    split: str,
    item_id: str,
    question: str,
    passages: list[str],
    o200k: Any,
    strict_truncate: Callable[[str, int, Any], tuple[str, dict[str, Any]]],
    cache: BaselineContextCache,
) -> dict[str, Any]:
    key = BaselineContextCache.key(
        split=split,
        arm_id=arm_id,
        item_id=item_id,
        question=question,
        passages=passages,
    )
    cached = cache.get(key)
    if cached is not None:
        return cached

    if arm_id == "M3_BGERerank_B512":
        context, metadata = _m3_context(
            question=question,
            passages=passages,
            o200k=o200k,
            strict_truncate=strict_truncate,
        )
        model_name = BGE_MODEL
    elif arm_id == "M4_LLMLingua2_B512":
        context, metadata = _m4_context(
            question=question,
            passages=passages,
            o200k=o200k,
            strict_truncate=strict_truncate,
        )
        model_name = LLMLINGUA_MODEL
    else:
        raise ValueError(f"unknown baseline arm: {arm_id}")

    row = {
        "cache_key": key,
        "split": split,
        "arm_id": arm_id,
        "item_id": item_id,
        "question_sha256": sha256_text(question),
        "passages_sha256": sha256_text("\n\n".join(passages)),
        "context_sent": context,
        "context_sha256": sha256_text(context),
        "context_tokens": o200k.count(context),
        "model": model_name,
        "device": _device(),
        "seed": SEED,
        "metadata": {
            **metadata,
            "versions": _versions(),
        },
        "created_at_utc": utc_now(),
    }
    cache.put(row)
    return row


def build_item_contexts(
    *,
    split: str,
    item_id: str,
    question: str,
    passages: list[str],
    o200k: Any,
    strict_truncate: Callable[[str, int, Any], tuple[str, dict[str, Any]]],
    cache: BaselineContextCache,
) -> dict[str, dict[str, Any]]:
    return {
        arm_id: build_context(
            arm_id=arm_id,
            split=split,
            item_id=item_id,
            question=question,
            passages=passages,
            o200k=o200k,
            strict_truncate=strict_truncate,
            cache=cache,
        )
        for arm_id in ("M3_BGERerank_B512", "M4_LLMLingua2_B512")
    }
