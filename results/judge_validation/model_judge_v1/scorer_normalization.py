from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PROJECT_ROOT = ROOT / "bangla-rag"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase5_eval import (  # noqa: E402
    NEAR_MATCH_THRESHOLD,
    normalize_answer,
    score_generated,
)

VARIANTS = ("baseline", "strip_parentheticals", "strip_after_semicolon", "collapse_repeats")
RULES = ("substring", "token_containment", "near_match")
THRESHOLDS = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
_PARENS_RE = re.compile(r"\([^)]*\)|\[[^\]]*\]|\{[^{}]*\}")
_SEMI_RE = re.compile(r"[;؛:：]")
_WS_RE = re.compile(r"\s+")


def transform_text(text: str | None, variant: str) -> str:
    value = normalize_answer(text)
    if variant == "baseline":
        return value
    if variant == "strip_parentheticals":
        value = _PARENS_RE.sub(" ", value)
    elif variant == "strip_after_semicolon":
        value = _SEMI_RE.split(value, maxsplit=1)[0]
    elif variant == "collapse_repeats":
        tokens = value.split()
        value = " ".join(t for i, t in enumerate(tokens) if i == 0 or t != tokens[i - 1])
    else:
        raise ValueError(f"unknown variant: {variant}")
    return _WS_RE.sub(" ", value).strip()


def _matches(gold: str, generated: str, rule: str, threshold: float) -> bool:
    if not gold or not generated:
        return False
    if rule == "substring":
        return gold in generated
    if rule == "token_containment":
        gold_tokens = gold.split()
        response_tokens = set(generated.split())
        return bool(gold_tokens) and all(t in response_tokens for t in gold_tokens)
    if rule == "near_match":
        import difflib
        best = difflib.SequenceMatcher(None, gold, generated).ratio()
        if best >= threshold:
            return True
        gold_words = gold.split()
        response_words = generated.split()
        low = max(1, len(gold_words) - 1)
        high = min(len(response_words), len(gold_words) + 2)
        for size in range(low, high + 1):
            for start in range(0, len(response_words) - size + 1):
                window = " ".join(response_words[start:start + size])
                if difflib.SequenceMatcher(None, gold, window).ratio() >= threshold:
                    return True
        return False
    raise ValueError(f"unknown rule: {rule}")


def score_row(
    row: dict[str, str],
    variant: str = "baseline",
    rule: str = "substring",
    threshold: float = NEAR_MATCH_THRESHOLD,
) -> dict[str, Any]:
    baseline = score_generated(
        row.get("category", ""),
        row.get("gold_answer", ""),
        row.get("model_answer", ""),
        row.get("config", ""),
    )
    abstained = bool(baseline["abstained"])
    if variant == "baseline" and rule == "substring":
        answer_correct = baseline["answer_correct"]
    else:
        gold = transform_text(row.get("gold_answer", ""), variant) if row.get("category") == "answerable" else ""
        generated = transform_text(row.get("model_answer", ""), variant)
        if row.get("category") == "answerable":
            answer_correct = bool(gold) and not abstained and _matches(gold, generated, rule, threshold)
        else:
            answer_correct = None
    if abstained:
        label = "abstained"
    elif row.get("category") == "answerable":
        label = "yes" if answer_correct else "no"
    else:
        label = "no"
    return {
        "abstained": abstained,
        "answer_correct": answer_correct,
        "label": label,
        "normalized_gold": transform_text(row.get("gold_answer", ""), variant),
        "normalized_response": transform_text(row.get("model_answer", ""), variant),
    }


def all_configs() -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for variant in VARIANTS:
        for rule in RULES:
            if rule == "near_match":
                for threshold in THRESHOLDS:
                    configs.append({"variant": variant, "rule": rule, "threshold": threshold})
            else:
                configs.append({"variant": variant, "rule": rule, "threshold": None})
    return configs
