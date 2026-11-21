"""Phase 5 deterministic scoring, prompt, and budget helpers."""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable

INPUT_PER_M = 0.25
OUTPUT_PER_M = 1.50
BUDGET_CAP_USD = 0.10
NEAR_MATCH_THRESHOLD = 0.75
BANGLA_DIGITS = "০১২৩৪৫৬৭৮৯"
ASCII_DIGITS = "0123456789"
_DIGIT_TABLE = str.maketrans(BANGLA_DIGITS, ASCII_DIGITS)
_WS_RE = re.compile(r"\s+")

C0_SENTINEL = "DONT_KNOW"
CONTEXT_SENTINEL = "INSUFFICIENT_EVIDENCE"

C0_PROMPT = """Answer the question from your general knowledge. Give a short answer in Bangla. If you do not know, reply exactly: DONT_KNOW.

Question: {question}
Answer:"""

CONTEXT_PROMPT = """Answer the question using only the context below. If the context does not contain the answer, reply exactly: INSUFFICIENT_EVIDENCE. Give a short answer in Bangla.

Context:
{context}

Question: {question}
Answer:"""


class BudgetCapRisk(RuntimeError):
    pass


def normalize_answer(text: str | None) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_DIGIT_TABLE)
    chars: list[str] = []
    for ch in text:
        if unicodedata.category(ch).startswith("P"):
            chars.append(" ")
        else:
            chars.append(ch)
    text = "".join(chars).lower()
    return _WS_RE.sub(" ", text).strip()


def sentinel_for(config: str) -> str:
    return C0_SENTINEL if config == "C0" else CONTEXT_SENTINEL


def build_prompt(config: str, question: str, context: str = "") -> str:
    if config == "C0":
        return C0_PROMPT.format(question=question)
    return CONTEXT_PROMPT.format(context=context, question=question)


def score_generated(
    category: str,
    gold_answer: str,
    generated: str,
    config: str,
) -> dict[str, Any]:
    norm_gold = normalize_answer(gold_answer)
    norm_gen = normalize_answer(generated)
    sentinel = normalize_answer(sentinel_for(config))
    abstained = bool(norm_gen) and norm_gen == sentinel
    if category == "answerable":
        gold_substring = bool(norm_gold) and norm_gold in norm_gen
        correct = gold_substring and not abstained
    else:
        gold_substring = None
        correct = None
    return {
        "normalized_response": norm_gen,
        "abstained": abstained,
        "gold_substring": gold_substring,
        "answer_correct": correct,
    }


def near_match_score(
    gold_answer: str,
    generated: str,
    *,
    window_slack: int = 2,
) -> float:
    """Best character-level similarity to a response window.

    The comparison is separate from ``score_generated`` and never feeds the
    exact-containment accuracy. It compares the normalized gold answer against
    contiguous whitespace-token windows of the normalized response, using
    window sizes from ``gold_words - 1`` to ``gold_words + window_slack``.
    """
    gold = normalize_answer(gold_answer)
    response = normalize_answer(generated)
    if not gold or not response:
        return 0.0
    gold_words = max(1, len(gold.split()))
    response_words = response.split()
    if not response_words:
        return 0.0
    best = difflib.SequenceMatcher(None, gold, response).ratio()
    low = max(1, gold_words - 1)
    high = min(len(response_words), gold_words + window_slack)
    for size in range(low, high + 1):
        for start in range(0, len(response_words) - size + 1):
            window = " ".join(response_words[start:start + size])
            ratio = difflib.SequenceMatcher(None, gold, window).ratio()
            if ratio > best:
                best = ratio
                if best >= 1.0:
                    return 1.0
    return best


def near_match_flag(
    gold_answer: str,
    generated: str,
    exact_containment: bool,
    *,
    threshold: float = NEAR_MATCH_THRESHOLD,
) -> bool:
    if exact_containment:
        return False
    return near_match_score(gold_answer, generated) >= threshold


@dataclass
class BudgetGuard:
    cap: float = BUDGET_CAP_USD
    input_per_m: float = INPUT_PER_M
    output_per_m: float = OUTPUT_PER_M
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    calls: int = 0
    cached_calls: int = 0
    failed_calls: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def cost(self) -> float:
        return (
            self.input_tokens / 1e6 * self.input_per_m
            + (self.output_tokens + self.thinking_tokens) / 1e6 * self.output_per_m
        )

    def check_before(self, prompt_tokens: int, max_output_tokens: int) -> None:
        projected = (
            (self.input_tokens + prompt_tokens) / 1e6 * self.input_per_m
            + (self.output_tokens + self.thinking_tokens + max_output_tokens)
            / 1e6
            * self.output_per_m
        )
        if projected > self.cap:
            raise BudgetCapRisk(
                f"projected ${projected:.6f} > cap ${self.cap:.2f}"
            )

    def note(self, usage: Any, cached: bool, label: str) -> None:
        if cached:
            self.cached_calls += 1
            return
        self.calls += 1
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        thinking_tokens = int(getattr(usage, "thinking_tokens", 0) or 0)
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.thinking_tokens += thinking_tokens
        self.events.append(
            {
                "label": label,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "thinking_tokens": thinking_tokens,
                "cumulative_cost_usd_est": round(self.cost, 8),
            }
        )

    def summary(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "cached_calls": self.cached_calls,
            "failed_calls": self.failed_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "cost_usd_est": round(self.cost, 8),
            "cap_usd": self.cap,
            "pricing_usd_per_1m_tokens": {
                "input": self.input_per_m,
                "output": self.output_per_m,
            },
        }


def _result_cost(row: dict[str, Any]) -> float:
    if row.get("cost_usd_est") is not None and not row.get("cached"):
        return float(row.get("cost_usd_est") or 0.0)
    return (
        int(row.get("prompt_tokens_api") or 0) / 1e6 * INPUT_PER_M
        + (
            int(row.get("output_tokens_api") or 0)
            + int(row.get("thinking_tokens_api") or 0)
        )
        / 1e6
        * OUTPUT_PER_M
    )


def project_cost(
    rows: Iterable[dict[str, Any]],
    n_items: int = 20,
    configs: tuple[str, ...] = ("C0", "C1", "C2", "C3"),
) -> dict[str, Any]:
    rows = list(rows)
    usable = [
        r
        for r in rows
        if r.get("prompt_tokens_api") is not None
        or r.get("output_tokens_api") is not None
    ]
    costs = [_result_cost(r) for r in usable]
    if not costs:
        return {
            "n_checkpoint_results": len(rows),
            "n_fresh_calls": 0,
            "projected_80_overall_avg_usd": 0.0,
            "projected_80_per_config_usd": 0.0,
            "projected_80_upper_usd": 0.0,
        }
    overall_avg = sum(costs) / len(costs)
    per_config: dict[str, float] = {}
    for config in configs:
        config_costs = [
            _result_cost(r) for r in usable if r.get("config") == config
        ]
        if config_costs:
            per_config[config] = sum(config_costs) / len(config_costs)
    return {
        "n_checkpoint_results": len(rows),
        "n_fresh_calls": sum(1 for r in rows if not r.get("cached")),
        "n_projected_rows": len(usable),
        "avg_cost_per_result_usd": overall_avg,
        "max_cost_per_result_usd": max(costs),
        "per_config_avg_cost_usd": per_config,
        "projected_80_overall_avg_usd": overall_avg * n_items * len(configs),
        "projected_80_per_config_usd": sum(
            per_config.get(config, 0.0) * n_items for config in configs
        ),
        "projected_80_upper_usd": max(costs) * n_items * len(configs),
    }
