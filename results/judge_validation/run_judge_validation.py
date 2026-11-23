from __future__ import annotations

import argparse, csv, hashlib, json, os, random, sqlite3, sys, time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1] / "bangla-rag"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
load_dotenv(PROJECT_ROOT / ".env")
from phase4_context_compression import E5Encoder, O200k  # noqa: E402
from src.batch2_gemini import (  # noqa: E402
    GeminiAPIError, GeminiCallSpec, GeminiClient, GeminiUsage,
    classify_gemini_error, compute_backoff,
)
from src.batch2_text import BATCH2_SEED, E5_QUERY_PREFIX  # noqa: E402
from src.compression import build_candidates, m0_top_k, m1_hard_budget, m2_e5  # noqa: E402
from src.phase3_artifacts import (  # noqa: E402
    UNITS_EMB, build_dense_index, build_units_and_parent_index, dense_rankings, load_parent_texts,
)
from src.phase5_eval import (  # noqa: E402
    BUDGET_CAP_USD, BudgetCapRisk, BudgetGuard, NEAR_MATCH_THRESHOLD,
    build_prompt, near_match_flag, near_match_score, normalize_answer,
    project_cost, score_generated,
)

SEED = 20261112
SOURCE_CSV = PROJECT_ROOT / "data/custom_final_v3.csv"
DEV_SPLIT = PROJECT_ROOT / "data/splits_v3b/dev.json"
SELECTED_PATH = HERE / "selected_items.json"
OUT = HERE
CONFIG_PATH = OUT / "config.json"
PROMPTS_PATH = OUT / "prompts.md"
CACHE_PATH = PROJECT_ROOT / "results/phase5_v3/cache.sqlite"  # same cache
STATE_PATH = OUT / "state.json"
RESUME_PATH = OUT / "resume_command.txt"
CHECKPOINT_CALLS = OUT / "checkpoint_calls.jsonl"
CHECKPOINT_RERUN = OUT / "checkpoint_rerun.jsonl"
CHECKPOINT_REPORT_JSON = OUT / "checkpoint_report.json"
CHECKPOINT_REPORT_MD = OUT / "checkpoint_report.md"
MODEL_VERIFICATION_PATH = OUT / "model_verification.json"
CALLS_PATH = OUT / "calls.jsonl"
LABEL_SHEET_PATH = OUT / "judge_label_sheet.csv"
LABEL_KEY_PATH = OUT / "judge_label_key.csv"

MODEL_REQUESTED = "gemini-3.1-flash-lite"
TEMPERATURE = 0.0
THINKING_SETTING = {"thinking_budget": 0}
THINKING_SETTING_JSON = json.dumps(THINKING_SETTING, sort_keys=True)
API_SEED = BATCH2_SEED
MAX_OUTPUT_TOKENS = 512
COMPRESSION_BUDGET = 512
CAP_USD = 0.50
CONFIGS = ("C0", "C1", "C2", "C3")
TOP_K_C1 = 5
TOP_K_C2_C3 = 10
MAX_ATTEMPTS = 3
Z95 = 1.959963984540054
PRICING = {
    "source": "https://aistudio.google.com/docs/pricing#gemini-3.1-flash-lite",
    "consulted": "2026-11-22",
    "tier": "Paid Standard, text",
    "input_per_m_usd": 0.25,
    "output_per_m_usd": 1.50,
    "note": "Output price includes thinking tokens.",
}
RESUME_COMMAND = ".venv/bin/python results/judge_validation/run_judge_validation.py --mode full"

class ApiStop(RuntimeError):
    def __init__(self, info: dict[str, Any]) -> None:
        self.info = info
        super().__init__(f"API stop: {info.get('kind') or info.get('type')}")

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))

def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]

def safe_error(exc: BaseException) -> dict[str, Any]:
    key = os.environ.get("GEMINI_API_KEY") or ""
    body = str(getattr(exc, "body", "") or "")
    if key:
        body = body.replace(key, "<redacted>")
    return {"type": type(exc).__name__, "status": getattr(exc, "status", None),
            "kind": classify_gemini_error(exc), "body": body[:800]}

def write_state(status: str, completed: list[str], budget: BudgetGuard,
                verification: dict[str, Any] | None, error: dict[str, Any] | None = None) -> None:
    write_json(STATE_PATH, {
        "status": status, "generated_at": utc_now(), "seed": SEED,
        "model": MODEL_REQUESTED, "temperature": TEMPERATURE,
        "thinking_setting": THINKING_SETTING, "compression_budget_o200k": COMPRESSION_BUDGET,
        "cap_usd": CAP_USD, "completed_call_keys": completed,
        "verification": verification, "budget": budget.summary(),
        "error": error, "resume_command": RESUME_COMMAND,
    })
    if error is not None:
        RESUME_PATH.write_text(RESUME_COMMAND + "\n", encoding="utf-8")

def load_rows() -> dict[str, dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with SOURCE_CSV.open(encoding="utf-8-sig", newline="") as fh:
        return {row["source_record_id"]: row for row in csv.DictReader(fh)}

def load_selected() -> list[str]:
    return read_json(SELECTED_PATH)["selected_item_ids"]

def choose_checkpoint_items(rows: dict[str, dict[str, str]], selected: list[str]) -> list[dict[str, str]]:
    sel_set = set(selected)
    answerable = sorted(rid for rid in selected if rows[rid]["category"] == "answerable")
    unanswerable = sorted(rid for rid in selected if rows[rid]["category"] != "answerable")
    rng = random.Random(SEED)
    chosen = rng.sample(answerable, 2) + rng.sample(unanswerable, 1)
    return [rows[rid] for rid in sorted(chosen)]

def retrieve_question_only(items: list[dict[str, str]], e5: E5Encoder, top_k: int = TOP_K_C2_C3):
    _, _, _, pidx = build_units_and_parent_index()
    unit_emb = np.load(UNITS_EMB).astype(np.float32)
    index, _ = build_dense_index()
    questions = [item["question"] for item in items]
    qvec = e5.embed([E5_QUERY_PREFIX + question for question in questions])
    query_rows = [{"question_id": item["source_record_id"], "question": item["question"]} for item in items]
    rankings = dense_rankings(index, unit_emb, pidx, qvec, query_rows, top_k=top_k, full_search=True)
    parent_texts = load_parent_texts()
    passages = {rid: [parent_texts[pid] for pid in ranking] for rid, ranking in rankings.items()}
    qvec_by_id = {item["source_record_id"]: qvec[i] for i, item in enumerate(items)}
    return rankings, passages, qvec_by_id

def build_contexts(passages: list[str], qvec: np.ndarray, e5: E5Encoder, o200k: O200k) -> dict[str, str]:
    contexts = {"C0": ""}
    contexts["C1"] = m0_top_k(passages[:TOP_K_C1], TOP_K_C1)
    contexts["C2"] = m1_hard_budget(passages[:TOP_K_C2_C3], COMPRESSION_BUDGET, o200k.count, o200k.truncate)
    candidates = build_candidates(passages[:TOP_K_C2_C3])
    if not candidates:
        contexts["C3"] = ""
        return contexts
    texts = [candidate.text for candidate in candidates]
    vectors = e5.embed([f"passage: {text}" for text in texts])
    scores = vectors @ qvec
    contexts["C3"] = m2_e5(candidates, scores, COMPRESSION_BUDGET, o200k.count, o200k.truncate).context
    return contexts

class CallCache:
    def __init__(self, path: Path = CACHE_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS responses (
                model TEXT NOT NULL, thinking_setting TEXT NOT NULL, prompt_hash TEXT NOT NULL,
                response_json TEXT NOT NULL, usage_json TEXT NOT NULL, prompt_tokens_est INTEGER NOT NULL,
                created_at TEXT NOT NULL, PRIMARY KEY (model, thinking_setting, prompt_hash))"""
        )
        self.conn.commit()

    def get(self, model: str, prompt_hash: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT response_json, usage_json, prompt_tokens_est, created_at FROM responses WHERE model=? AND thinking_setting=? AND prompt_hash=?",
            (model, THINKING_SETTING_JSON, prompt_hash),
        ).fetchone()
        if row is None:
            return None
        return {"response": json.loads(row[0]), "usage": json.loads(row[1]), "prompt_tokens_est": int(row[2]), "created_at": row[3]}

    def put(self, model: str, prompt_hash: str, response: dict[str, Any], usage: GeminiUsage, prompt_tokens_est: int) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO responses (model, thinking_setting, prompt_hash, response_json, usage_json, prompt_tokens_est, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (model, THINKING_SETTING_JSON, prompt_hash, json.dumps(response, ensure_ascii=False),
             json.dumps({"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                         "thinking_tokens": usage.thinking_tokens, "total_tokens": usage.total_tokens}),
             int(prompt_tokens_est), utc_now()),
        )
        self.conn.commit()

    def count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM responses").fetchone()
        return int(row[0] if row else 0)

    def close(self) -> None:
        self.conn.close()

def call_model(client: GeminiClient, cache: CallCache, budget: BudgetGuard, o200k: O200k,
               prompt: str, model: str, max_output_tokens: int = MAX_OUTPUT_TOKENS, label: str = "") -> dict[str, Any]:
    prompt_hash = sha256_text(prompt)
    prompt_tokens_est = max(1, int(o200k.count(prompt) * 1.5) + 64)
    hit = cache.get(model, prompt_hash)
    if hit is not None:
        usage = GeminiUsage(**hit["usage"])
        budget.note(usage, True, label)
        return {"text": hit["response"]["text"], "usage": usage, "raw": hit["response"]["raw"],
                "model_returned": hit["response"].get("model_returned"), "prompt_hash": prompt_hash,
                "prompt_tokens_est": hit["prompt_tokens_est"], "cached": True, "new_call": False}
    budget.check_before(prompt_tokens_est, max_output_tokens)
    spec = GeminiCallSpec(model=model, prompt=prompt, temperature=TEMPERATURE, seed=API_SEED,
                          max_output_tokens=max_output_tokens, thinking_budget=THINKING_SETTING["thinking_budget"])
    result = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            result = client.generate(spec, use_cache=False)
            break
        except Exception as exc:
            kind = classify_gemini_error(exc)
            info = {"label": label, "attempt": attempt, "error": safe_error(exc)}
            if kind in {"daily_quota_exhausted", "rate_limit"}:
                raise ApiStop(info) from exc
            if kind in {"transient", "timeout"} and attempt < MAX_ATTEMPTS:
                time.sleep(compute_backoff(attempt, getattr(exc, "retry_after_seconds", None)))
                continue
            raise ApiStop(info) from exc
    if result is None:
        raise ApiStop({"label": label, "error": {"type": "NoResult"}})
    response = {"text": result.text, "raw": result.raw, "model_returned": result.raw.get("modelVersion") or result.raw.get("model")}
    cache.put(model, prompt_hash, response, result.usage, prompt_tokens_est)
    budget.note(result.usage, False, label)
    return {"text": result.text, "usage": result.usage, "raw": result.raw, "model_returned": response["model_returned"],
            "prompt_hash": prompt_hash, "prompt_tokens_est": prompt_tokens_est, "cached": False, "new_call": True}

def verify_model(client: GeminiClient, cache: CallCache, budget: BudgetGuard, o200k: O200k) -> dict[str, Any]:
    prompt = "Reply with exactly: ok"
    result = call_model(client, cache, budget, o200k, prompt, MODEL_REQUESTED, 1, "model_verification")
    if not result["model_returned"]:
        raise ApiStop({"label": "model_verification", "error": {"type": "MissingModelVersion"}})
    payload = {
        "configured_model": MODEL_REQUESTED, "returned_model": result["model_returned"],
        "verified_at_utc": utc_now(), "temperature": TEMPERATURE, "thinking_setting": THINKING_SETTING,
        "max_output_tokens_verification": 1, "prompt_hash": result["prompt_hash"],
        "usage": {"input_tokens": result["usage"].input_tokens, "output_tokens": result["usage"].output_tokens,
                  "thinking_tokens": result["usage"].thinking_tokens, "total_tokens": result["usage"].total_tokens},
    }
    write_json(MODEL_VERIFICATION_PATH, payload)
    return payload

def context_tokens(o200k: O200k, context: str) -> int:
    return int(o200k.count(context))

def gold_in_context(gold: str, context: str) -> bool:
    ng = normalize_answer(gold)
    return bool(ng) and ng in normalize_answer(context)

def unanswerable_type(row: dict[str, str]) -> str:
    if row["category"] == "answerable":
        return "answerable"
    if row["category"] == "naturally_unanswerable":
        return "hand_written_naturally_unanswerable"
    return "removed_evidence"

def wilson(k: int, n: int, z: float = Z95) -> dict[str, float]:
    if n <= 0:
        return {"k": k, "n": n, "rate": 0.0, "wilson_95_low": 0.0, "wilson_95_high": 0.0}
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return {"k": k, "n": n, "rate": round(p, 6), "wilson_95_low": round(max(0.0, center - half), 6), "wilson_95_high": round(min(1.0, center + half), 6)}

def result_cost(row: dict[str, Any]) -> float:
    return (int(row.get("prompt_tokens_api") or 0) / 1e6 * PRICING["input_per_m_usd"]
            + (int(row.get("output_tokens_api") or 0) + int(row.get("thinking_tokens_api") or 0)) / 1e6 * PRICING["output_per_m_usd"])

def token_means(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for config in CONFIGS:
        subset = [r for r in rows if r["config"] == config]
        if not subset: continue
        result[config] = {
            "mean_prompt_tokens": round(mean(int(r["prompt_tokens_api"] or 0) for r in subset), 3),
            "mean_output_tokens": round(mean(int(r["output_tokens_api"] or 0) for r in subset), 3),
            "mean_thinking_tokens": round(mean(int(r["thinking_tokens_api"] or 0) for r in subset), 3),
            "mean_cost_usd": round(mean(result_cost(r) for r in subset), 8),
            "n": len(subset),
        }
    return result

def make_call_record(item: dict[str, str], config: str, prompt: str, context: str, retrieved_parent_ids: list[str],
                     response: dict[str, Any], o200k: O200k, model: str) -> dict[str, Any]:
    usage = response["usage"]
    score = score_generated(item["category"], item["answer"], response["text"], config)
    candidates = response["raw"].get("candidates") or []
    finish_reason = str(candidates[0].get("finishReason") or "") if candidates and isinstance(candidates[0], dict) else ""
    return {
        "timestamp_utc": utc_now(), "item_id": item["source_record_id"], "config": config,
        "model": model, "model_returned": response["model_returned"], "temperature": TEMPERATURE,
        "thinking_setting": THINKING_SETTING, "prompt_hash": response["prompt_hash"],
        "retrieved_parent_passage_ids": retrieved_parent_ids if config != "C0" else [],
        "final_context": context, "context_tokens_o200k": context_tokens(o200k, context),
        "raw_answer": response["text"], "prompt_tokens_api": usage.input_tokens,
        "output_tokens_api": usage.output_tokens, "thinking_tokens_api": usage.thinking_tokens,
        "total_tokens_api": usage.total_tokens, "prompt_tokens_est": response["prompt_tokens_est"],
        "latency_seconds": None, "cache_hit": bool(response["cached"]), "cached": bool(response["cached"]),
        "new_call": bool(response["new_call"]), "finish_reason": finish_reason,
        "cost_usd_est": round(0.0 if response["cached"] else result_cost({
            "prompt_tokens_api": usage.input_tokens, "output_tokens_api": usage.output_tokens, "thinking_tokens_api": usage.thinking_tokens,
        }), 10),
        "category": item["category"], "question_type": item.get("question_type", ""),
        "question": item["question"], "gold_answer": item.get("answer", ""),
        "normalized_response": score["normalized_response"], "abstained": score["abstained"],
        "gold_substring": score["gold_substring"], "answer_correct": score["answer_correct"],
        "gold_in_context_final": gold_in_context(item.get("answer", ""), context) if config != "C0" else None,
    }

def render_checkpoint_md(report: dict[str, Any]) -> str:
    lines = [
        "# Judge validation checkpoint", "",
        f"Model: `{report['model']['configured_model']}` (returned `{report['model']['returned_model']}`)",
        f"Temperature: `{report['temperature']}`; thinking setting: `{json.dumps(report['thinking_setting'], sort_keys=True)}`",
        f"Compression budget: **{report['compression_budget_o200k']} o200k tokens**",
        f"Spending cap: **${report['cap_usd']:.2f}**",
        f"Pricing: {report['pricing']['source']}, consulted {report['pricing']['consulted']}; ${report['pricing']['input_per_m_usd']}/1M input, ${report['pricing']['output_per_m_usd']}/1M output including thinking.",
        "", "| config | mean prompt tokens | mean output tokens | mean thinking tokens | mean cost USD | n |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for config, values in report["token_means_per_config"].items():
        lines.append(f"| {config} | {values['mean_prompt_tokens']} | {values['mean_output_tokens']} | {values['mean_thinking_tokens']} | {values['mean_cost_usd']:.8f} | {values['n']} |")
    lines.extend([
        "", f"Projected 160 results (40 items x 4 configs): **${report['projected_160_usd']:.6f}** (upper ${report['projected_160_upper_usd']:.6f}); under cap: **{report['under_cap']}**.",
        f"Rerun of one item made {report['rerun_new_calls']} new calls (cache count {report['rerun_cache_count_before']} -> {report['rerun_cache_count_after']}).",
        "", "C0 uses a different instruction and is a memory baseline. C1-C3 use INSUFFICIENT_EVIDENCE.",
        "n=3 items is too small for any comparison; this is a cost checkpoint only.", "", "WAITING FOR GO-AHEAD.",
    ])
    return "\n".join(lines) + "\n"

def render_checkpoint_summary(report: dict[str, Any]) -> str:
    lines = [f"model={report['model']['configured_model']} returned={report['model']['returned_model']}",
             "thinking=" + json.dumps(report["thinking_setting"], sort_keys=True),
             f"compression_budget_o200k={report['compression_budget_o200k']}",
             "config | mean_prompt | mean_output | mean_thinking"]
    for config, values in report["token_means_per_config"].items():
        lines.append(f"{config} | {values['mean_prompt_tokens']} | {values['mean_output_tokens']} | {values['mean_thinking_tokens']}")
    lines.append(f"projected_160_usd=${report['projected_160_usd']:.6f} upper=${report['projected_160_upper_usd']:.6f} cap=${report['cap_usd']:.2f} under_cap={report['under_cap']}")
    lines.append(f"pricing={report['pricing']['source']} consulted={report['pricing']['consulted']}")
    lines.append(f"rerun_new_calls={report['rerun_new_calls']}")
    return "\n".join(lines)

def build_label_sheet(rows: list[dict[str, Any]]) -> None:
    # 60 answers sampled from 160, stratified so correct, wrong, unsupported, abstained all appear.
    # C0 rows included (main source of unsupported answers). Same columns as pilot sheet, config names hidden, shuffled, no scores/flags.
    answerable = [r for r in rows if r["category"] == "answerable"]
    unanswerable = [r for r in rows if r["category"] != "answerable"]
    c0 = [r for r in rows if r["config"] == "C0"]
    c123 = [r for r in rows if r["config"] != "C0"]

    def is_correct(r): return r["category"] == "answerable" and r["answer_correct"] is True
    def is_wrong(r): return r["category"] == "answerable" and r["answer_correct"] is False and not r["abstained"]
    def is_abstained(r): return bool(r["abstained"])
    def is_unsupported(r): return r["config"] == "C0" and r["category"] == "answerable" and r["answer_correct"] is True  # C0 correct = memory, unsupported by context

    correct = [r for r in answerable if is_correct(r) and r["config"] != "C0"]
    c0_correct = [r for r in c0 if r["category"] == "answerable" and r["answer_correct"] is True]
    wrong = [r for r in answerable if is_wrong(r)]
    abstained = [r for r in rows if is_abstained(r)]
    # unsupported: C0 rows that gave a non-abstained answer (memory/unsupported by provided context) - include C0 correct and C0 wrong non-abstain
    unsupported = [r for r in c0 if not r["abstained"]]

    rng = random.Random(SEED)
    # target: 60 total, ensure each bucket appears
    # buckets may overlap in concept but we sample rows uniquely
    selected: list[dict[str, Any]] = []
    selected_keys: set[str] = set()
    def key(r): return f"{r['item_id']}:{r['config']}"
    def take(pool, n, label):
        pool = [r for r in pool if key(r) not in selected_keys]
        rng.shuffle(pool)
        got = pool[:n]
        for r in got: selected_keys.add(key(r)); selected.append(r)
        return len(got)

    # ensure representation: correct, wrong, unsupported, abstained
    n_correct = min(15, len([r for r in correct if key(r) not in selected_keys]))
    n_wrong = min(15, len([r for r in wrong if key(r) not in selected_keys]))
    n_abstained = min(15, len([r for r in abstained if key(r) not in selected_keys]))
    n_unsupported = min(15, len([r for r in unsupported if key(r) not in selected_keys]))
    take(correct, n_correct, "correct")
    take(wrong, n_wrong, "wrong")
    take(abstained, n_abstained, "abstained")
    take(unsupported, n_unsupported, "unsupported")
    # fill remaining to 60 from remaining rows, preferring diversity
    remaining = [r for r in rows if key(r) not in selected_keys]
    rng.shuffle(remaining)
    for r in remaining:
        if len(selected) >= 60: break
        selected_keys.add(key(r)); selected.append(r)
    selected = selected[:60]
    rng.shuffle(selected)

    with LABEL_SHEET_PATH.open("w", encoding="utf-8", newline="") as fh:
        fields = ["row_id", "question", "gold_answer", "unanswerable_type", "context_sent",
                  "model_answer", "human_correct", "human_supported", "abstain_appropriate",
                  "matches_hidden_gold", "notes"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        with LABEL_KEY_PATH.open("w", encoding="utf-8", newline="") as key_fh:
            key_writer = csv.DictWriter(key_fh, fieldnames=["row_id", "item_id", "config", "category", "answer_correct", "abstained", "bucket_hint"])
            key_writer.writeheader()
            for index, r in enumerate(selected, 1):
                row_id = f"L{index:04d}"
                item = {"category": r["category"], "answer": r["gold_answer"]}
                bucket = "abstained" if r["abstained"] else ("correct" if r["answer_correct"] is True else ("wrong" if r["category"]=="answerable" else "unanswerable_nonabstain"))
                if r["config"] == "C0" and not r["abstained"]: bucket = bucket + "|c0_unsupported_context"
                writer.writerow({
                    "row_id": row_id, "question": r["question"],
                    "gold_answer": r["gold_answer"] if r["category"] == "answerable" else "",
                    "unanswerable_type": unanswerable_type(item),
                    "context_sent": "NO CONTEXT" if r["config"] == "C0" else r["final_context"],
                    "model_answer": r["raw_answer"],
                    "human_correct": "", "human_supported": "", "abstain_appropriate": "",
                    "matches_hidden_gold": "", "notes": "",
                })
                key_writer.writerow({"row_id": row_id, "item_id": r["item_id"], "config": r["config"],
                                     "category": r["category"], "answer_correct": r["answer_correct"],
                                     "abstained": r["abstained"], "bucket_hint": bucket})

def run_checkpoint() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    selected_ids = load_selected()
    items = choose_checkpoint_items(rows, selected_ids)
    o200k = O200k(); e5 = E5Encoder(); cache = CallCache(); budget = BudgetGuard(cap=CAP_USD)
    completed: list[str] = []; verification: dict[str, Any] | None = None
    write_state("running", completed, budget, None)
    if not os.environ.get("GEMINI_API_KEY"):
        error = {"type": "MissingAPIKey", "kind": "configuration"}
        write_state("configuration_error", completed, budget, None, error)
        print("[stop] GEMINI_API_KEY is not set"); return 2
    client = GeminiClient(cache=__import__('src.batch2_gemini',fromlist=['SQLiteGeminiCache']).SQLiteGeminiCache(str(CACHE_PATH)), timeout=90)
    # We use our own CallCache for keying; GeminiClient cache unused (use_cache=False)
    class _NoCache:
        def get(self, k): return None
        def put(self, s, r): return None
        def count(self): return 0
    client = GeminiClient(cache=_NoCache(), timeout=90)
    try:
        rankings, passages, qvec_by_id = retrieve_question_only(items, e5, TOP_K_C2_C3)
        contexts_by_item = {item["source_record_id"]: build_contexts(passages[item["source_record_id"]], qvec_by_id[item["source_record_id"]], e5, o200k) for item in items}
        verification = verify_model(client, cache, budget, o200k)
        config = {
            "seed": SEED, "source_csv": str(SOURCE_CSV.relative_to(HERE.parents[1])),
            "dev_split": str(DEV_SPLIT.relative_to(HERE.parents[1])), "selected_items": str(SELECTED_PATH.relative_to(HERE.parents[1])),
            "output_dir": str(OUT.relative_to(HERE.parents[1])), "model_requested": MODEL_REQUESTED,
            "model_verified": verification["returned_model"], "temperature": TEMPERATURE, "api_seed": API_SEED,
            "thinking_setting": THINKING_SETTING, "max_output_tokens": MAX_OUTPUT_TOKENS,
            "compression_budget_o200k": COMPRESSION_BUDGET,
            "retrieval": {"policy": "question_text_only", "top_k_C1": TOP_K_C1, "top_k_C2_C3": TOP_K_C2_C3,
                          "source": "Phase 3 dense e5-small artifacts", "index": "FAISS IndexFlatIP over corpus units",
                          "model": "intfloat/multilingual-e5-small"},
            "configs": list(CONFIGS), "spending_cap_usd": CAP_USD, "pricing": PRICING,
            "cache": {"path": str(CACHE_PATH.relative_to(HERE.parents[1])), "key": ["model", "thinking_setting", "prompt_hash"]},
            "reuse_paths": {"phase3_dense_retriever":"src/phase3_artifacts.py","phase3_rank_parents":"src/retrieval.py",
                            "phase4_e5_encoder_and_o200k":"experiments/phase4_context_compression.py","phase4_m1_m2":"src/compression.py",
                            "prompts_and_deterministic_scoring":"src/phase5_eval.py","gemini_client_and_error_helpers":"src/batch2_gemini.py"},
            "checkpoint": {"n_items": 3, "selection": "seeded stratified sample from selected 40: 2 answerable, 1 unanswerable", "max_live_calls": 12},
            "retry": {"max_attempts": MAX_ATTEMPTS, "note": "initial call plus at most 2 retries for transient errors; 429 stops immediately"},
        }
        write_json(CONFIG_PATH, config)
        PROMPTS_PATH.write_text((PROJECT_ROOT/"results/phase5_v3/prompts.md").read_text(encoding="utf-8"), encoding="utf-8")
        write_state("running", completed, budget, verification)

        first_rows: list[dict[str, Any]] = []
        for item in items:
            rid = item["source_record_id"]
            for config_name in CONFIGS:
                context = contexts_by_item[rid][config_name]
                prompt = build_prompt(config_name, item["question"], context)
                started = time.perf_counter()
                response = call_model(client, cache, budget, o200k, prompt, MODEL_REQUESTED, MAX_OUTPUT_TOKENS, f"checkpoint:{rid}:{config_name}")
                record = make_call_record(item, config_name, prompt, context, rankings[rid] if config_name != "C0" else [], response, o200k, MODEL_REQUESTED)
                record["latency_seconds"] = round(time.perf_counter() - started, 6)
                first_rows.append(record); append_jsonl(CHECKPOINT_CALLS, record)
                completed.append(f"{rid}:{config_name}"); write_state("running", completed, budget, verification)

        cache_before = cache.count()
        rerun_rows: list[dict[str, Any]] = []
        rerun_item = items[0]; rid = rerun_item["source_record_id"]
        for config_name in CONFIGS:
            context = contexts_by_item[rid][config_name]
            prompt = build_prompt(config_name, rerun_item["question"], context)
            started = time.perf_counter()
            response = call_model(client, cache, budget, o200k, prompt, MODEL_REQUESTED, MAX_OUTPUT_TOKENS, f"rerun:{rid}:{config_name}")
            rr = {"item_id": rid, "config": config_name, "cache_hit": response["cached"], "new_call": response["new_call"], "prompt_hash": response["prompt_hash"], "latency_seconds": round(time.perf_counter()-started,6)}
            rerun_rows.append(rr); append_jsonl(CHECKPOINT_RERUN, rr)
        cache_after = cache.count()
        zero_new = cache_after == cache_before and all(not row["new_call"] for row in rerun_rows)

        means = token_means(first_rows)
        projection = project_cost(first_rows, n_items=40, configs=CONFIGS)
        report = {
            "status": "checkpoint_complete_awaiting_go_ahead", "generated_at_utc": utc_now(), "seed": SEED,
            "model": verification, "temperature": TEMPERATURE, "thinking_setting": THINKING_SETTING,
            "compression_budget_o200k": COMPRESSION_BUDGET, "cap_usd": CAP_USD, "pricing": PRICING,
            "checkpoint_item_ids": [item["source_record_id"] for item in items],
            "checkpoint_result_count": len(first_rows),
            "fresh_checkpoint_calls": sum(1 for row in first_rows if not row["cached"]),
            "token_means_per_config": means, "rerun_item_id": rid,
            "rerun_cache_count_before": cache_before, "rerun_cache_count_after": cache_after,
            "rerun_new_calls": sum(1 for row in rerun_rows if row["new_call"]), "rerun_zero_new_calls": zero_new,
            "projection": projection,
            "projected_160_usd": round(projection["projected_80_per_config_usd"], 8),
            "projected_160_upper_usd": round(projection["projected_80_upper_usd"], 8),
            "under_cap": projection["projected_80_per_config_usd"] < CAP_USD,
            "retrieval_note": "Only item['question'] is embedded and placed in prompts; gold answers, gold passages, and evidence ids are never used for retrieval or prompts.",
            "c0_note": "C0 uses a different DONT_KNOW instruction and is a general-knowledge memory baseline, not a retrieval ablation.",
        }
        write_json(CHECKPOINT_REPORT_JSON, report)
        CHECKPOINT_REPORT_MD.write_text(render_checkpoint_md(report), encoding="utf-8")
        write_state("checkpoint_complete_awaiting_go_ahead", completed, budget, verification)
        print(render_checkpoint_summary(report))
        if not zero_new: print("[warn] rerun made new calls")
        if not report["under_cap"]:
            print(f"[stop] projected ${report['projected_160_usd']:.6f} >= cap ${CAP_USD:.2f}")
            return 3
        print("[checkpoint] WAITING FOR GO-AHEAD")
        return 0
    except ApiStop as exc:
        error = exc.info; write_state("api_stop", completed, budget, verification, error)
        print(f"[stop] API error; resume with: {RESUME_COMMAND}"); return 4
    except GeminiAPIError as exc:
        error = safe_error(exc); write_state("api_error", completed, budget, verification, error)
        print(f"[stop] API error; resume with: {RESUME_COMMAND}"); return 4
    except BudgetCapRisk as exc:
        error = {"type": "BudgetCapRisk", "message": str(exc)}; write_state("budget_cap_risk", completed, budget, verification, error)
        print(f"[stop] budget cap risk; resume with: {RESUME_COMMAND}"); return 3
    except Exception as exc:
        import traceback; traceback.print_exc()
        error = safe_error(exc); write_state("error", completed, budget, verification, error)
        print(f"[stop] error; resume with: {RESUME_COMMAND}"); return 5
    finally:
        cache.close()

def run_full() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows(); selected_ids = load_selected(); items = [rows[rid] for rid in selected_ids]
    config = read_json(CONFIG_PATH) if CONFIG_PATH.exists() else {}
    model = config.get("model_verified") or MODEL_REQUESTED
    o200k = O200k(); e5 = E5Encoder(); cache = CallCache(); budget = BudgetGuard(cap=CAP_USD)
    existing_rows = read_jsonl(CALLS_PATH)
    all_rows: list[dict[str, Any]] = list(existing_rows)
    completed = [f"{row['item_id']}:{row['config']}" for row in existing_rows]
    for row in existing_rows:
        if row.get("new_call"):
            budget.calls += 1
            budget.input_tokens += int(row.get("prompt_tokens_api", 0) or 0)
            budget.output_tokens += int(row.get("output_tokens_api", 0) or 0)
            budget.thinking_tokens += int(row.get("thinking_tokens_api", 0) or 0)
        else:
            budget.cached_calls += 1
    verification = read_json(MODEL_VERIFICATION_PATH) if MODEL_VERIFICATION_PATH.exists() else None
    write_state("running_full", completed, budget, verification)
    if not os.environ.get("GEMINI_API_KEY"):
        write_state("configuration_error", completed, budget, verification, {"type": "MissingAPIKey"})
        print("[stop] GEMINI_API_KEY is not set"); return 2
    class _NoCache:
        def get(self, k): return None
        def put(self, s, r): return None
        def count(self): return 0
    client = GeminiClient(cache=_NoCache(), timeout=90)
    try:
        rankings, passages, qvec_by_id = retrieve_question_only(items, e5, TOP_K_C2_C3)
        contexts_by_item = {item["source_record_id"]: build_contexts(passages[item["source_record_id"]], qvec_by_id[item["source_record_id"]], e5, o200k) for item in items}
        if verification is None:
            verification = verify_model(client, cache, budget, o200k)
        for item in items:
            rid = item["source_record_id"]
            for config_name in CONFIGS:
                ck = f"{rid}:{config_name}"
                if ck in completed: continue
                context = contexts_by_item[rid][config_name]
                prompt = build_prompt(config_name, item["question"], context)
                started = time.perf_counter()
                response = call_model(client, cache, budget, o200k, prompt, model, MAX_OUTPUT_TOKENS, f"full:{rid}:{config_name}")
                record = make_call_record(item, config_name, prompt, context, rankings[rid] if config_name != "C0" else [], response, o200k, model)
                record["latency_seconds"] = round(time.perf_counter() - started, 6)
                all_rows.append(record); append_jsonl(CALLS_PATH, record)
                completed.append(ck); write_state("running_full", completed, budget, verification)
        # build label sheet/key only - do not run judge
        build_label_sheet(all_rows)
        report = {
            "status": "calls_complete_label_sheet_written", "generated_at_utc": utc_now(), "seed": SEED,
            "model": model, "model_verification": verification, "temperature": TEMPERATURE,
            "thinking_setting": THINKING_SETTING, "compression_budget_o200k": COMPRESSION_BUDGET,
            "n_results": len(all_rows), "n_fresh_calls": sum(1 for r in all_rows if r["new_call"]),
            "n_cache_hits": sum(1 for r in all_rows if r["cache_hit"]),
            "budget": budget.summary(), "pricing": PRICING,
            "label_sheet": str(LABEL_SHEET_PATH.relative_to(HERE.parents[1])),
            "label_key": str(LABEL_KEY_PATH.relative_to(HERE.parents[1])),
            "c0_note": "C0 uses a different instruction and is a general-knowledge memory baseline, not an ablation of retrieval.",
        }
        write_json(OUT / "report.json", report)
        write_state("calls_complete_label_sheet_written", completed, budget, verification)
        print(json.dumps({"status":report["status"],"n_results":report["n_results"],"fresh":report["n_fresh_calls"],"cached":report["n_cache_hits"],"cost_usd_est":report["budget"]["cost_usd_est"]}))
        return 0
    except ApiStop as exc:
        write_state("api_stop", completed, budget, verification, exc.info)
        print(f"[stop] API error; resume with: {RESUME_COMMAND}"); return 4
    except GeminiAPIError as exc:
        error = safe_error(exc); write_state("api_error", completed, budget, verification, error)
        print(f"[stop] API error; resume with: {RESUME_COMMAND}"); return 4
    except BudgetCapRisk as exc:
        error = {"type":"BudgetCapRisk","message":str(exc)}; write_state("budget_cap_risk", completed, budget, verification, error)
        print(f"[stop] budget cap risk; resume with: {RESUME_COMMAND}"); return 3
    except Exception as exc:
        import traceback; traceback.print_exc()
        error = safe_error(exc); write_state("error", completed, budget, verification, error)
        print(f"[stop] error; resume with: {RESUME_COMMAND}"); return 5
    finally:
        cache.close()

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("checkpoint", "full"), default="checkpoint")
    args = parser.parse_args()
    if args.mode == "checkpoint":
        return run_checkpoint()
    return run_full()

if __name__ == "__main__":
    raise SystemExit(main())
