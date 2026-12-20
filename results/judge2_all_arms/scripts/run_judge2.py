"""Second judge (openai/gpt-oss-120b, Groq) on all B=512 arms. Resumable.
Reuses SecondJudgeClient / render_prompt / parse_labels from the 200-answer study.
Usage: run_judge2.py --phase plan|dry|full [--max-calls N]"""
from __future__ import annotations
import argparse, json, random, re, sys, time
from collections import Counter, deque
from pathlib import Path
from dotenv import dotenv_values
from openai import DefaultHttpxClient, OpenAI

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/judge2_all_arms"
sys.path.insert(0, str(ROOT / "experiments/mdpi_revision"))
import run_second_judge as sj
from common import append_jsonl, sanitize, sha256_text, utc_now

# Never let the reused module write into the frozen folder.
sj.USAGE_PATH = OUT / "usage.json"
sj.MODEL_VERIFICATION_PATH = OUT / "model_verification.json"
JUDGMENTS, FAILURES, REUSED = OUT / "judgments.jsonl", OUT / "failures.jsonl", OUT / "reused_129.jsonl"
MODEL, GEN = sj.PRIMARY_MODEL, sj.GEN_GEMINI
ORDER = ["M1_B512", "dense_top5_C1", "M3_BGERerank_B512", "M2_B512", "M4_LLMLingua2_B512", "RawTrunc_B512", "C0"]
FINAL_ARMS = {"M1_B512", "dense_top5_C1", "M2_B512", "C0"}
PROMPT_SHA = "8b1457fc6f396e158274aa69716a3b28357e35706dd51158c3f58da45b2f2607"
INPUT_OVERHEAD = 180   # gpt-oss input tokens minus tiktoken count: exactly 180 on all 236 earlier calls
TPM, RPM = 7600, 25    # account limit is 8,000 TPM; Groq reserves input + max_tokens per call
MAX_ROW_ATTEMPTS = 3

def mask(s): return re.sub(r"org_\w+", "org_***", sanitize(str(s)))

class Limiter:
    """Per-minute pacing only; daily usage is counted once, from actual usage."""
    def __init__(self): self.win = deque(); self.actual = 0; self.calls = 0
    def acquire(self, tokens):
        tokens += INPUT_OVERHEAD
        while True:
            now = time.monotonic()
            while self.win and now - self.win[0][0] >= 60: self.win.popleft()
            if len(self.win) < RPM and (not self.win or sum(t for _, t in self.win) + tokens <= TPM): break
            time.sleep(max(0.05, 60 - (now - self.win[0][0])))
        self.win.append((time.monotonic(), tokens)); self.calls += 1
        return tokens - INPUT_OVERHEAD
    def record_actual(self, tokens): self.actual += int(tokens or 0)

class Client(sj.SecondJudgeClient):
    headers: dict = {}
    @staticmethod
    def _daily_quota(message):   # the old check missed Groq's "requests per day (RPD)" wording
        return bool(re.search(r"per day|\brpd\b|\btpd\b|daily", message, re.I))

def load():
    R = sj.read_jsonl
    gens, labels = {}, {}
    for s in (0, 1):
        for r in R(ROOT / f"results/final_run/stage{s}_generations.jsonl"):
            if r["arm_id"] in FINAL_ARMS: gens[(r["arm_id"], r["item_id"])] = r
        for r in R(ROOT / f"results/final_run/stage{s}_judgments.jsonl"): labels[(r["arm_id"], r["item_id"])] = r
    for path, store in ((sj.GENERATION_PATH, gens), (sj.JUDGE_PATH, labels)):
        for r in R(path):
            if r["arm_id"] in set(ORDER) - FINAL_ARMS and r["status"] == "ok": store[(r["arm_id"], r["item_id"])] = r
    template = sj.JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
    if sha256_text(template) != PROMPT_SHA: raise SystemExit("[stop] judge prompt hash mismatch")
    pairs = {}
    for k, g in gens.items():
        prompt = sj.render_prompt(template=template, item=g, context_row=g, answer_row=g)
        if sha256_text(prompt) != labels[k]["prompt_sha256"]: raise SystemExit(f"[stop] prompt differs from frozen judge input: {k}")
        pairs[k] = dict(arm=k[0], item_id=k[1], category=g["category"], prompt=prompt, answer=g["text"], frozen=labels[k])
    reused = {}
    for r in R(sj.SECOND_JUDGE_PATH):
        k = (r["arm"], r["item_id"])
        if r["generator_model"] == GEN and r["status"] == "ok":
            if r["prompt_sha256"] != sha256_text(pairs[k]["prompt"]) or r["model_returned"] != MODEL: raise SystemExit(f"[stop] bad reuse {k}")
            reused[k] = r
    return pairs, reused

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--phase", choices=["plan", "dry", "full"], required=True)
    ap.add_argument("--max-calls", type=int, default=95); a = ap.parse_args()
    pairs, reused = load()
    if not REUSED.exists():
        for k, r in sorted(reused.items()):
            append_jsonl(REUSED, {f: r[f] for f in ("item_id", "arm", "category", "correct", "supported", "abstain_appropriate", "reason", "model_answer_sha256", "prompt_sha256", "usage", "model_returned", "second_judge_key")} | {"reused": True, "source": "results/mdpi_revision/checkpoints/judges_second.jsonl"})
    done = {(r["arm"], r["item_id"]) for r in sj.read_jsonl(JUDGMENTS)}
    tries = Counter((r["arm"], r["item_id"]) for r in sj.read_jsonl(FAILURES))
    queue = []
    for arm in ORDER:
        pool = sorted(k for k in pairs if k[0] == arm and k not in reused)
        if a.phase == "dry": pool = random.Random(sj.SEED).sample(pool, 10)
        queue += sorted(pool, key=lambda k: (pairs[k]["category"] != "answerable", k[1]))
    todo = [k for k in queue if k not in done and tries[k] < MAX_ROW_ATTEMPTS]
    print(f"[plan] pairs={len(pairs)} reused={len(reused)} selected={len(queue)} todo={len(todo)} by_arm={dict(Counter(k[0] for k in todo))}", flush=True)
    if a.phase == "plan": return
    key = dotenv_values(ROOT / "bangla-rag/.env").get("GROQ_API_KEY")
    if not key: raise SystemExit("[stop] GROQ_API_KEY missing")
    lim = Limiter(); client = Client(model=MODEL, api_key=key, raw_cache=sj.RawCache(OUT / "raw_cache"), limiter=lim, seed=sj.SEED)
    def hook(resp): client.headers = {h: v for h, v in resp.headers.items() if "ratelimit" in h.lower() or h.lower() == "retry-after"}
    client.client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1", max_retries=0, timeout=120.0, http_client=DefaultHttpxClient(timeout=120.0, event_hooks={"response": [hook]}))
    fmt = sj.response_format_for(sj.frozen_schema(sj.read_json(sj.JUDGE_CONFIG_PATH)))
    ok = fail = 0; stop = None
    for n, k in enumerate(todo, 1):
        if lim.calls >= a.max_calls: stop = "max-calls reached"; break
        if int(client.headers.get("x-ratelimit-remaining-requests", 99)) <= 1: stop = "daily request allowance used up"; break
        p = pairs[k]; base = dict(item_id=k[1], arm=k[0], category=p["category"], model_answer_sha256=sha256_text(p["answer"]), prompt_sha256=sha256_text(p["prompt"]), template_sha256=PROMPT_SHA,
            seed=sj.SEED, temperature=0.0, reasoning_effort="low", max_tokens=sj.MAX_OUTPUT_TOKENS, phase=a.phase, reused=False, attempt=tries[k] + 1)
        res = {}
        try:
            res = client.call(p["prompt"], fmt)
            if res["model"] != MODEL: raise SystemExit(f"[stop] unexpected model {res['model']}")
            labels, err = sj.parse_labels(res["text"])
        except sj.DailyQuotaExceeded as e: stop = "daily 429: " + mask(e)[:300]; break
        except sj.CallFailure as e:
            labels, err = None, "call: " + mask(e)[:400]
            if isinstance(e.raw, dict) and e.raw.get("status") in (401, 403): stop = "auth failure"; break
        row = base | dict(usage=res.get("usage"), finish_reason=res.get("finish_reason"), model_returned=res.get("model"), api_attempts=res.get("attempts"), text=res.get("text"), created_at_utc=utc_now())
        if err: fail += 1; append_jsonl(FAILURES, row | {"error": err}); print(f"[fail] {k} {err}", flush=True)
        else: ok += 1; append_jsonl(JUDGMENTS, row | labels)
        if n % (200 if a.phase == "full" else 10) == 0: print(f"[progress] {n}/{len(todo)} ok={ok} failed={fail} tokens={lim.actual} requests_left={client.headers.get('x-ratelimit-remaining-requests')}", flush=True)
    done = {(r["arm"], r["item_id"]) for r in sj.read_jsonl(JUDGMENTS)}
    print(f"[end] ok={ok} failed={fail} api_calls={lim.calls} tokens={lim.actual} stop={stop} remaining_selected={sum(k not in done for k in queue)} remaining_full={sum(k not in done and k not in reused for k in pairs)} headers={client.headers}", flush=True)

if __name__ == "__main__": main()
