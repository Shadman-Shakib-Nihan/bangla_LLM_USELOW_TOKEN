"""Second judge (openai/gpt-oss-120b via OpenRouter, Groq only, allow_fallbacks false, temperature 0, seed 20261110,
low reasoning effort) on the 300 saved Telugu answers (100 items x C0, dense top-5, M1 B512). It uses the saved frozen judge
prompt for each answer, checked against its sha256 and re-rendered from the frozen template; the arm name is not sent.
No new answers are generated. 4 workers, resumable, backoff on 429/5xx/network (max 5 tries).
Stops: spend > $0.30, any 401/402/403, parse failures > 2% (after 30 calls), balance < $0.50, wrong route.
The key is read from .env only and is never printed or saved."""
import json, random, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = HERE.parent; ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "results/judge2_all_arms/scripts"))
import run_judge2 as j
from dotenv import dotenv_values
KEY = dotenv_values(ROOT / "bangla-rag/.env").get("OPENROUTER_API_KEY")
if not KEY: sys.exit("[stop] OPENROUTER_API_KEY missing")
SRC = ROOT / "results/mdpi_revision/second_language_checkpoints/judges.jsonl"
RESP, FAIL = OUT / "judgments.jsonl", OUT / "failures.jsonl"
CAP, BAL_STOP, PF, WORKERS, MAX_TRIES = 0.30, 0.50, 0.02, 4, 5
FMT = j.sj.response_format_for(j.sj.frozen_schema(j.sj.read_json(j.sj.JUDGE_CONFIG_PATH)))
TEMPLATE = j.sj.JUDGE_PROMPT_PATH.read_text(encoding="utf-8"); assert j.sha256_text(TEMPLATE) == j.PROMPT_SHA
lock = threading.Lock(); stop = threading.Event(); st = {"calls": 0, "spend": 0.0, "pf": 0, "retries": 0, "reason": None}
mask = lambda s: str(s).replace(KEY, "***")

def http(path, body=None):
    r = urllib.request.Request("https://openrouter.ai/api/v1" + path, data=json.dumps(body).encode() if body else None,
                               headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=180) as x: return json.load(x)

def halt(why):
    if not stop.is_set(): st["reason"] = why; stop.set(); print(f"[stop] {why}", flush=True)

def call(body):
    retries = []
    for t in range(1, MAX_TRIES + 1):
        if stop.is_set(): return None, 0, retries
        wait = 2 ** t + random.random(); s = time.time()
        try:
            d = http("/chat/completions", body)
            if "choices" in d and not d["choices"][0].get("error"): return d, time.time() - s, retries
            code, msg = (d.get("error") or {}).get("code", 0), mask(json.dumps(d)[:300])
        except urllib.error.HTTPError as e:
            code, msg = e.code, mask(e.read().decode(errors="replace")[:300])
            try: wait = max(wait, min(120, float(e.headers.get("retry-after") or 0)))
            except ValueError: pass
        except Exception as e: code, msg = 0, mask(f"{type(e).__name__}: {e}")[:300]
        retries.append(f"{code}: {msg}")
        with lock: st["retries"] += 1
        if code in (401, 402, 403): halt(f"HTTP {code}: {msg}"); return None, 0, retries
        if code in (400, 404): break
        if t < MAX_TRIES: time.sleep(wait)
    return None, 0, retries

def work(r):
    if stop.is_set(): return
    body = {"model": j.MODEL, "messages": [{"role": "user", "content": r["prompt"]}], "temperature": 0.0, "seed": 20261110, "max_tokens": 1024,
            "reasoning": {"effort": "low"}, "response_format": FMT, "provider": {"only": ["groq"], "allow_fallbacks": False, "require_parameters": True},
            "usage": {"include": True}}
    d, sec, rt = call(body)
    if stop.is_set() and d is None: return
    if d and (d.get("provider") != "Groq" or d.get("model") != j.MODEL): halt(f"unexpected route {d.get('provider')} {d.get('model')}"); return
    lab, perr = j.sj.parse_labels(d["choices"][0]["message"].get("content") or "") if d else ({}, "no response")
    u = (d or {}).get("usage", {})
    row = {"arm_id": r["arm_id"], "item_id": r["item_id"], "category": r["category"], "prompt_sha256": r["prompt_sha256"], "labels": None if perr else lab,
           "parse_error": perr or None, "frozen_labels": {f: r[f] for f in ("correct", "supported", "abstain_appropriate")}, "model_answer": r["model_answer"],
           "provider": (d or {}).get("provider"), "model_returned": (d or {}).get("model"), "usage": u, "cost": float(u.get("cost") or 0),
           "latency_s": round(sec, 3), "retries": rt, "raw_text": d["choices"][0]["message"].get("content") if d else None, "at": j.utc_now()}
    s = json.dumps(row, ensure_ascii=False); assert KEY not in s
    with lock:
        with open(RESP if not perr else FAIL, "a") as f: f.write(s + "\n")
        st["calls"] += 1; st["spend"] += row["cost"]; st["pf"] += bool(perr)
        if st["spend"] > CAP: halt(f"spend ${st['spend']:.4f} over ${CAP}")
        if st["calls"] >= 30 and st["pf"] / st["calls"] > PF: halt(f"parse failures {st['pf']}/{st['calls']}")
        if st["calls"] % 100 == 0: print(f"[progress] calls={st['calls']} spend=${st['spend']:.4f} parse_fail={st['pf']} retries={st['retries']}", flush=True)

def main():
    rows = [json.loads(l) for l in open(SRC)]
    assert len(rows) == 300 and all(r["status"] == "ok" for r in rows)
    for r in rows:
        p = TEMPLATE.format(question=r["question"], gold_answer=r["gold_answer"], context=r["context_sent"] or "NO CONTEXT", model_answer=r["model_answer"])
        if p != r["prompt"] or j.sha256_text(p) != r["prompt_sha256"]: sys.exit(f"[stop] prompt mismatch {r['arm_id']} {r['item_id']}")
    done = {(x["arm_id"], x["item_id"]) for x in map(json.loads, open(RESP))} if RESP.exists() else set()
    if RESP.exists(): st["spend"] = sum(json.loads(l)["cost"] for l in open(RESP))
    if FAIL.exists(): st["spend"] += sum(json.loads(l)["cost"] for l in open(FAIL))
    todo = [r for r in rows if (r["arm_id"], r["item_id"]) not in done]
    d = http("/credits")["data"]; bal = d["total_credits"] - d["total_usage"]
    print(f"[start] todo={len(todo)} prior_spend=${st['spend']:.4f} balance=${bal:.4f}", flush=True)
    if bal < BAL_STOP: sys.exit("[stop] balance below $0.50")
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex: list(ex.map(work, todo))
    d = http("/credits")["data"]; bal = d["total_credits"] - d["total_usage"]
    log = {"calls": st["calls"], "spend_total_usd": round(st["spend"], 6), "parse_fail": st["pf"], "retries": st["retries"], "stop_reason": st["reason"],
           "wall_s": round(time.time() - t0, 1), "balance_after": round(bal, 4), "ended": j.utc_now()}
    with open(OUT / "run_log.jsonl", "a") as f: f.write(json.dumps(log) + "\n")
    print(f"[end] {json.dumps(log)}", flush=True)

if __name__ == "__main__": main()
