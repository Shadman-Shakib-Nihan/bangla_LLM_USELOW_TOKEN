"""Stage 1: 500 held-out items x M1, dense top-5, M3, C0 (in that order). For each (arm, item):
generation (gemini-3.1-flash-lite) -> frozen judge (gemini-3.5-flash-lite) -> second judge (gpt-oss-120b).
Gemini models: OpenRouter, Google AI Studio standard tier only, allow_fallbacks false. gpt-oss-120b: Groq only.
4 workers. Resumable: one JSONL per call type, written after each call; reruns skip finished keys.
Backoff on 429, 5xx and network errors (max 5 tries, honours retry-after). No retry for 400/404 or parse failures.
Stops: spend > $3.26, any 401/402/403, parse-failure rate > 2% (after 100 calls), balance < $0.50, wrong route.
The key is read from .env only and is never printed or saved."""
import json, random, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
STAGE = int(sys.argv[1]) if len(sys.argv) > 1 else 1
HERE = Path(__file__).resolve().parent; S1 = HERE.parent / f"stage{STAGE}"; ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "results/judge2_all_arms/scripts")]
import run_judge2 as j
from bridge_check import judge_body, parse_judge, PROVIDER as GOOGLE, GEN_MODEL
from dotenv import dotenv_values
KEY = dotenv_values(ROOT / "bangla-rag/.env").get("OPENROUTER_API_KEY")
if not KEY: sys.exit("[stop] OPENROUTER_API_KEY missing")
ARMS = ["M1_B512", "dense_top5_C1", "M3_BGERerank_B512", "C0"]
SPEND_STOP = {1: 3.26, 2: 0.93}[STAGE]
_UNUSED, BAL_STOP, PF_STOP, WORKERS, MAX_TRIES = 3.26, 0.50, 0.02, 4, 5
OSS_FMT = j.sj.response_format_for(j.sj.frozen_schema(j.sj.read_json(j.sj.JUDGE_CONFIG_PATH)))
F = {k: S1 / f"{k}.jsonl" for k in ("gen", "frozen", "oss", "failures")}
TEMPLATE = j.sj.JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
assert j.sha256_text(TEMPLATE) == j.PROMPT_SHA
lock = threading.Lock(); stop = threading.Event()
st = {"calls": 0, "spend": 0.0, "parse_fail": 0, "retries": 0, "r429": 0, "stop_reason": None, "next_report": 1000, "next_balance": 250}

class Fatal(Exception): pass
def mask(s): return str(s).replace(KEY, "***")

def http(path, body=None):
    r = urllib.request.Request("https://openrouter.ai/api/v1" + path, data=json.dumps(body).encode() if body else None,
                               headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=180) as x: return json.load(x)

def balance():
    d = http("/credits")["data"]; return d["total_credits"] - d["total_usage"]

def call(body):
    retries = []
    for t in range(1, MAX_TRIES + 1):
        if stop.is_set(): raise Fatal("stopped")
        wait = 2 ** t + random.random(); s = time.time()
        try:
            d = http("/chat/completions", body)
            if "choices" in d and not d["choices"][0].get("error"): return d, time.time() - s, retries
            code, msg = (d.get("error") or d["choices"][0].get("error") or {}).get("code", 0), mask(json.dumps(d)[:300])
        except urllib.error.HTTPError as e:
            code, msg = e.code, mask(e.read().decode(errors="replace")[:300])
            try: wait = max(wait, min(120, float(e.headers.get("retry-after") or 0)))
            except ValueError: pass
        except Exception as e: code, msg = 0, mask(f"{type(e).__name__}: {e}")[:300]
        retries.append(f"{code}: {msg}")
        with lock:
            st["retries"] += 1; st["r429"] += code == 429
        if code in (401, 402, 403): raise Fatal(f"HTTP {code}: {msg}")
        if code in (400, 404): break
        if t < MAX_TRIES: time.sleep(wait)
    return None, 0.0, retries

def write(kind, row):
    s = json.dumps(row, ensure_ascii=False); assert KEY not in s
    with open(F[kind], "a") as f: f.write(s + "\n")

def account(d, parse_ok, kind, row):
    cost = float((d or {}).get("usage", {}).get("cost") or 0)
    with lock:
        st["calls"] += 1; st["spend"] += cost; st["parse_fail"] += not parse_ok
        write(kind if parse_ok else "failures", row if parse_ok else dict(row, failed_kind=kind))
        if st["spend"] > SPEND_STOP: halt(f"spend ${st['spend']:.4f} over ${SPEND_STOP}")
        if st["calls"] >= 100 and st["parse_fail"] / st["calls"] > PF_STOP: halt(f"parse-failure rate {st['parse_fail']}/{st['calls']}")
        if st["calls"] >= st["next_report"]:
            st["next_report"] += 1000
            print(f"[progress] calls={st['calls']} spend=${st['spend']:.4f} parse_fail={st['parse_fail']} retries={st['retries']} 429s={st['r429']} elapsed={time.time()-T0:.0f}s", flush=True)
        chk = st["calls"] >= st["next_balance"]
        if chk: st["next_balance"] += 250
    if chk:
        b = balance(); print(f"[balance] ${b:.4f} after {st['calls']} calls", flush=True)
        if b < BAL_STOP: halt(f"balance ${b:.4f} below ${BAL_STOP}")

def halt(reason):
    if not stop.is_set(): st["stop_reason"] = reason; stop.set(); print(f"[stop] {reason}", flush=True)

def base(r, d, sec, retries):
    u = d["usage"] if d else {}
    return {"arm_id": r["arm_id"], "item_id": r["item_id"], "model_returned": (d or {}).get("model"), "provider": (d or {}).get("provider"),
            "finish_reason": d["choices"][0].get("finish_reason") if d else None, "usage": u, "cost": float(u.get("cost") or 0),
            "reasoning_tokens": int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
            "latency_s": round(sec, 3), "retries": retries, "at": j.utc_now()}

def route_ok(d, provider, model):
    if d and (d.get("provider") != provider or d.get("model") != model): halt(f"unexpected route {d.get('provider')} {d.get('model')}"); return False
    return True

def work(r, done):
    k = (r["arm_id"], r["item_id"])
    try:
        g = done["gen"].get(k)
        if g is None:
            d, sec, rt = call({"model": GEN_MODEL, "messages": [{"role": "user", "content": r["prompt"]}], "temperature": 0, "seed": 20261110,
                               "max_tokens": 512, "reasoning": {"enabled": False}, "provider": GOOGLE, "usage": {"include": True}})
            if not route_ok(d, "Google AI Studio", GEN_MODEL): return
            text = (d["choices"][0]["message"].get("content") or "") if d else ""
            g = dict(base(r, d, sec, rt), prompt_sha256=r["prompt_sha256"], text=text)
            ok = d is not None and bool(text.strip())
            account(d, ok, "gen", g)
            if not ok: return
        if stop.is_set(): return
        ans = dict(r, text=g["text"])
        prompt = j.sj.render_prompt(template=TEMPLATE, item=ans, context_row=ans, answer_row=ans)
        if k not in done["frozen"]:
            d, sec, rt = call(judge_body(prompt))
            if not route_ok(d, "Google AI Studio", "google/gemini-3.5-flash-lite"): return
            lab = parse_judge(d["choices"][0]["message"].get("content") or "") if d else None
            account(d, lab is not None, "frozen", dict(base(r, d, sec, rt), judge_prompt_sha256=j.sha256_text(prompt), labels=lab,
                                                       raw_text=(d["choices"][0]["message"].get("content") if d else None)))
        if stop.is_set(): return
        if k not in done["oss"]:
            d, sec, rt = call({"model": j.MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "seed": j.sj.SEED, "max_tokens": 1024,
                               "reasoning": {"effort": "low"}, "response_format": OSS_FMT,
                               "provider": {"only": ["groq"], "allow_fallbacks": False, "require_parameters": True}, "usage": {"include": True}})
            if not route_ok(d, "Groq", j.MODEL): return
            lab, perr = j.sj.parse_labels(d["choices"][0]["message"].get("content") or "") if d else ({}, "no response")
            account(d, not perr, "oss", dict(base(r, d, sec, rt), judge_prompt_sha256=j.sha256_text(prompt), labels=lab if not perr else None, parse_error=perr or None,
                                             raw_text=(d["choices"][0]["message"].get("content") if d else None)))
    except Fatal as e:
        if str(e) != "stopped": halt(str(e))
    except Exception as e:
        halt(f"unexpected {type(e).__name__}: {mask(e)[:200]}")

def main():
    global T0
    T0 = time.time()
    rows = [json.loads(l) for l in open(S1 / "inputs.jsonl")]
    rows.sort(key=lambda r: (ARMS.index(r["arm_id"]), r["item_id"]))
    done = {k: {} for k in ("gen", "frozen", "oss")}
    for k in done:
        if F[k].exists():
            for l in open(F[k]):
                x = json.loads(l); done[k][(x["arm_id"], x["item_id"])] = x; st["spend"] += x.get("cost", 0)
    if F["failures"].exists(): st["spend"] += sum(json.loads(l).get("cost", 0) for l in open(F["failures"]))
    todo = [r for r in rows if any((r["arm_id"], r["item_id"]) not in done[k] for k in done)]
    b = balance()
    print(f"[start] pairs={len(rows)} todo_pairs={len(todo)} prior_spend=${st['spend']:.4f} balance=${b:.4f} workers={WORKERS}", flush=True)
    if b < BAL_STOP: sys.exit("[stop] balance below $0.50")
    with ThreadPoolExecutor(WORKERS) as ex:
        for r in todo: ex.submit(lambda r=r: None if stop.is_set() else work(r, done))
    left = {}
    for k in ("gen", "frozen", "oss"):
        have = {(x["arm_id"], x["item_id"]) for x in map(json.loads, open(F[k]))} if F[k].exists() else set()
        left[k] = sum((r["arm_id"], r["item_id"]) not in have for r in rows)
    log = {"started_wall_s": round(time.time() - T0, 1), "calls_this_run": st["calls"], "spend_total_usd": round(st["spend"], 6), "parse_fail_this_run": st["parse_fail"],
           "retries_this_run": st["retries"], "r429_this_run": st["r429"], "stop_reason": st["stop_reason"], "remaining": left, "ended": j.utc_now()}
    with open(S1 / "run_log.jsonl", "a") as f: f.write(json.dumps(log) + "\n")
    print(f"[end] {json.dumps(log)}", flush=True)

if __name__ == "__main__": main()
