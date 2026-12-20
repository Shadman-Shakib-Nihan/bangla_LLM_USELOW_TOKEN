"""Second judge via OpenRouter, pinned to Groq. Resumable; one response per unique prompt.
Usage: run_openrouter.py --phase dry|full [--workers 4]"""
import argparse, json, random, re, sys, time, urllib.error, urllib.request
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import run_judge2 as j
from dotenv import dotenv_values

D = j.OUT / "openrouter"
RESP, JUDG, FAIL = D / "responses.jsonl", D / "judgments.jsonl", D / "failures.jsonl"
SPEND_STOP, PHASE0_SPEND, MAX_TRIES, MAX_ROW_FAILS = 1.29, 0.004, 6, 3
FMT = j.sj.response_format_for(j.sj.frozen_schema(j.sj.read_json(j.sj.JUDGE_CONFIG_PATH)))
R = j.sj.read_jsonl
def mask(s): return re.sub(r"(sk-or-|gsk_|org_|user_)[\w-]+", r"\1***", str(s))
class Fatal(Exception): pass

def http(key, path, body=None):
    r = urllib.request.Request("https://openrouter.ai/api/v1" + path, data=json.dumps(body).encode() if body else None, headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as x: return json.load(x)

def judge(key, prompt):
    body = {"model": j.MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "seed": j.sj.SEED, "max_tokens": 1024, "reasoning": {"effort": "low"},
            "response_format": FMT, "provider": {"only": ["groq"], "allow_fallbacks": False, "require_parameters": True}, "usage": {"include": True}}
    retries = []
    for t in range(1, MAX_TRIES + 1):
        start = time.time(); wait_s = 2 ** t + random.random()
        try:
            d = http(key, "/chat/completions", body); code = (d.get("error") or {}).get("code")
            if "choices" in d and not d["choices"][0].get("error"): return d, time.time() - start, retries
            msg = mask(d)[:300]
        except urllib.error.HTTPError as e:
            code, msg = e.code, mask(e.read().decode(errors="replace"))[:300]
            try: wait_s = max(wait_s, min(120, float(e.headers.get("retry-after") or 0)))
            except ValueError: pass
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e: code, msg = 0, mask(e)[:300]
        retries.append(f"{code}: {msg}")
        if code in (401, 402, 403): raise Fatal(retries[-1])
        if code in (400, 404): break
        if t < MAX_TRIES: time.sleep(wait_s)
    return None, 0.0, retries

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--phase", choices=["dry", "full"], required=True); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    key = dotenv_values(j.ROOT / "bangla-rag/.env").get("OPENROUTER_API_KEY")
    if not key: raise SystemExit("[stop] key missing")
    c, k = http(key, "/credits")["data"], http(key, "/key")["data"]
    print(f"[balance] credits={c['total_credits']} used={c['total_usage']} key_cap_left={k['limit_remaining']}", flush=True)
    if c["total_credits"] - c["total_usage"] <= 0: print("[warn] /credits reports no balance; continuing, will halt on any 402", flush=True)
    P, reused = j.load(); dry = {(r["arm"], r["item_id"]) for r in R(j.JUDGMENTS)}; assert len(dry) == 70
    sel = sorted((x for x in P if a.phase == "full" or x in dry), key=lambda x: (j.ORDER.index(x[0]), P[x]["category"] != "answerable", x[1]))
    h = lambda x: P[x]["frozen"]["prompt_sha256"]
    D.mkdir(exist_ok=True); resp = {r["prompt_sha256"]: r for r in R(RESP)}; done = {(r["arm"], r["item_id"]) for r in R(JUDG)}
    fails = Counter(r["prompt_sha256"] for r in R(FAIL)); spend = PHASE0_SPEND + sum(r["cost"] for r in resp.values()) + sum(r.get("cost") or 0 for r in R(FAIL))
    users = {}
    for x in sel: users.setdefault(h(x), []).append(x)
    def record(s):
        r = resp[s]
        for x in users[s]:
            if x in done: continue
            j.append_jsonl(JUDG, dict(item_id=x[1], arm=x[0], category=P[x]["category"], prompt_sha256=s, **r["labels"], shared_response=len(users[s]) > 1, groq_study_pair=x in reused, phase=a.phase)); done.add(x)
    for s in users:
        if s in resp: record(s)
    todo = [s for s in users if s not in resp and fails[s] < MAX_ROW_FAILS]
    print(f"[plan] pairs={len(sel)} unique_prompts={len(users)} calls_to_make={len(todo)} spend_so_far=${spend:.4f}", flush=True)
    stop = None; n = bad = r429 = 0; t0 = time.time(); it = iter(todo); live = {}
    with ThreadPoolExecutor(a.workers) as ex:
        while True:
            while not stop and len(live) < a.workers:
                s = next(it, None)
                if s is None: break
                live[ex.submit(judge, key, P[users[s][0]]["prompt"])] = s
            if not live: break
            for f in wait(live, return_when=FIRST_COMPLETED)[0]:
                s = live.pop(f)
                try: d, sec, retries = f.result()
                except Fatal as e: stop = f"fatal {e}"; continue
                r429 += sum(x.startswith("429") for x in retries); n += 1
                err, labels, cost = None, None, 0.0
                if d is None: err = "call failed"
                else:
                    cost = d["usage"]["cost"]; spend += cost
                    if d.get("provider") != "Groq" or d.get("model") != j.MODEL: stop = err = f"unexpected route {d.get('provider')} {d.get('model')}"
                    else:
                        labels, perr = j.sj.parse_labels(d["choices"][0]["message"].get("content") or ""); err = perr or None
                if err: bad += 1; j.append_jsonl(FAIL, dict(prompt_sha256=s, pairs=users[s], error=err, retries=retries, cost=cost, raw=d, at=j.utc_now()))
                else:
                    resp[s] = dict(prompt_sha256=s, labels=labels, cost=cost, usage=d["usage"], provider=d["provider"], model=d["model"], finish_reason=d["choices"][0].get("finish_reason"), latency_s=round(sec, 3), retries=retries, raw=d, at=j.utc_now())
                    j.append_jsonl(RESP, resp[s]); record(s)
                if spend > SPEND_STOP: stop = f"spend ${spend:.4f} over ${SPEND_STOP}"
                if n % (200 if a.phase == "full" else 35) == 0: print(f"[progress] calls={n}/{len(todo)} pairs_done={len(done)} failed={bad} 429s={r429} spend=${spend:.4f} elapsed={time.time()-t0:.0f}s", flush=True)
    print(f"[end] calls={n} failed={bad} 429s={r429} pairs_done={len(done)} missing={sum(x not in done for x in sel)} spend=${spend:.4f} elapsed={time.time()-t0:.0f}s stop={stop}", flush=True)

if __name__ == "__main__": main()
