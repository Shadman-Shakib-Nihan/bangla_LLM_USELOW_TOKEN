"""Bridge check: 30 answerable test items (10 per arm: dense top-5, M1 B512, M3 B512) re-run on OpenRouter,
pinned to Google AI Studio with fallbacks off.
  (a) regenerate with the saved generation prompt;
  (b) frozen judge (gemini-3.5-flash-lite) on the saved answer, using the saved frozen judge prompt;
  (c) frozen judge on the new answer.
Resumable, sequential, with no retries. Stops on any HTTP error, on spend over $0.09 (1.5x the estimate),
or if generation bills thinking tokens. The key is read from .env only and is never printed or saved."""
import json, random, sys, time, urllib.error, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = HERE.parent / "bridge"; OUT.mkdir(exist_ok=True)
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/judge2_all_arms/scripts"))
import run_judge2 as j
from dotenv import dotenv_values
KEY = dotenv_values(ROOT / "bangla-rag/.env").get("OPENROUTER_API_KEY")
if not KEY: sys.exit("[stop] OPENROUTER_API_KEY missing")
SEED, ARMS, CAP = 20261110, ["dense_top5_C1", "M1_B512", "M3_BGERerank_B512"], 0.09
GEN_MODEL, JUDGE_MODEL = "google/gemini-3.1-flash-lite", "google/gemini-3.5-flash-lite"
PROVIDER = {"order": ["google-ai-studio"], "allow_fallbacks": False, "require_parameters": True}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["correct", "supported", "abstain_appropriate", "reason"],
          "properties": {"correct": {"type": "string", "enum": ["yes", "partly", "no", "abstained"]},
                         "supported": {"type": "string", "enum": ["yes", "partly", "no", "n/a"]},
                         "abstain_appropriate": {"type": "string", "enum": ["yes", "no", "n/a"]}, "reason": {"type": "string"}}}
RESP = OUT / "responses.jsonl"

def load_gens():
    R = j.sj.read_jsonl; g = {}
    for s in (0, 1):
        for r in R(ROOT / f"results/final_run/stage{s}_generations.jsonl"):
            if r["arm_id"] in j.FINAL_ARMS: g[(r["arm_id"], r["item_id"])] = r
    for r in R(j.sj.GENERATION_PATH):
        if r["arm_id"] in set(j.ORDER) - j.FINAL_ARMS and r["status"] == "ok": g[(r["arm_id"], r["item_id"])] = r
    return g

def select(pairs):
    ids = sorted({k[1] for k in pairs if pairs[k]["category"] == "answerable" and all((a, k[1]) in pairs for a in ARMS)})
    pick = random.Random(SEED).sample(ids, 30)
    return [(ARMS[i // 10], pick[i]) for i in range(30)]

def call(body):
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as x: r = json.load(x)
    except urllib.error.HTTPError as e:
        sys.exit(f"[stop] HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace').replace(KEY, '***')}")
    except Exception as e:
        sys.exit(f"[stop] {type(e).__name__}: {str(e)[:200]}")
    r["_latency_s"] = round(time.time() - t, 2); return r

def judge_body(prompt):
    return {"model": JUDGE_MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": 20261112, "max_tokens": 256,
            "response_format": {"type": "json_schema", "json_schema": {"name": "judge", "strict": True, "schema": SCHEMA}},
            "provider": PROVIDER, "usage": {"include": True}}

def parse_judge(text):
    try:
        d = json.loads(text); assert set(SCHEMA["required"]) <= set(d)
        for f in ("correct", "supported", "abstain_appropriate"): assert d[f] in SCHEMA["properties"][f]["enum"]
        return d
    except Exception: return None

def main():
    pairs, _ = j.load(); gens = load_gens(); template = j.sj.JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
    sel = select(pairs)
    json.dump({"seed": SEED, "rule": "random.Random(seed).sample(sorted answerable ids with all three arms, 30); items 1-10 dense, 11-20 M1, 21-30 M3", "items": sel}, open(OUT / "selection.json", "w"), indent=1)
    done = {(r["step"], r["arm"], r["item_id"]) for r in j.sj.read_jsonl(RESP)} if RESP.exists() else set()
    spent = sum(r["usage"].get("cost", 0) for r in j.sj.read_jsonl(RESP)) if RESP.exists() else 0.0
    new_text = {(r["arm"], r["item_id"]): r["text"] for r in j.sj.read_jsonl(RESP) if r["step"] == "a"} if RESP.exists() else {}
    for arm, iid in sel:
        k = (arm, iid); g = gens[k]
        if j.sha256_text(g["prompt"]) != g["prompt_sha256"]: sys.exit(f"[stop] saved generation prompt hash mismatch {k}")
        steps = [("a", {"model": GEN_MODEL, "messages": [{"role": "user", "content": g["prompt"]}], "temperature": 0, "seed": SEED,
                        "max_tokens": 512, "reasoning": {"enabled": False}, "provider": PROVIDER, "usage": {"include": True}}),
                 ("b", judge_body(pairs[k]["prompt"]))]
        for step, body in steps + [("c", None)]:
            if (step, arm, iid) in done: continue
            if step == "c":
                ng = dict(g, text=new_text[k]); body = judge_body(j.sj.render_prompt(template=template, item=ng, context_row=ng, answer_row=ng))
            r = call(body); u = r.get("usage", {}); msg = r["choices"][0]["message"]; text = msg.get("content") or ""
            row = {"step": step, "arm": arm, "item_id": iid, "model_returned": r.get("model"), "provider": r.get("provider"),
                   "finish_reason": r["choices"][0].get("finish_reason"), "native_finish_reason": r["choices"][0].get("native_finish_reason"),
                   "text": text, "reasoning_text_present": bool(msg.get("reasoning")), "usage": u, "latency_s": r["_latency_s"],
                   "request": {k2: v for k2, v in body.items() if k2 != "messages"}, "prompt_sha256": j.sha256_text(body["messages"][0]["content"])}
            if step == "a":
                row["saved_text"] = g["text"]; row["exact_match"] = text == g["text"]; new_text[k] = text
                row["parse_ok"] = bool(text.strip()) and row["finish_reason"] == "stop"
            else:
                d = parse_judge(text); row["parse_ok"] = d is not None; row["labels"] = d
                row["saved_label"] = {f: pairs[k]["frozen"][f] for f in ("correct", "supported", "abstain_appropriate")}
            s = json.dumps(row, ensure_ascii=False); assert KEY not in s
            with open(RESP, "a") as f: f.write(s + "\n")
            spent += float(u.get("cost") or 0)
            rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            print(f"[{step}] {arm} {iid} provider={row['provider']} parse_ok={row['parse_ok']} reasoning_tokens={rt} spent=${spent:.5f}", flush=True)
            if step == "a" and rt > 0: sys.exit("[stop] generation billed reasoning tokens")
            if spent > CAP: sys.exit(f"[stop] spend ${spent:.4f} exceeds cap ${CAP}")
            time.sleep(0.5)
    print(f"[end] spent=${spent:.5f}")

if __name__ == "__main__": main()
