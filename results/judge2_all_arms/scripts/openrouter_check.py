"""Phase 0: one real judge prompt through OpenRouter, pinned to one provider. Stops on the first error."""
import json, re, sys, time, urllib.error, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import run_judge2 as j
from dotenv import dotenv_values
KEY = dotenv_values(j.ROOT / "bangla-rag/.env")["OPENROUTER_API_KEY"]
mask = lambda s: re.sub(r"(sk-or-|gsk_|org_|user_)[\w-]+", r"\1***", str(s))
def call(path, body=None):
    r = urllib.request.Request("https://openrouter.ai/api/v1" + path, data=json.dumps(body).encode() if body else None, headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as x: return json.load(x), dict(x.headers)
pairs, _ = j.load()
g = j.sj.read_jsonl(j.JUDGMENTS)[0]; p = pairs[(g["arm"], g["item_id"])]
body = {"model": j.MODEL, "messages": [{"role": "user", "content": p["prompt"]}], "temperature": 0.0, "seed": j.sj.SEED, "max_tokens": 1024,
        "reasoning": {"effort": "low"}, "response_format": j.sj.response_format_for(j.sj.frozen_schema(j.sj.read_json(j.sj.JUDGE_CONFIG_PATH))),
        "provider": {"only": ["groq"], "allow_fallbacks": False, "require_parameters": True}, "usage": {"include": True}}
out = []; N = int(sys.argv[1]) if len(sys.argv) > 1 else 1
for n in range(N):
    t = time.time()
    try: d, h = call("/chat/completions", body)
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, mask(e.read().decode())[:600]); sys.exit(1)
    if "choices" not in d: print("ERROR BODY", mask(d)[:600]); sys.exit(1)
    labels, err = j.sj.parse_labels(d["choices"][0]["message"]["content"] or "")
    print(json.dumps(dict(provider=d.get("provider"), model=d.get("model"), finish=d["choices"][0].get("finish_reason"), sec=round(time.time() - t, 2), usage=d.get("usage"), parse_error=err, or_label=labels["correct"], groq_label=g["correct"], groq_usage=g["usage"])))
    print("headers", {k: v for k, v in h.items() if "ratelimit" in k.lower()}); out.append(d)
    (j.OUT / "openrouter/phase0_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
