"""Phase 0: are seed/temperature/effort/schema honoured through OpenRouter->Groq? Plus balance and projection."""
import sys; sys.argv = ["x", "0"]
from openrouter_check import *
from concurrent.futures import ThreadPoolExecutor
import copy
P, R = j.load()
def one(a):
    name, b = a
    try: d, _ = call("/chat/completions", b)
    except urllib.error.HTTPError as e: return name, "HTTP %s %s" % (e.code, mask(e.read().decode())[:250])
    c = d["choices"][0]; u = d["usage"]
    return name, d.get("provider"), c["finish_reason"], "out", u["completion_tokens"], "reasoning", u["completion_tokens_details"]["reasoning_tokens"], "cost", u["cost"], (c["message"]["content"] or "")[:330]
free = copy.deepcopy(body); free["messages"][0]["content"] = "Write one random 12-word sentence about a river. Output JSON per schema, putting the sentence in reason."
hot = copy.deepcopy(free); hot["temperature"] = 1.5; hot.pop("seed")
high = copy.deepcopy(body); high["reasoning"] = {"effort": "high"}; high["max_tokens"] = 4000
jobs = [("judge low A", body), ("judge low B", body), ("judge HIGH", high), ("t=0 seed A", free), ("t=0 seed B", free), ("t=1.5 A", hot), ("t=1.5 B", hot)]
with ThreadPoolExecutor(4) as ex:
    for r in ex.map(one, jobs): print(*r, sep=" | ")
for p in ("/credits", "/key"):
    d = call(p)[0]["data"]; print(p, {k: d[k] for k in ("total_credits", "total_usage", "limit", "limit_remaining", "usage", "is_free_tier", "expires_at") if k in d})
# projection
h = lambda k: P[k]["frozen"]["prompt_sha256"]
rows = j.sj.read_jsonl(j.JUDGMENTS); dry = {(r["arm"], r["item_id"]) for r in rows}
import os; os.environ["TIKTOKEN_CACHE_DIR"] = str(j.ROOT / "bangla-rag/data/cache/tiktoken")
import tiktoken; enc = tiktoken.get_encoding("o200k_base")
inp = lambda ks: sum(len(enc.encode(x)) + 180 for x in {h(k): P[k]["prompt"] for k in ks}.values())
allrows = rows + j.sj.read_jsonl(j.sj.SECOND_JUDGE_PATH); out_mean = sum(r["usage"]["output_tokens"] for r in allrows) / len(allrows)
def proj(ks):
    n = len({h(k) for k in ks}); i = inp(ks); return n, i, round(n * out_mean), round(i * .33e-6 + n * out_mean * .71e-6, 4)
print("mean output", round(out_mean, 1)); print("dry 70", proj(dry)); print("all 1874 (calls, in, out, $)", proj(P)); print("remaining excl. dry+reused", proj([k for k in P if k not in dry and k not in R]))
