import json, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import run_judge2 as j
pairs, reused = j.load()
R = j.sj.read_jsonl
rows = [r for r in R(j.JUDGMENTS) if r["phase"] == "dry"]; fails = R(j.FAILURES)
print(f"judged={len(rows)} unique={len({(r['arm'],r['item_id']) for r in rows})} failures={len(fails)}", [f["error"][:150] for f in fails])
st = defaultdict(list); dis = []
for r in rows:
    f = pairs[(r["arm"], r["item_id"])]["frozen"]
    assert r["prompt_sha256"] == f["prompt_sha256"] and r["model_returned"] == j.MODEL
    st[r["arm"]].append((r["correct"] == f["correct"], (r["correct"] == "yes") == (f["correct"] == "yes"), (r["correct"] == "abstained") == (f["correct"] == "abstained"), r["category"] == "answerable", r["usage"]["total_tokens"]))
    if r["correct"] != f["correct"]: dis.append((r["arm"], r["item_id"], "frozen=" + f["correct"], "gpt-oss=" + r["correct"], r["reason"][:160]))
for a in j.ORDER + ["ALL"]:
    v = sum(st.values(), []) if a == "ALL" else st[a]
    print(a, "n", len(v), "answerable", sum(x[3] for x in v), "4-label", sum(x[0] for x in v), "strict", sum(x[1] for x in v), "abstain", sum(x[2] for x in v), "tok/call", round(sum(x[4] for x in v) / max(1, len(v))))
print(*dis, sep="\n")
u = [r["usage"] for r in rows]; print("tokens total", sum(x["total_tokens"] for x in u), "max output", max(x["output_tokens"] for x in u), "finish", Counter(r["finish_reason"] for r in rows), "api_attempts", Counter(r["api_attempts"] for r in rows))
done = {(r["arm"], r["item_id"]) for r in rows} | set(reused)
left = Counter(k[0] for k in pairs if k not in done); proj = sum(n * sum(x[4] for x in st[a]) / len(st[a]) for a, n in left.items())
print("remaining", sum(left.values()), dict(left), "projected tokens", round(proj))
