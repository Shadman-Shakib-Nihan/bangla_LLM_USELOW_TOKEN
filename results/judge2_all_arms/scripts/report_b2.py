import statistics as st, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import run_openrouter as o, run_judge2 as j
P, _ = j.load(); O = {(r["arm"], r["item_id"]): r for r in o.R(o.JUDG)}; G = {(r["arm"], r["item_id"]): r for r in o.R(j.JUDGMENTS)}
assert set(G) <= set(O) and len(G) == 70
key = lambda x: "correct" if P[x]["category"] == "answerable" else "abstain_appropriate"
F = ("correct", "supported", "abstain_appropriate")
for nm, ref in (("Groq dry run", lambda x: G[x]), ("frozen", lambda x: P[x]["frozen"])):
    print("== vs", nm, "| DECISIVE differ:", sum(O[x][key(x)] != ref(x)[key(x)] for x in G), "/70 |", {f: sum(O[x][f] == ref(x)[f] for x in G) for f in F},
          "strict", sum((O[x]["correct"] == "yes") == (ref(x)["correct"] == "yes") for x in G))
    for a in j.ORDER:
        ks = [x for x in G if x[0] == a]; print("  ", a, "decisive", sum(O[x][key(x)] == ref(x)[key(x)] for x in ks), *(f"{f} {sum(O[x][f] == ref(x)[f] for x in ks)}" for f in F))
    for x in sorted(G):
        d = {f: (ref(x)[f], O[x][f]) for f in F if ref(x)[f] != O[x][f]}
        if d: print("   DIFF", x, P[x]["category"], "(ref, openrouter)", d, "|", O[x]["reason"][:140])
r = [v for v in o.R(o.RESP) if v["prompt_sha256"] in {G[x]["prompt_sha256"] for x in G}]; L = sorted(v["latency_s"] for v in r)
print("calls", len(r), "tokens/call", st.mean(v["usage"]["total_tokens"] for v in r), "in", sum(v["usage"]["prompt_tokens"] for v in r), "out", sum(v["usage"]["completion_tokens"] for v in r), "max out", max(v["usage"]["completion_tokens"] for v in r), "latency mean/median/max", round(st.mean(L), 2), L[len(L)//2], L[-1], "cost", round(sum(v["cost"] for v in r), 5), "failures", len(o.R(o.FAIL)), Counter((v["provider"], v["model"], v["finish_reason"]) for v in r))
