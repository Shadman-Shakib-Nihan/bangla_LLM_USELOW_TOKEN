"""Telugu: frozen judge (saved) vs gpt-oss-120b (second judge) on 300 saved answers. No API calls.
Strict = 'yes'. Abstention = the answer normalizes to the arm's sentinel (judge-independent, as in the manuscript).
Wilson 95%; paired item bootstrap 10,000 resamples, numpy default_rng(20261110)."""
import json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; OUT = HERE.parent; ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "bangla-rag"))
from src.phase5_eval import normalize_answer
ARMS = ["C0", "dense_top5", "M1_B512"]
def wilson(k, n, z=1.959963984540054):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]
rate = lambda k, n: {"k": k, "n": n, "pct": round(100 * k / n, 1), "ci": wilson(k, n)}
def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n; ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / n / n; return round((po - pe) / (1 - pe), 3)
R = {(r["arm_id"], r["item_id"]): r for r in map(json.loads, open(OUT / "judgments.jsonl"))}
F = [json.loads(l) for l in open(OUT / "failures.jsonl")] if (OUT / "failures.jsonl").exists() else []
assert len(R) == 300
items = sorted({k[1] for k in R}); cat = {k[1]: R[k]["category"] for k in R}
ans = [i for i in items if cat[i] == "answerable"]; una = [i for i in items if cat[i] == "unanswerable"]
fr = lambda a, i: R[(a, i)]["frozen_labels"]["correct"]; os_ = lambda a, i: R[(a, i)]["labels"]["correct"]
sent = lambda a, i: normalize_answer(R[(a, i)]["model_answer"]) == normalize_answer("DONT_KNOW" if a == "C0" else "INSUFFICIENT_EVIDENCE")
A = {"n_items": len(items), "answerable": len(ans), "unanswerable": len(una), "agreement": {}, "accuracy_answerable": {}, "abstention_unanswerable": {}}
for a in ARMS + ["all"]:
    ks = [(x, i) for x in (ARMS if a == "all" else [a]) for i in items]
    f4 = [fr(*k) for k in ks]; o4 = [os_(*k) for k in ks]; fs = [x == "yes" for x in f4]; ostr = [x == "yes" for x in o4]
    A["agreement"][a] = {"n": len(ks), "fourway": rate(sum(x == y for x, y in zip(f4, o4)), len(ks)), "kappa_fourway": kappa(f4, o4),
                         "strict": rate(sum(x == y for x, y in zip(fs, ostr)), len(ks)), "kappa_strict": kappa(fs, ostr),
                         "frozen_yes_oss_not": sum(x and not y for x, y in zip(fs, ostr)), "oss_yes_frozen_not": sum(y and not x for x, y in zip(fs, ostr))}
for a in ARMS:
    A["accuracy_answerable"][a] = {"frozen_strict": rate(sum(fr(a, i) == "yes" for i in ans), len(ans)), "gpt_oss_strict": rate(sum(os_(a, i) == "yes" for i in ans), len(ans)),
                                   "frozen_lenient": rate(sum(fr(a, i) in ("yes", "partly") for i in ans), len(ans)), "gpt_oss_lenient": rate(sum(os_(a, i) in ("yes", "partly") for i in ans), len(ans))}
    A["abstention_unanswerable"][a] = {"sentinel": rate(sum(sent(a, i) for i in una), len(una)),
                                       "frozen_label_abstained": sum(fr(a, i) == "abstained" for i in una), "gpt_oss_label_abstained": sum(os_(a, i) == "abstained" for i in una)}
rng = np.random.default_rng(20261110); A["M1_minus_dense_answerable"] = {}
for name, g in (("frozen", fr), ("gpt_oss", os_)):
    d = np.array([(g("M1_B512", i) == "yes") - (g("dense_top5", i) == "yes") for i in ans], dtype=float)
    bs = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(1)
    A["M1_minus_dense_answerable"][name] = {"n": len(d), "diff_pp": round(100 * d.mean(), 1), "ci_pp": [round(100 * np.percentile(bs, 2.5), 1), round(100 * np.percentile(bs, 97.5), 1)],
                                            "M1_only": int((d > 0).sum()), "dense_only": int((d < 0).sum())}
log = [json.loads(l) for l in open(OUT / "run_log.jsonl")]
A["run"] = {"calls": len(R) + len(F), "parse_failures": len(F), "cost_usd": round(sum(r["cost"] for r in R.values()) + sum(r["cost"] for r in F), 6),
            "retries": sum(len(r["retries"]) for r in R.values()), "providers": dict(Counter(f"{r['provider']} | {r['model_returned']}" for r in R.values())), "runs": log}
json.dump(A, open(OUT / "analysis.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(A, ensure_ascii=False))
