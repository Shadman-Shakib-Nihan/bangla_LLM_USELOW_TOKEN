"""Stage-1 analysis (no API calls). External held-out set: 500 TyDi QA Bangla items; never pooled with the 224 test items.
Strict = frozen-judge 'yes'; lenient = 'yes' or 'partly'. Wilson 95% intervals. Paired contrasts: item-level bootstrap,
10,000 resamples, numpy default_rng(20261110), percentile intervals, no p-values.
Position bins use the top-10 list definition (o200k tokens before the first normalized gold match in the ranked top-10 text)."""
import csv, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; S1 = HERE.parent / "stage1"; ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "bangla-rag"))
from src.compression import normalize_for_match as nm
from src.phase5_eval import normalize_answer
ARMS = ["C0", "dense_top5_C1", "M1_B512", "M3_BGERerank_B512"]
NAME = {"C0": "C0", "dense_top5_C1": "Dense top-5", "M1_B512": "M1", "M3_BGERerank_B512": "M3"}
SENT = {"C0": normalize_answer("DONT_KNOW")}; SENT.update({a: normalize_answer("INSUFFICIENT_EVIDENCE") for a in ARMS[1:]})

def wilson(k, n, z=1.959963984540054):
    if n == 0: return [None, None]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]
def rate(k, n): return {"k": k, "n": n, "pct": round(100 * k / n, 1) if n else None, "ci": wilson(k, n)}
def kappa(a, b):
    n = len(a)
    if n == 0: return None
    po = sum(x == y for x, y in zip(a, b)) / n; ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / n / n
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None
def load(k): return {(x["arm_id"], x["item_id"]): x for x in map(json.loads, open(S1 / f"{k}.jsonl"))} if (S1 / f"{k}.jsonl").exists() else {}

inp = {(r["arm_id"], r["item_id"]): r for r in map(json.loads, open(S1 / "inputs.jsonl"))}
gen, fro, oss = load("gen"), load("frozen"), load("oss")
fails = [json.loads(l) for l in open(S1 / "failures.jsonl")] if (S1 / "failures.jsonl").exists() else []
ids = sorted({k[1] for k in inp})
IT = {r["item_id"]: r for r in csv.DictReader(open(ROOT / "results/position_test/phase_b/items.csv")) if r["split"] == "heldout"}
pbin = {i: ("0-499" if IT[i]["offset_bin"] in ("0-99", "100-249", "250-499") else "500+" if IT[i]["offset_bin"] == "500+" else "not in top 10") for i in ids}
gold = {i: inp[("C0", i)]["gold_answer"] for i in ids}
short = {i for i in ids if len(nm(gold[i])) <= 3}
numonly = {i for i in ids if nm(gold[i]).replace(" ", "").replace(",", "").replace(".", "").isdigit()}

def lab(store, a, i):
    x = store.get((a, i))
    return x["labels"]["correct"] if x and x.get("labels") else None
complete = {a: [i for i in ids if lab(fro, a, i) is not None] for a in ARMS}
strict = {a: {i: lab(fro, a, i) == "yes" for i in complete[a]} for a in ARMS}
lenient = {a: {i: lab(fro, a, i) in ("yes", "partly") for i in complete[a]} for a in ARMS}
A = {"n_items": len(ids), "complete_per_arm": {a: len(complete[a]) for a in ARMS}}

# 1. accuracy per arm (frozen judge headline; gpt-oss shown too)
A["accuracy"] = {}
for a in ARMS:
    c = complete[a]; ab = sum(normalize_answer(gen[(a, i)]["text"]) == SENT[a] for i in c)
    oc = [i for i in c if lab(oss, a, i) is not None]
    A["accuracy"][a] = {"strict": rate(sum(strict[a].values()), len(c)), "lenient": rate(sum(lenient[a].values()), len(c)),
                        "abstained_sentinel": rate(ab, len(c)), "labels": dict(Counter(lab(fro, a, i) for i in c)),
                        "gpt_oss_strict": rate(sum(lab(oss, a, i) == "yes" for i in oc), len(oc)),
                        "gpt_oss_lenient": rate(sum(lab(oss, a, i) in ("yes", "partly") for i in oc), len(oc))}

# 2. paired contrasts (item-level bootstrap)
rng = np.random.default_rng(20261110)
def contrast(x, y, store):
    c = [i for i in ids if i in store[x] and i in store[y]]
    d = np.array([store[x][i] - store[y][i] for i in c], dtype=float)
    if not c: return {"n": 0}
    idx = rng.integers(0, len(c), size=(10000, len(c))); bs = d[idx].mean(1)
    return {"n": len(c), "diff_pp": round(100 * d.mean(), 1), "ci_pp": [round(100 * float(np.percentile(bs, 2.5)), 1), round(100 * float(np.percentile(bs, 97.5)), 1)],
            "x_only": int((d > 0).sum()), "y_only": int((d < 0).sum())}
PAIRS = [("M1_B512", "dense_top5_C1"), ("M3_BGERerank_B512", "M1_B512"), ("M1_B512", "C0"), ("dense_top5_C1", "C0")]
A["contrasts_strict"] = {f"{NAME[x]} - {NAME[y]}": contrast(x, y, strict) for x, y in PAIRS}
A["contrasts_lenient"] = {f"{NAME[x]} - {NAME[y]}": contrast(x, y, lenient) for x, y in PAIRS}
oss_strict = {a: {i: lab(oss, a, i) == "yes" for i in ids if lab(oss, a, i) is not None} for a in ARMS}
A["contrasts_strict_gpt_oss"] = {f"{NAME[x]} - {NAME[y]}": contrast(x, y, oss_strict) for x, y in PAIRS}

# 3. accuracy by position bin
A["by_position_bin"] = {}
for b in ("0-499", "500+", "not in top 10"):
    A["by_position_bin"][b] = {a: {"strict": rate(sum(strict[a][i] for i in complete[a] if pbin[i] == b), sum(pbin[i] == b for i in complete[a])),
                                   "lenient": rate(sum(lenient[a][i] for i in complete[a] if pbin[i] == b), sum(pbin[i] == b for i in complete[a]))} for a in ARMS}
    A["by_position_bin"][b]["n_items"] = sum(pbin[i] == b for i in ids)
A["contrasts_by_bin_strict"] = {}
for b in ("0-499", "500+"):
    sub = {a: {i: v for i, v in strict[a].items() if pbin[i] == b} for a in ARMS}
    A["contrasts_by_bin_strict"][b] = {f"{NAME[x]} - {NAME[y]}": contrast(x, y, sub) for x, y in PAIRS[:2]}

# 4. accuracy given gold present / absent in the arm's own context; 5. evidence recall
A["given_evidence"], A["recall"] = {}, {}
for a in ARMS[1:]:
    pres = [i for i in complete[a] if inp[(a, i)]["gold_in_context"]]; absn = [i for i in complete[a] if not inp[(a, i)]["gold_in_context"]]
    A["given_evidence"][a] = {"present": {"strict": rate(sum(strict[a][i] for i in pres), len(pres)), "lenient": rate(sum(lenient[a][i] for i in pres), len(pres))},
                              "absent": {"strict": rate(sum(strict[a][i] for i in absn), len(absn)), "lenient": rate(sum(lenient[a][i] for i in absn), len(absn))}}
    A["recall"][a] = rate(sum(inp[(a, i)]["gold_in_context"] for i in ids), len(ids))

# 6. sensitivity subsets
A["sensitivity"] = {}
for name, sset in (("gold <= 3 chars", short), ("number-only gold", numonly), ("gold > 3 chars", set(ids) - short)):
    A["sensitivity"][name] = {"n_items": len(sset), **{a: {"strict": rate(sum(strict[a][i] for i in complete[a] if i in sset), sum(i in sset for i in complete[a])),
                                                          "lenient": rate(sum(lenient[a][i] for i in complete[a] if i in sset), sum(i in sset for i in complete[a]))} for a in ARMS}}

# 7. agreement frozen vs gpt-oss-120b
A["agreement"] = {}
for a in ARMS + ["all"]:
    arms = ARMS if a == "all" else [a]
    pr = [(lab(fro, x, i), lab(oss, x, i)) for x in arms for i in ids if lab(fro, x, i) is not None and lab(oss, x, i) is not None]
    f4, o4 = [p[0] for p in pr], [p[1] for p in pr]; fs, os_ = [x == "yes" for x in f4], [x == "yes" for x in o4]
    A["agreement"][a] = {"n": len(pr), "fourway": rate(sum(x == y for x, y in pr), len(pr)), "kappa_fourway": kappa(f4, o4),
                         "strict": rate(sum(x == y for x, y in zip(fs, os_)), len(pr)), "kappa_strict": kappa(fs, os_),
                         "frozen_yes_oss_not": sum(x and not y for x, y in zip(fs, os_)), "oss_yes_frozen_not": sum(y and not x for x, y in zip(fs, os_))}

# 8. run statistics
allrows = list(gen.values()) + list(fro.values()) + list(oss.values()) + fails
ts = sorted(r["at"] for r in allrows)
logs = [json.loads(l) for l in open(S1 / "run_log.jsonl")] if (S1 / "run_log.jsonl").exists() else []
A["run"] = {"successful_calls": {"gen": len(gen), "frozen": len(fro), "oss": len(oss)}, "failed_calls": len(fails),
            "failures_by_kind": dict(Counter(f["failed_kind"] for f in fails)),
            "spend_usd": round(sum(r.get("cost", 0) for r in allrows), 4),
            "spend_by_kind": {k: round(sum(r.get("cost", 0) for r in v.values()), 4) for k, v in (("gen", gen), ("frozen", fro), ("oss", oss))},
            "calls_with_retries": sum(bool(r.get("retries")) for r in allrows), "retry_attempts": sum(len(r.get("retries") or []) for r in allrows),
            "retry_codes": dict(Counter(x.split(":")[0] for r in allrows for x in (r.get("retries") or []))),
            "gen_reasoning_tokens": sum(r.get("reasoning_tokens", 0) for r in gen.values()),
            "frozen_reasoning_tokens": sum(r.get("reasoning_tokens", 0) for r in fro.values()),
            "gen_finish": dict(Counter(r["finish_reason"] for r in gen.values())),
            "providers": dict(Counter((r["provider"], r["model_returned"]) and f"{r['provider']} | {r['model_returned']}" for r in allrows if r.get("provider"))),
            "first_call_utc": ts[0] if ts else None, "last_call_utc": ts[-1] if ts else None, "runs": logs}
json.dump(A, open(S1 / "analysis.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(A, ensure_ascii=False, indent=1))
