"""Additional analyses (no API calls).
Sets: R500 = stage-1 random sample (the headline external set); LATE223 = all 223 held-out late items (offset 500+ in the top-10 list) =
83 from stage 1 + 140 from stage 2. LATE223 is an exploratory late-answer set and is never pooled into the R500 headline.
Outcome per answer (mutually exclusive): 'abstained' if the generated text normalizes to the arm's sentinel (DONT_KNOW for C0,
INSUFFICIENT_EVIDENCE otherwise); otherwise the judge label (yes / partly / no / abstained-by-judge without the sentinel).
Strict = yes; lenient = yes or partly. Wilson 95%. Paired item bootstrap: 10,000 resamples, numpy default_rng(20261110), percentile."""
import csv, json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; BASE = HERE.parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "bangla-rag"))
from src.phase5_eval import normalize_answer
ARMS = ["C0", "dense_top5_C1", "M1_B512", "M3_BGERerank_B512"]
NAME = {"C0": "C0", "dense_top5_C1": "Dense top-5", "M1_B512": "M1", "M3_BGERerank_B512": "M3"}
SENT = {a: normalize_answer("DONT_KNOW" if a == "C0" else "INSUFFICIENT_EVIDENCE") for a in ARMS}
PAIRS = [("M1_B512", "dense_top5_C1"), ("M3_BGERerank_B512", "M1_B512"), ("M1_B512", "C0"), ("dense_top5_C1", "C0")]

def wilson(k, n, z=1.959963984540054):
    if not n: return [None, None]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]
def rate(k, n): return {"k": k, "n": n, "pct": round(100 * k / n, 1) if n else None, "ci": wilson(k, n)}
def jl(p): return [json.loads(l) for l in open(p)] if p.exists() else []

D = {}   # (arm, item) -> dict(outcome, frozen, oss, gold_in_context)
for stage in (1, 2):
    S = BASE / f"stage{stage}"
    inp = {(r["arm_id"], r["item_id"]): r for r in jl(S / "inputs.jsonl")}
    gen = {(r["arm_id"], r["item_id"]): r for r in jl(S / "gen.jsonl")}
    fro = {(r["arm_id"], r["item_id"]): r["labels"]["correct"] for r in jl(S / "frozen.jsonl") if r.get("labels")}
    oss = {(r["arm_id"], r["item_id"]): r["labels"]["correct"] for r in jl(S / "oss.jsonl") if r.get("labels")}
    for k in inp:
        if k in gen and k in fro and k in oss:
            sent = normalize_answer(gen[k]["text"]) == SENT[k[0]]
            D[k] = {"stage": stage, "frozen": fro[k], "oss": oss[k], "sentinel": sent, "outcome": "abstained" if sent else (fro[k] if fro[k] != "abstained" else "judge-abstained"),
                    "oss_outcome": "abstained" if sent else (oss[k] if oss[k] != "abstained" else "judge-abstained"), "gic": inp[k]["gold_in_context"]}
IT = {r["item_id"]: r["offset_bin"] for r in csv.DictReader(open(ROOT / "results/position_test/phase_b/items.csv")) if r["split"] == "heldout"}
pbin = lambda i: "0-499" if IT[i] in ("0-99", "100-249", "250-499") else "500+" if IT[i] == "500+" else "not in top 10"
R500 = json.load(open(BASE / "sample_500_ids.json"))["ids"]
LATE = sorted(i for i in IT if IT[i] == "500+")
assert len(LATE) == 223 and all((a, i) in D for a in ARMS for i in R500 + LATE), "missing rows"
rng = np.random.default_rng(20261110)

def acc(ids, judge="frozen"):
    out = {}
    for a in ARMS:
        lab = [D[(a, i)][judge] for i in ids]
        out[a] = {"strict": rate(sum(x == "yes" for x in lab), len(lab)), "lenient": rate(sum(x in ("yes", "partly") for x in lab), len(lab))}
    return out
def contrasts(ids, judge, lenient=False):
    ok = (lambda x: x in ("yes", "partly")) if lenient else (lambda x: x == "yes"); out = {}
    for x, y in PAIRS:
        d = np.array([ok(D[(x, i)][judge]) - ok(D[(y, i)][judge]) for i in ids], dtype=float)
        bs = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(1)
        out[f"{NAME[x]} - {NAME[y]}"] = {"n": len(d), "diff_pp": round(100 * d.mean(), 1), "ci_pp": [round(100 * np.percentile(bs, 2.5), 1), round(100 * np.percentile(bs, 97.5), 1)],
                                         "x_only": int((d > 0).sum()), "y_only": int((d < 0).sum())}
    return out
def breakdown(ids, key="outcome"):
    out = {}
    for a in ARMS:
        c = Counter(D[(a, i)][key] for i in ids); n = len(ids)
        out[a] = {o: {"k": c.get(o, 0), "pct": round(100 * c.get(o, 0) / n, 1)} for o in ("yes", "partly", "no", "abstained", "judge-abstained")}; out[a]["n"] = n
    return out
def non_abstained(ids):
    out = {}
    for a in ARMS:
        na = [i for i in ids if not D[(a, i)]["sentinel"]]
        out[a] = {"answered": len(na), "strict": rate(sum(D[(a, i)]["frozen"] == "yes" for i in na), len(na)),
                  "lenient": rate(sum(D[(a, i)]["frozen"] in ("yes", "partly") for i in na), len(na)),
                  "strict_gpt_oss": rate(sum(D[(a, i)]["oss"] == "yes" for i in na), len(na))}
    return out
def deficit(ids, x="M1_B512", y="dense_top5_C1"):
    """How much of the x - y strict deficit is abstention: (1) count decomposition; (2) items y correct and x not, by x's outcome."""
    bx, by = breakdown(ids)[x], breakdown(ids)[y]
    dyes = bx["yes"]["k"] - by["yes"]["k"]
    delta = {o: bx[o]["k"] - by[o]["k"] for o in ("partly", "no", "abstained", "judge-abstained")}
    lost = [i for i in ids if D[(y, i)]["frozen"] == "yes" and D[(x, i)]["frozen"] != "yes"]
    gained = [i for i in ids if D[(x, i)]["frozen"] == "yes" and D[(y, i)]["frozen"] != "yes"]
    return {"yes_diff": dyes, "change_in_other_outcomes": delta, "abstention_share_of_net_deficit_pct": round(100 * delta["abstained"] / -dyes, 1) if dyes < 0 else None,
            "items_y_yes_x_not": len(lost), "their_x_outcomes": dict(Counter(D[(x, i)]["outcome"] for i in lost)),
            "items_x_yes_y_not": len(gained), "their_y_outcomes": dict(Counter(D[(y, i)]["outcome"] for i in gained))}
def overlap(ids, x="M3_BGERerank_B512", y="M1_B512"):
    a = sum(D[(x, i)]["frozen"] == "yes" and D[(y, i)]["frozen"] != "yes" for i in ids); b = sum(D[(y, i)]["frozen"] == "yes" and D[(x, i)]["frozen"] != "yes" for i in ids)
    both = sum(D[(x, i)]["frozen"] == "yes" and D[(y, i)]["frozen"] == "yes" for i in ids)
    return {"n": len(ids), "M3_yes_M1_not": a, "M1_yes_M3_not": b, "both_yes": both, "neither": len(ids) - a - b - both,
            "M3_yes_M1_not_M1_outcomes": dict(Counter(D[(y, i)]["outcome"] for i in ids if D[(x, i)]["frozen"] == "yes" and D[(y, i)]["frozen"] != "yes"))}
def judges(ids):
    return {a: {"frozen_yes_oss_not": sum(D[(a, i)]["frozen"] == "yes" and D[(a, i)]["oss"] != "yes" for i in ids),
                "oss_yes_frozen_not": sum(D[(a, i)]["oss"] == "yes" and D[(a, i)]["frozen"] != "yes" for i in ids)} for a in ARMS}

A = {}
for name, ids in (("R500", R500), ("LATE223", LATE)):
    s = {"n": len(ids), "accuracy_frozen": acc(ids), "accuracy_gpt_oss": acc(ids, "oss"),
         "contrasts": {"frozen_strict": contrasts(ids, "frozen"), "frozen_lenient": contrasts(ids, "frozen", True),
                       "gpt_oss_strict": contrasts(ids, "oss"), "gpt_oss_lenient": contrasts(ids, "oss", True)},
         "outcomes_all": breakdown(ids), "outcomes_all_gpt_oss": breakdown(ids, "oss_outcome"), "non_abstained": non_abstained(ids),
         "judge_disagreement_yes": judges(ids), "deficit_M1_vs_dense": deficit(ids)}
    if name == "R500":
        s["outcomes_by_bin"] = {b: {"n_items": sum(pbin(i) == b for i in ids), **breakdown([i for i in ids if pbin(i) == b])} for b in ("0-499", "500+", "not in top 10")}
        s["deficit_M1_vs_dense_500plus"] = deficit([i for i in ids if pbin(i) == "500+"])
        s["overlap_500plus"] = overlap([i for i in ids if pbin(i) == "500+"])
        s["non_abstained_by_bin"] = {b: non_abstained([i for i in ids if pbin(i) == b]) for b in ("0-499", "500+", "not in top 10")}
    else:
        s["overlap_500plus"] = overlap(ids)
        s["stage2_only_140"] = {"accuracy_frozen": acc([i for i in ids if i not in set(R500)]), "accuracy_gpt_oss": acc([i for i in ids if i not in set(R500)], "oss")}
    A[name] = s
json.dump(A, open(BASE / "analysis_late.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(A, ensure_ascii=False)[:200])
