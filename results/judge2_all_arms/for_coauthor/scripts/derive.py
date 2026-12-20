"""Derived numbers for the co-author report. Reads saved result files only; writes for_coauthor/data/derived.json. No API calls."""
import contextlib, csv, io, json, math, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; FC = HERE.parent; J = FC.parent; ROOT = J.parents[1]
sys.path.insert(0, str(J / "scripts")); sys.path.insert(0, str(ROOT / "experiments/mdpi_revision"))
with contextlib.redirect_stdout(io.StringIO()):
    import run_judge2 as j, run_openrouter as o
jl = lambda p: [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
SEED, B = 20261110, 10000
def wilson(k, n, z=1.959963984540054):
    p = k/n; d = 1+z*z/n; c = (p+z*z/2/n)/d; m = z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/d; return [round(100*max(0, c-m), 1), round(100*min(1, c+m), 1)]
def holm(d):
    s = sorted(d, key=d.get); m = 0; out = {}
    for i, x in enumerate(s): m = max(m, min(1.0, d[x]*(len(s)-i))); out[x] = round(m, 4)
    return out
out = {}
# 1. manuscript families (primary: M1-dense, M1-M2, dense/M1/M2 - C0; sensitivity: M1 vs dense, M2, M3, M4)
C = list(csv.DictReader(open(J / "phase_d_contrasts.csv")))
raw = {}
for r in C:
    if r["family"] in ("family1_strict", "C0_family_strict"): raw.setdefault(r["judge"], {})[r["contrast"]] = float(r["raw_p"])
PRI = ["M1_B512 - dense_top5_C1", "M1_B512 - M2_B512", "dense_top5_C1 - C0", "M1_B512 - C0", "M2_B512 - C0"]
SEN = ["M1_B512 - dense_top5_C1", "M1_B512 - M2_B512", "M1_B512 - M3_BGERerank_B512", "M1_B512 - M4_LLMLingua2_B512"]
out["manuscript_families"] = {jd: {"primary_holm": holm({k: d[k] for k in PRI}), "sensitivity_holm": holm({k: d[k] for k in SEN})} for jd, d in raw.items()}
# 2. labels: frozen and second judge on all 1,874
P, _ = j.load(); O = {(r["arm"], r["item_id"]): r for r in o.R(o.JUDG)}
F = {x: P[x]["frozen"]["correct"] for x in P}; G = {x: O[x]["correct"] for x in P}
out["judged"] = dict(n=len(P), distinct_prompts=len({O[x]["prompt_sha256"] for x in P}), shared_response=sum(bool(O[x].get("shared_response")) for x in P))
LAB = ["yes", "partly", "no", "abstained"]
def agree_ci(keys, strict=False):
    items = sorted({k[1] for k in keys}); ix = {i: n for n, i in enumerate(items)}; M = np.zeros((len(items), 16))
    for k in keys: M[ix[k[1]], LAB.index(F[k])*4 + LAB.index(G[k])] += 1
    def st(m):
        m = m.reshape(-1, 4, 4)
        if strict:
            n = np.zeros((len(m), 2, 2)); n[:, 0, 0] = m[:, 0, 0]; n[:, 0, 1] = m[:, 0, 1:].sum(1); n[:, 1, 0] = m[:, 1:, 0].sum(1); n[:, 1, 1] = m[:, 1:, 1:].sum((1, 2)); m = n
        t = m.sum((1, 2)); a = np.trace(m, axis1=1, axis2=2)/t; e = (m.sum(1)*m.sum(2)).sum(1)/t**2; return a, (a-e)/(1-e)
    a, k = st(M.sum(0)[None]); W = np.random.default_rng(SEED).multinomial(len(items), [1/len(items)]*len(items), size=B) @ M; A, K = st(W)
    q = lambda v: [round(float(x), 4) for x in np.quantile(v, [.025, .975])]
    return dict(n=len(keys), agree=int(round(a[0]*len(keys))), pct=round(100*a[0], 2), ci=q(A*100), kappa=round(float(k[0]), 3), kappa_ci=q(K))
ARMS = ["C0", "dense_top5_C1", "RawTrunc_B512", "M1_B512", "M2_B512", "M3_BGERerank_B512", "M4_LLMLingua2_B512"]
ans = [x for x in P if P[x]["category"] == "answerable"]
out["agreement_census"] = {"all_4way": agree_ci(list(P)), "answerable_strict": agree_ci(ans, True),
    "per_arm_strict": {a: agree_ci([x for x in ans if x[0] == a], True) for a in ARMS}}
cm = Counter((F[x], G[x]) for x in P); out["confusion_4way_frozen_rows"] = [[cm[(r, c)] for c in LAB] for r in LAB]
# 3. Table 9 diagnosis: 100 Gemini sample rows, IPW, census of the same frame
S = json.load(open(ROOT / "results/mdpi_revision/second_judge_sample_200.json"))["rows"]
SG = [r for r in S if r["generator_model"].startswith("gemini")]
OLD = {(r["arm"], r["item_id"]): r["correct"] for r in jl(ROOT / "results/mdpi_revision/checkpoints/judges_second.jsonl") if r["generator_model"].startswith("gemini")}
def ipw(lab):
    w = [(float(r["ipw_weight"]), F[(r["arm"], r["item_id"])] == lab[(r["arm"], r["item_id"])]) for r in SG]
    return dict(observed=sum(a for _, a in w), n=len(w), ipw_pct=round(100*sum(x*a for x, a in w)/sum(x for x, _ in w), 2))
I = set(json.load(open(ROOT / "results/mdpi_revision/groq_subset_100_ids.json"))["item_ids"]); A4 = ["C0", "dense_top5_C1", "M1_B512", "M2_B512"]
frame = [x for x in P if x[0] in A4 and x[1] in I]
hard = {(r["arm"], r["item_id"]) for r in SG if r["is_hard_row"] == "True"}
def is_hard(x):  # sampling rule: Gemini or Qwen abstained, or frozen judge said no/partly; recover from the manifest pools
    return x in hard
pools = {r["arm"]: (int(r["hard_pool_size"]), int(r["easy_pool_size"])) for r in SG}
easy_frame = [x for x in frame if F[x] == "yes"]
out["table9"] = dict(
    sample_old_labels=ipw(OLD), sample_new_labels=ipw(G),
    frame_census=dict(n=len(frame), agree=sum(F[x] == G[x] for x in frame), pct=round(100*sum(F[x] == G[x] for x in frame)/len(frame), 1), per_arm={a: [sum(F[x] == G[x] for x in frame if x[0] == a), sum(x[0] == a for x in frame)] for a in A4}),
    pools_hard_easy=pools,
    sample_by_stratum={s: [sum(F[(r["arm"], r["item_id"])] == OLD[(r["arm"], r["item_id"])] for r in SG if r["stratum"] == s), sum(r["stratum"] == s for r in SG), sorted({r["ipw_weight"] for r in SG if r["stratum"] == s})] for s in ("hard", "easy")},
    frame_frozen_yes_disagree=[sum(F[x] != G[x] for x in easy_frame), len(easy_frame)],
    gemini_4arms_all_items=agree_ci([x for x in P if x[0] in A4]))

ev = Counter(e for r in S for e in (r["hard_evidence"] if isinstance(r["hard_evidence"], list) else eval(r["hard_evidence"])))
easy_by_arm = {}
for a in ("dense_top5_C1", "M1_B512", "M2_B512"):  # hard pools <= 25, so every hard item is in the sample and the rest of the frame is the easy stratum
    h = {r["item_id"] for r in SG if r["arm"] == a and r["stratum"] == "hard"}; e = [i for i in I if i not in h]
    easy_by_arm[a] = dict(hard=len(h), easy=len(e), easy_disagree=sum(F[(a, i)] != G[(a, i)] for i in e), easy_frozen_abstained=sum(F[(a, i)] == "abstained" for i in e))
out["table9"].update(hard_evidence_counts=dict(ev), easy_stratum_census=easy_by_arm,
    sampled_easy_frozen_labels={a: dict(Counter(F[(a, r["item_id"])] for r in SG if r["arm"] == a and r["stratum"] == "easy")) for a in A4})
# 4. held-out recall at B = 512: counts from the audit (phase 4 per-query flags; M3/M4 from the baseline cache)
ab = list(csv.DictReader(open(J / "audit/contrasts_before_after.csv")))
f3 = {r["contrast"]: r for r in ab if r["family"].startswith("3")}
hk = {"M1": int(next(iter(f3.values()))["k_left"])}
for c, r in f3.items(): hk[c.split("_minus_")[1]] = int(r["k_right"])
out["heldout_recall"] = {a: dict(k=k, n=1390, pct=round(100*k/1390, 1), wilson=wilson(k, 1390)) for a, k in hk.items()}
out["heldout_contrasts"] = {r["contrast"]: r["after"] for r in f3.values()}
# 5. Wilson intervals for strict accuracy and abstention per arm, both judges
A = list(csv.DictReader(open(J / "phase_d_arms.csv")))
out["arms"] = [dict(arm=r["arm"], judge=r["judge"], metric=r["metric"], k=int(r["k"]), n=int(r["n"]), pct=round(float(r["pct"]), 1), wilson=wilson(int(r["k"]), int(r["n"]))) for r in A if r["metric"] in ("strict", "abstention_paper")]
# 6. position: share by first-gold rank; held-out 500+ overlap of dense and M3
IT = list(csv.DictReader(open(ROOT / "results/position_test/phase_b/items.csv")))
out["rank_share"] = {s: dict(Counter(r["rank_bin"] for r in IT if r["split"] == s)) for s in ("test", "heldout")}
late = [r for r in IT if r["split"] == "heldout" and r["offset_bin"] == "500+"]
d = {r["item_id"] for r in late if r["recall_dense_top5"] == "1"}; m = {r["item_id"] for r in late if r["recall_M3"] == "1"}
out["heldout_500plus"] = dict(n=len(late), dense=len(d), M3=len(m), both=len(d & m), dense_only=len(d - m), M3_only=len(m - d), M1=sum(r["recall_M1"] == "1" for r in late), M2=sum(r["recall_M2"] == "1" for r in late),
    gold_rank_1_5=sum(r["rank_bin"] not in ("6-10", "none") for r in late), gold_rank_6_10=sum(r["rank_bin"] == "6-10" for r in late))
out["recall_by_bin"] = [r for r in csv.DictReader(open(ROOT / "results/position_test/phase_b/recall_by_bin.csv")) if r["subset"] == "all"]
PD = json.load(open(J / "phase_d.json"))
out["cost"] = PD["cost"]; out["rawtrunc"] = PD["rawtrunc"]; out["repeat_199"] = {k: v for k, v in PD["repeat_199_incl_dry_run"].items() if k != "items"}
out["repeat_129"] = {k: v for k, v in PD["repeat_129"].items() if k != "items"}
out["agreement_phase_d"] = PD["agreement"]
# 7. permutation-test design counts (test items): gold in top 10, needing replacement passages, and whether ranks 11-100 hold enough clean ones
sys.path[:0] = [str(ROOT / "bangla-rag")]
from src.phase3_artifacts import load_parent_texts
from src.compression import contains_answer
TXT = load_parent_texts(); TRK = {r["item_id"]: r["ranking"] for r in jl(ROOT / "results/position_test/test_rankings_top100.jsonl")}
gold = {r["item_id"]: r for r in IT if r["split"] == "test"}
from common import item_rows
GA = {r["item_id"]: r["gold_answer"] for r in item_rows() if r["category"] == "answerable"}
need = [i for i, r in gold.items() if int(r["n_gold_passages"]) > 1]
short = [i for i in need if sum(not contains_answer(TXT[p], [GA[i]])[0] for p in TRK[i][10:100]) < int(gold[i]["n_gold_passages"]) - 1]
out["permutation_design"] = dict(gold_in_top10=sum(r["rank_bin"] != "none" for r in gold.values()), need_replacement=len(need), no_clean_replacement=len(short),
    top10_hash_ok=sum(bool(r["top10_hash_ok"]) for r in jl(ROOT / "results/position_test/test_rankings_top100.jsonl")))
json.dump(out, open(FC / "data/derived.json", "w"), indent=1)
(FC / "data/derived_partial.json").unlink(missing_ok=True)
print(json.dumps({k: out[k] for k in ("heldout_recall", "heldout_500plus", "rank_share", "cost")}, indent=0))
print(json.dumps(out["table9"]["hard_evidence_counts"]), json.dumps(out["table9"]["easy_stratum_census"]))
