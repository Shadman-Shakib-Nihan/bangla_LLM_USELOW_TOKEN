"""Phase D: every arm and contrast under both judges. Same bootstrap/Holm as audit_contrasts.py."""
import contextlib, csv, io, json, math, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import run_judge2 as j, run_openrouter as o
with contextlib.redirect_stdout(io.StringIO()): import audit_contrasts as ac
import numpy as np
from common import write_json
P, reused = j.load()
O = {(r["arm"], r["item_id"]): r for r in o.R(o.JUDG)}; RESP = {r["prompt_sha256"]: r for r in o.R(o.RESP)}
assert set(O) == set(P) and len(P) == 1874 and all(O[x]["prompt_sha256"] == P[x]["frozen"]["prompt_sha256"] for x in P)
assert all(r["provider"] == "Groq" and r["model"] == j.MODEL for r in RESP.values())
J = {"frozen": {x: P[x]["frozen"] for x in P}, "gpt-oss-120b": O}
ANS, UNA, ARMS = ac.ANS, ac.UNA, ["C0", "dense_top5_C1", "M1_B512", "RawTrunc_B512", "M2_B512", "M3_BGERerank_B512", "M4_LLMLingua2_B512"]
strict = lambda r: int(r["correct"] == "yes")
paper = lambda r: int(r["correct"] == "abstained" or r["abstain_appropriate"] == "yes")  # definition used in the paper
anyab = lambda r: int(r["correct"] == "abstained")
appr = lambda r: int(r["abstain_appropriate"] == "yes")
def rate(v):
    v = np.asarray(v, float); idx = np.random.default_rng(ac.SEED).integers(0, len(v), size=(ac.RESAMPLES, len(v))); m = v[idx].mean(axis=1)
    return dict(k=int(v.sum()), n=len(v), pct=100 * v.mean(), lo=100 * float(np.quantile(m, .025)), hi=100 * float(np.quantile(m, .975)))
def wilson(k, n, z=1.959963984540054):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; m = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d; return [100*max(0, c-m), 100*min(1, c+m)]
def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n; ca, cb = Counter(a), Counter(b); pe = sum(ca[l]*cb[l] for l in ca) / n / n
    return None if pe >= 1 else (po - pe) / (1 - pe)
res = dict(seed=ac.SEED, resamples=ac.RESAMPLES)
METR = [("strict", ANS, strict), ("abstention_paper", UNA, paper), ("any_abstention", UNA, anyab), ("abstain_appropriate_only", UNA, appr)]
res["arms"] = {n: {a: {m: rate([f(L[(a, i)]) for i in it]) for m, it, f in METR if (a, it[0]) in L} for a in ARMS} for n, L in J.items()}
def contrasts(L, pairs, items, f):
    out = {f"{a} - {b}": ac.boot([f(L[(a, i)]) for i in items], [f(L[(b, i)]) for i in items]) for a, b in pairs if (b, items[0]) in L}
    for k, p in ac.holm({k: v["p"] for k, v in out.items()}).items(): out[k]["holm"] = p
    return out
V = ["dense_top5_C1", "M2_B512", "M3_BGERerank_B512", "M4_LLMLingua2_B512", "RawTrunc_B512"]; M1 = "M1_B512"
FAM = {"family1_strict": ([(M1, b) for b in V], ANS, strict), "C0_family_strict": ([(a, "C0") for a in ("dense_top5_C1", M1, "M2_B512")], ANS, strict),
       **{f"family2_{m}": ([(M1, b) for b in V], UNA, f) for m, _, f in METR[1:]}}
res["contrasts"] = {fam: {n: contrasts(L, *s) for n, L in J.items()} for fam, s in FAM.items()}
res["agreement"] = {}
for a in ARMS + ["all"]:
    ks = [x for x in P if a in ("all", x[0])]; g = {}
    for nm, sel, f in (("strict", "answerable", strict), ("abstained_all_items", None, anyab), ("abstention_paper_unanswerable", "un", paper), ("abstain_appropriate_unanswerable", "un", lambda r: r["abstain_appropriate"]), ("correct_4way", None, lambda r: r["correct"])):
        s = [x for x in ks if sel is None or (P[x]["category"] == "answerable") == (sel == "answerable")]
        if not s: continue
        u, v = [f(J["frozen"][x]) for x in s], [f(O[x]) for x in s]; g[nm] = dict(n=len(s), agree=sum(p == q for p, q in zip(u, v)), kappa=kappa(u, v), frozen_higher=sum(p != q for p, q in zip(u, v)))
        if nm == "strict": g[nm].update(frozen_yes_oss_not=sum(p > q for p, q in zip(u, v)), oss_yes_frozen_not=sum(p < q for p, q in zip(u, v)))
        g[nm].pop("frozen_higher")
    res["agreement"][a] = g
def flips(ref):
    out = {}
    for lab in ("correct", "supported", "abstain_appropriate"):
        for sub, s in (("all", list(ref)), ("abstaining", [x for x in ref if ref[x]["correct"] == "abstained"]), ("abstaining_unanswerable", [x for x in ref if ref[x]["correct"] == "abstained" and P[x]["category"] != "answerable"])):
            k = sum(ref[x][lab] != O[x][lab] for x in s); out[f"{lab}|{sub}"] = dict(flips=k, n=len(s), pct=100*k/len(s), ci95=wilson(k, len(s)), kappa=kappa([ref[x][lab] for x in s], [O[x][lab] for x in s]))
    for nm, f, want in (("strict", strict, True), ("abstention_paper", paper, False)):
        s = [x for x in ref if (P[x]["category"] == "answerable") == want]; out[f"metric:{nm}"] = dict(flips=sum(f(ref[x]) != f(O[x]) for x in s), n=len(s))
    out["items"] = [dict(arm=x[0], item=x[1], category=P[x]["category"], **{l: [ref[x][l], O[x][l]] for l in ("correct", "supported", "abstain_appropriate") if ref[x][l] != O[x][l]}) for x in ref if any(ref[x][l] != O[x][l] for l in ("correct", "supported", "abstain_appropriate"))]
    return out
G70 = {(r["arm"], r["item_id"]): r for r in o.R(j.JUDGMENTS)}
res["repeat_129"], res["repeat_199_incl_dry_run"] = flips(reused), flips({**reused, **G70})
res["reused_129_by_arm_strict"] = {a: dict(groq=sum(strict(reused[x]) for x in reused if x[0] == a and P[x]["category"] == "answerable"), openrouter=sum(strict(O[x]) for x in reused if x[0] == a and P[x]["category"] == "answerable"), n=sum(x[0] == a and P[x]["category"] == "answerable" for x in reused)) for a in ("C0", "dense_top5_C1", M1, "M2_B512")}
h = lambda x: P[x]["frozen"]["prompt_sha256"]
res["rawtrunc"] = dict(n=224, identical_prompt_to_M1=sum(h(("RawTrunc_B512", i)) == h((M1, i)) for i in ANS), identical_context=sum(P[("RawTrunc_B512", i)]["frozen"]["context_sent"] == P[(M1, i)]["frozen"]["context_sent"] for i in ANS), identical_answer=sum(P[("RawTrunc_B512", i)]["answer"] == P[(M1, i)]["answer"] for i in ANS))
def verdict(c): return "sig+" if c["holm"] < .05 and c["delta_pp"] > 0 else "sig-" if c["holm"] < .05 else "ns"
res["conclusion_changes"] = [(f, k, verdict(v), verdict(d["gpt-oss-120b"][k])) for f, d in res["contrasts"].items() for k, v in d["frozen"].items() if verdict(v) != verdict(d["gpt-oss-120b"][k])]
t = [r["at"] for r in RESP.values()]; res["cost"] = dict(calls=len(RESP), tokens=sum(r["usage"]["total_tokens"] for r in RESP.values()), usd=sum(r["cost"] for r in RESP.values()) + o.PHASE0_SPEND, first=min(t), last=max(t), failures=len(o.R(o.FAIL)))
write_json(j.OUT / "phase_d.json", res)
N = ["frozen", "gpt-oss-120b"]; pf = lambda p: "<0.001" if p < .001 else f"{p:.3f}"; kf = lambda k: "undefined" if k is None else f"{k:.3f}"
r_ = lambda d: f"{d['pct']:.1f}% ({d['k']}/{d['n']}) [{d['lo']:.1f}, {d['hi']:.1f}]"
c_ = lambda d: f"{d['delta_pp']:+.2f} [{d['lo_pp']:+.2f}, {d['hi_pp']:+.2f}]"
m = ["# Phase D: both judges", "", "Frozen = gemini-3.5-flash-lite; second = openai/gpt-oss-120b (Groq via OpenRouter). 95% item-level bootstrap, seed 20261110, 10,000 resamples.", "", "## Arms", "| Arm | Strict, frozen | Strict, second | Abstention (paper), frozen | Abstention (paper), second |", "|---|---|---|---|---|"]
for a in ARMS: m.append("| " + " | ".join([a] + [r_(res["arms"][n][a][k]) if k in res["arms"][n][a] else "n/a" for k in ("strict", "abstention_paper") for n in N]) + " |")
for fam, d in res["contrasts"].items():
    m += ["", f"## {fam}", "| Contrast (pp) | Frozen | Holm p | Second | Holm p |", "|---|---|---|---|---|"] + [f"| {k} | {c_(v)} | {pf(v['holm'])} | {c_(d[N[1]][k])} | {pf(d[N[1]][k]['holm'])} |" for k, v in d["frozen"].items()]
names = list(res["agreement"]["all"]); m += ["", "## Agreement between judges (agree/n, kappa)", "| Arm | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
for a, g in res["agreement"].items(): m.append(f"| {a} | " + " | ".join(f"{g[x]['agree']}/{g[x]['n']} ({100*g[x]['agree']/g[x]['n']:.1f}%), {kf(g[x]['kappa'])}" if x in g else "n/a" for x in names) + " |")
for t_ in ("repeat_129", "repeat_199_incl_dry_run"):
    m += ["", f"## {t_}: direct Groq vs OpenRouter", "| Label, subset | Flips | Rate [Wilson 95%] | Kappa |", "|---|---|---|---|"] + [f"| {k} | {v['flips']}/{v['n']} | " + (f"{v['pct']:.1f}% [{v['ci95'][0]:.1f}, {v['ci95'][1]:.1f}] | {kf(v['kappa'])} |" if "pct" in v else " | |") for k, v in res[t_].items() if k != "items"]
m += ["", "## Other", f"- RawTrunc vs M1: {res['rawtrunc']}", f"- Significance changes (frozen, second): {res['conclusion_changes'] or 'none'}", f"- Cost: {res['cost']}", f"- 129 pairs, strict yes: {res['reused_129_by_arm_strict']}"]
(j.OUT / "phase_d.md").write_text("\n".join(m) + "\n"); print("\n".join(m)); print("FLIPS", *res["repeat_129"]["items"], sep="\n"); print({a: (g["strict"]["frozen_yes_oss_not"], g["strict"]["oss_yes_frozen_not"]) for a, g in res["agreement"].items()})
with open(j.OUT / "phase_d_contrasts.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["family", "contrast", "judge", "n", "k_left", "k_right", "delta_pp", "lo_pp", "hi_pp", "raw_p", "holm_p"])
    for f, d in res["contrasts"].items():
        for n in N:
            for k, v in d[n].items(): w.writerow([f, k, n, v["n"], v["k_a"], v["k_b"], *(round(v[q], 4) for q in ("delta_pp", "lo_pp", "hi_pp", "p", "holm"))])
with open(j.OUT / "phase_d_arms.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["arm", "judge", "metric", "k", "n", "pct", "lo", "hi"])
    for n in N:
        for a, d in res["arms"][n].items():
            for k, v in d.items(): w.writerow([a, n, k, v["k"], v["n"], *(round(v[q], 3) for q in ("pct", "lo", "hi"))])
