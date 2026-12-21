"""Figures for the co-author report, from for_coauthor/data/derived.json and saved result files. Black-and-white readable: every arm has its own marker and hatch as well as colour."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
FC = Path(__file__).resolve().parents[1]; OUT = FC / "figures"; OUT.mkdir(exist_ok=True)
D = json.load(open(FC / "data/derived.json"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#444444", "ytick.color": "#191919", "grid.color": "#e6e6e6", "savefig.dpi": 220})
INK, SUB = "#191919", "#666666"
ST = {  # one style per arm, used in every chart
 "C0": ("C0 (no context)", "#7a7a7a", "o", ""), "dense_top5_C1": ("Dense top-5", "#257de0", "s", "///"), "RawTrunc_B512": ("RawTrunc", "#00b894", "v", "..."),
 "M1_B512": ("M1 truncation", "#f47230", "D", "xxx"), "M2_B512": ("M2 sentence sel.", "#6a4ce2", "^", "\\\\\\"), "M3_BGERerank_B512": ("M3 rerank", "#008a17", "P", "---"),
 "M4_LLMLingua2_B512": ("M4 LLMLingua-2", "#ec4647", "X", "+++")}
ALIAS = {"dense_top5": "dense_top5_C1", "M1": "M1_B512", "M2": "M2_B512", "M3": "M3_BGERerank_B512", "M4": "M4_LLMLingua2_B512", "M2_B512": "M2_B512", "M3_BGERerank_B512": "M3_BGERerank_B512", "M4_LLMLingua2_B512": "M4_LLMLingua2_B512"}
ORDER = ["C0", "dense_top5_C1", "RawTrunc_B512", "M1_B512", "M2_B512", "M3_BGERerank_B512", "M4_LLMLingua2_B512"]
def save(fig, name): fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig)
def box(ax, x, y, w, h, text, fc="#ffffff", ec=INK, bold=False, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal", wrap=True)
def arrow(ax, a, b, txt=None):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=SUB, lw=1.3))
    if txt: ax.text((a[0]+b[0])/2, (a[1]+b[1])/2 + 0.12, txt, ha="center", fontsize=8, color=SUB)
# 1 workflow
fig, ax = plt.subplots(figsize=(10.4, 3.1)); ax.set_xlim(0, 12); ax.set_ylim(1.15, 4.0); ax.axis("off")
steps = [("1. Audit", "Recompute every\npaper number\nfrom raw records"), ("2. Second\njudge", "gpt-oss-120b on\nall 1,874\nanswers"), ("3. Corrected\nnumbers", "Fixed contrasts,\nQwen table,\nfigures"),
         ("4. Held-out\nrecall", "Evidence recall\non 1,390\nquestions"), ("5. Position\nanalysis", "Where the\nanswer sits"), ("6. Permu-\ntation test", "Gold passage\nmoved to fixed\nranks (recall)"),
         ("7. Held-out\naccuracy", "500 random +\n223 late items,\ntwo judges"), ("8. Manuscript\nchanges", "OLD/NEW text\nfor\nmanuscripts 15")]
for i, (t, s_) in enumerate(steps):
    x = 0.05 + i*1.5; box(ax, x, 2.3, 1.3, 1.0, t, fc="#f2f2f2", bold=True, fs=7.9); ax.text(x + 0.65, 2.1, s_, ha="center", va="top", fontsize=7.4, color=INK)
    if i < len(steps) - 1: arrow(ax, (x + 1.33, 2.8), (x + 1.52, 2.8))
ax.text(6, 3.7, "Revision workflow (left to right)", ha="center", fontsize=11, fontweight="bold", color=INK)
save(fig, "fig1_workflow.png")
# 2 judging design
fig, ax = plt.subplots(figsize=(9.6, 4.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
ax.text(1.4, 5.65, "Context arms (B = 512)", ha="center", fontsize=9.5, fontweight="bold")
for i, a in enumerate(ORDER):
    lab, c, m, h = ST[a]; y = 4.95 - i*0.68
    ax.add_patch(FancyBboxPatch((0.15, y), 2.5, 0.5, boxstyle="round,pad=0.02,rounding_size=0.06", fc="white", ec=c, lw=1.6, hatch=h))
    ax.text(1.4, y + 0.25, lab, ha="center", va="center", fontsize=8.6, bbox=dict(fc="white", ec="none", pad=0.6))
    ax.annotate("", xy=(3.35, 2.95), xytext=(2.68, y + 0.25), arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.8))
box(ax, 3.35, 1.95, 3.0, 2.0, "Generator\ngemini-3.1-flash-lite\n\n1,874 answers:\n224 answerable × 7 arms\n+ 51 unanswerable × 6 arms\n(RawTrunc: answerable only)", fs=8.1)
box(ax, 7.0, 3.55, 4.8, 1.75, "Frozen judge: gemini-3.5-flash-lite\n(original labels, temperature 0)", fs=8.6, fc="#f2f2f2")
box(ax, 7.0, 0.65, 4.8, 1.75, "Second judge: openai/gpt-oss-120b\nvia OpenRouter, routed only to Groq\ntemperature 0, seed 20261110, low reasoning", fs=8.6, fc="#f2f2f2")
arrow(ax, (6.38, 3.3), (6.98, 4.4)); arrow(ax, (6.38, 2.6), (6.98, 1.5))
ax.text(9.4, 2.95, "Both judges see the same frozen prompt:\nquestion, gold answer, context sent, model answer.\nNeither sees the arm name.", ha="center", va="center", fontsize=8.3, color=INK)
ax.text(9.4, 0.25, "Output used: correctness label (yes / partly / no / abstained)", ha="center", fontsize=8, color=SUB)
save(fig, "fig2_judging_design.png")
# 3 strict accuracy per arm, both judges
arms = {(r["arm"], r["judge"], r["metric"]): r for r in D["arms"]}
fig, ax = plt.subplots(figsize=(7.4, 4.0))
for i, a in enumerate(ORDER):
    lab, c, m, h = ST[a]
    for dj, (jd, face, off) in enumerate((("frozen", c, -0.17), ("gpt-oss-120b", "white", 0.17))):
        r = arms[(a, jd, "strict")]; y = len(ORDER) - 1 - i + off
        ax.errorbar(r["pct"], y, xerr=[[r["pct"] - r["wilson"][0]], [r["wilson"][1] - r["pct"]]], fmt=m, ms=8, mfc=face, mec=c, ecolor=c, elinewidth=1.6, capsize=3, mew=1.6)
        ax.text(r["wilson"][1] + 1, y, f'{r["pct"]:.1f}', va="center", fontsize=8, color=INK)
ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([ST[a][0] for a in ORDER][::-1]); ax.set_xlim(25, 100); ax.grid(axis="x")
ax.set_xlabel("Strict accuracy on 224 answerable items (%), 95% Wilson interval")
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, label="Frozen judge (Gemini)"), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="Second judge (gpt-oss-120b)")], loc="lower right", frameon=False, fontsize=8.5)
save(fig, "fig3_strict_both_judges.png")
# 4 forest
import csv
C = {(r["contrast"], r["judge"]): r for r in csv.DictReader(open(FC.parent / "phase_d_contrasts.csv")) if r["family"] in ("family1_strict", "C0_family_strict")}
MF = D["manuscript_families"]
rows = [("M1_B512 - dense_top5_C1", "M1 − Dense top-5", "dense_top5_C1"), ("M1_B512 - RawTrunc_B512", "M1 − RawTrunc", "RawTrunc_B512"), ("M1_B512 - M2_B512", "M1 − M2", "M2_B512"),
        ("M1_B512 - M3_BGERerank_B512", "M1 − M3", "M3_BGERerank_B512"), ("M1_B512 - M4_LLMLingua2_B512", "M1 − M4", "M4_LLMLingua2_B512"),
        None, ("dense_top5_C1 - C0", "Dense top-5 − C0", "dense_top5_C1"), ("M1_B512 - C0", "M1 − C0", "M1_B512"), ("M2_B512 - C0", "M2 − C0", "M2_B512")]
fig, ax = plt.subplots(figsize=(7.6, 5.0)); y = len(rows); labels = []; ys = []
for r in rows:
    y -= 1
    if r is None: ax.axhline(y, color="#cccccc", lw=0.8, ls=":"); continue
    key, lab, a = r; c, m = ST[a][1], ST[a][2]; ys.append(y); labels.append(lab)
    for jd, face, off in (("frozen", c, 0.17), ("gpt-oss-120b", "white", -0.17)):
        x = C[(key, jd)]; d, lo, hi = float(x["delta_pp"]), float(x["lo_pp"]), float(x["hi_pp"])
        ax.errorbar(d, y + off, xerr=[[d - lo], [hi - d]], fmt=m, ms=7, mfc=face, mec=c, ecolor=c, capsize=3, elinewidth=1.5, mew=1.5)
        p = MF[jd]["primary_holm"].get(key, MF[jd]["sensitivity_holm"].get(key))
        ax.text(53, y + off, f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]" + ("   (no test)" if p is None else f"   p={p:.3f}" if p >= 0.001 else "   p<0.001"), va="center", fontsize=7.6, color=INK)
ax.axvline(0, color=INK, lw=0.8); ax.set_yticks(ys); ax.set_yticklabels(labels); ax.set_xlim(-10, 52); ax.grid(axis="x")
ax.set_xlabel("Paired difference in strict accuracy (percentage points), 95% bootstrap interval")
ax.text(53, len(rows) - 0.35, "Δ [95% CI]   Holm p", fontsize=7.8, fontweight="bold", color=INK)
ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, label="Frozen judge"), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="Second judge")], loc="upper right", bbox_to_anchor=(0.98, 0.98), frameon=False, fontsize=8.5)
save(fig, "fig4_forest_contrasts.png")
# 5 agreement per arm
A = D["agreement_census"]["per_arm_strict"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
for i, a in enumerate(ORDER):
    lab, c, m, h = ST[a]; r = A[a]; y = len(ORDER) - 1 - i
    a1.errorbar(r["pct"], y, xerr=[[r["pct"] - r["ci"][0]], [r["ci"][1] - r["pct"]]], fmt=m, ms=8, mfc=c, mec=c, ecolor=c, capsize=3)
    a1.text(r["ci"][1] + 0.3, y, f'{r["agree"]}/{r["n"]}', va="center", fontsize=8)
    a2.errorbar(r["kappa"], y, xerr=[[r["kappa"] - r["kappa_ci"][0]], [r["kappa_ci"][1] - r["kappa"]]], fmt=m, ms=8, mfc=c, mec=c, ecolor=c, capsize=3)
    a2.text(r["kappa_ci"][1] + 0.01, y, f'{r["kappa"]:.2f}', va="center", fontsize=8)
a1.set_yticks(range(len(ORDER))); a1.set_yticklabels([ST[a][0] for a in ORDER][::-1]); a1.set_xlim(84, 102); a2.set_xlim(0.65, 1.02)
a1.set_xlabel("Raw agreement, strict decision (%)"); a2.set_xlabel("Cohen's kappa"); a1.grid(axis="x"); a2.grid(axis="x")
a1.set_title("a  Agreement", loc="left", fontsize=10); a2.set_title("b  Kappa", loc="left", fontsize=10)
save(fig, "fig5_agreement_per_arm.png")
# 6 abstention
fig, ax = plt.subplots(figsize=(7.0, 3.3)); AB = [a for a in ORDER if a != "RawTrunc_B512"]
for i, a in enumerate(AB):
    lab, c, m, h = ST[a]; r = arms[(a, "frozen", "abstention_paper")]; y = len(AB) - 1 - i
    ax.errorbar(r["pct"], y, xerr=[[r["pct"] - r["wilson"][0]], [r["wilson"][1] - r["pct"]]], fmt=m, ms=8, mfc=c, mec=c, ecolor=c, capsize=3, elinewidth=1.6)
    ax.text(r["wilson"][1] + 1.5, y, f'{r["pct"]:.1f}% ({r["k"]}/{r["n"]})', va="center", fontsize=8)
ax.set_yticks(range(len(AB))); ax.set_yticklabels([ST[a][0] for a in AB][::-1]); ax.set_xlim(0, 110); ax.grid(axis="x")
ax.set_xlabel("Abstention on 51 unanswerable items (%), 95% Wilson interval")
save(fig, "fig6_abstention.png")
# 7 held-out recall
H = D["heldout_recall"]; HO = ["dense_top5", "M1", "M2_B512", "M3_BGERerank_B512", "M4_LLMLingua2_B512"]
fig, ax = plt.subplots(figsize=(6.8, 3.2))
for i, a in enumerate(HO):
    lab, c, m, h = ST[ALIAS[a]]; r = H[a]; ax.bar(i, r["pct"], color="white", edgecolor=c, hatch=h, lw=1.6, width=0.62)
    ax.errorbar(i, r["pct"], yerr=[[r["pct"] - r["wilson"][0]], [r["wilson"][1] - r["pct"]]], color=INK, capsize=4, lw=1.1)
    ax.text(i, r["wilson"][1] + 1.5, f'{r["pct"]:.1f}%\n({r["k"]:,})', ha="center", fontsize=8)
ax.set_xticks(range(len(HO))); ax.set_xticklabels([ST[ALIAS[a]][0].replace(" ", "\n", 1) for a in HO]); ax.set_ylim(0, 105)
ax.set_ylabel("Evidence recall (%)\n1,390 held-out questions"); ax.grid(axis="y")
save(fig, "fig7_heldout_recall.png")
# 8 rank share
RS = D["rank_share"]; bins = ["1", "2", "3", "4-5", "6-10", "none"]
fig, ax = plt.subplots(figsize=(7.0, 3.2)); w = 0.38
for j, (s, n, fc, h, lab) in enumerate((("test", 224, "#444444", "", "Test (224 answerable)"), ("heldout", 1390, "white", "///", "Held-out (1,390)"))):
    v = [100*RS[s].get(b, 0)/n for b in bins]
    ax.bar([i + (j - 0.5)*w for i in range(len(bins))], v, w, color=fc, edgecolor="#444444", hatch=h, label=lab, lw=1)
    for i, b in enumerate(bins): ax.text(i + (j - 0.5)*w, v[i] + 1.2, f"{RS[s].get(b, 0)}", ha="center", fontsize=7.5)
ax.set_xticks(range(len(bins))); ax.set_xticklabels(["1", "2", "3", "4–5", "6–10", "not in\ntop 10"]); ax.set_xlabel("Rank of the first passage that contains the gold string")
ax.set_ylabel("Share of items (%)"); ax.legend(frameon=False, fontsize=8.5); ax.grid(axis="y"); ax.set_ylim(0, 88)
save(fig, "fig8_rank_share.png")
# 9 recall by offset bin
RB = [r for r in D["recall_by_bin"] if r["by"] == "offset_bin" and r["bin"] in ("0-99", "100-249", "250-499", "500+")]
ob = ["0-99", "100-249", "250-499", "500+"]
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True)
for ax, s, title in ((axs[0], "test", "a  Test (224 answerable)"), (axs[1], "heldout", "b  Held-out (1,390)")):
    rr = {r["bin"]: r for r in RB if r["split"] == s}
    for a in ["dense_top5", "M1", "M2", "M3"]:
        lab, c, m, h = ST[ALIAS[a]]; lw = 2.6 if a in ("M1", "M3") else 1.4
        ax.plot(range(4), [float(rr[b][f"{a}_pct"]) for b in ob], marker=m, color=c, lw=lw, ms=8 if a in ("M1", "M3") else 6, label=lab, ls="-" if a in ("M1", "M3") else "--")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{b}\n(n={rr[b]['n']})" for b in ob]); ax.set_title(title, loc="left", fontsize=10); ax.grid(axis="y")
    ax.set_xlabel("Tokens before the first gold string (top-10 list)")
axs[0].set_ylabel("Evidence recall at B = 512 (%)"); axs[0].set_ylim(-3, 105); axs[1].legend(frameon=False, fontsize=8.5, loc="lower left")
save(fig, "fig9_recall_by_offset.png")
# ---- held-out accuracy (results/heldout_accuracy), permutation test (results/position_test/phase_c) ----
ROOT = FC.parents[2]; HA = ROOT / "results/heldout_accuracy"
S1 = json.load(open(HA / "stage1/analysis.json")); LA = json.load(open(HA / "analysis_late.json"))
HARMS = ["C0", "dense_top5_C1", "M1_B512", "M3_BGERerank_B512"]
# 10 held-out accuracy: (a) per arm, both judges; (b) by position bin, frozen judge
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 3.9), gridspec_kw={"width_ratios": [1, 1.35]})
for i, a in enumerate(HARMS):
    lab, c, m, h = ST[a]; y = len(HARMS) - 1 - i
    for key, face, off in (("strict", c, 0.14), ("gpt_oss_strict", "white", -0.14)):
        r = S1["accuracy"][a][key]
        a1.errorbar(r["pct"], y + off, xerr=[[r["pct"] - r["ci"][0]], [r["ci"][1] - r["pct"]]], fmt=m, ms=7, mfc=face, mec=c, ecolor=c, capsize=3, mew=1.5)
        a1.text(r["ci"][1] + 0.6, y + off, f'{r["pct"]:.1f}', va="center", fontsize=7.6)
a1.set_yticks(range(len(HARMS))); a1.set_yticklabels([ST[a][0] for a in HARMS][::-1]); a1.set_xlim(50, 80); a1.grid(axis="x")
a1.set_xlabel("Strict accuracy, 500 random items (%)"); a1.set_title("a  Both judges", loc="left", fontsize=10)
a1.legend(handles=[Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, label="Frozen judge"), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="Second judge")], loc="lower left", frameon=False, fontsize=7.8)
bins = ["0-499", "500+", "not in top 10"]; w = 0.2
for j, a in enumerate(HARMS):
    lab, c, m, h = ST[a]
    for i, b in enumerate(bins):
        r = S1["by_position_bin"][b][a]["strict"]; x = i + (j - 1.5)*w
        a2.bar(x, r["pct"], w*0.92, color="white", edgecolor=c, hatch=h, lw=1.4, label=lab if i == 0 else None)
        a2.errorbar(x, r["pct"], yerr=[[r["pct"] - r["ci"][0]], [r["ci"][1] - r["pct"]]], color=INK, capsize=2, lw=0.9)
a2.set_xticks(range(3)); a2.set_xticklabels([f'{b.replace("-", "–")}\n(n={S1["by_position_bin"][b]["n_items"]})' for b in bins]); a2.set_ylim(0, 100); a2.grid(axis="y")
a2.set_xlabel("Tokens before the first gold string (top-10 list)"); a2.set_ylabel("Strict accuracy, frozen judge (%)"); a2.set_title("b  By answer position", loc="left", fontsize=10)
a2.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper right")
save(fig, "fig10_heldout_accuracy.png")
# 11 outcome breakdown: 500 random and 223 late
OC = [("yes", "Yes", "#3a3a3a", ""), ("partly", "Partly", "#8c8c8c", ""), ("no", "No", "#d6d6d6", "///"), ("abstained", "Abstained (sentinel)", "white", "xx"), ("judge-abstained", "Abstained (judge only)", "white", "..")]
fig, axs = plt.subplots(1, 2, figsize=(10.0, 3.0), sharey=True)
for ax, key, title in ((axs[0], "R500", "a  500 random items"), (axs[1], "LATE223", "b  223 late items (exploratory)")):
    for i, a in enumerate(HARMS):
        y = len(HARMS) - 1 - i; left = 0; o = LA[key]["outcomes_all"][a]
        for k, lab, fc, h in OC:
            v = o[k]["pct"]; ax.barh(y, v, left=left, color=fc, edgecolor="#444444", hatch=h, lw=0.7, height=0.62, label=lab if i == 0 else None)
            if v >= 7: ax.text(left + v/2, y, f'{o[k]["k"]}', ha="center", va="center", fontsize=7.4, color="white" if k in ("yes", "partly") else INK,
                               bbox=None if k in ("yes", "partly") else dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
            left += v
    ax.set_xlim(0, 100); ax.set_xlabel("Share of answers (%), labels: counts"); ax.set_title(title, loc="left", fontsize=10)
axs[0].set_yticks(range(len(HARMS))); axs[0].set_yticklabels([ST[a][0] for a in HARMS][::-1])
axs[0].legend(frameon=False, fontsize=7.6, ncol=5, loc="upper left", bbox_to_anchor=(0.0, -0.28))
save(fig, "fig11_outcomes.png")
# 12 permutation test: recall by target rank
PC = [r for r in csv.DictReader(open(ROOT / "results/position_test/phase_c/phase_c_recall.csv")) if r["row_type"] == "aggregate"]
RK = ["1", "2", "3", "5", "7", "10"]
PST = {"M1": ST["M1_B512"], "RawTrunc": ST["RawTrunc_B512"], "DenseTop5": ST["dense_top5_C1"], "M2": ST["M2_B512"], "M3": ST["M3_BGERerank_B512"], "FullTop10": ("Full top-10 (reference)", "#191919", "*", "")}
fig, ax = plt.subplots(figsize=(7.6, 3.9))
for arm, (lab, c, m, h) in PST.items():
    pts = [(int(r["group_value"]), float(r["recall_pct"]), float(r["ci_low"]), float(r["ci_high"])) for r in PC if r["group"] == "rank" and r["arm"] == arm and r["recall_pct"] != ""]
    x = [p[0] for p in pts]; yv = [p[1] for p in pts]; lw = 2.4 if arm in ("M1", "M3") else 1.3
    ax.errorbar(x, yv, yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]], marker=m, color=c, lw=lw, ms=7, capsize=2.5, label=lab, ls="-" if arm in ("M1", "M3") else "--")
sh = next(r for r in PC if r["group"] == "shuffle_pooled")
ax.axhline(float(sh["recall_pct"]), color=SUB, lw=1.0, ls=":"); ax.text(10.2, float(sh["recall_pct"]) + 2, f'M1, shuffled order (pooled): {sh["recall_pct"]}%', ha="right", fontsize=7.6, color=SUB)
ax.set_xticks([int(k) for k in RK]); ax.set_xlabel("Rank at which the gold passage was placed (205 test items)"); ax.set_ylabel("Evidence recall at B = 512 (%)")
ax.set_ylim(-3, 105); ax.grid(axis="y"); ax.legend(frameon=False, fontsize=7.8, loc="center left", bbox_to_anchor=(1.0, 0.5))
save(fig, "fig12_permutation.png")
print(sorted(p.name for p in OUT.iterdir()))
