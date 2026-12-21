"""Final manuscript figures (A-C) and LaTeX tables (1-4). No API calls; reads saved result files only; writes only under results/final_figures/.
Style: the rcParams of experiments/mdpi_revision/plot_style.py (Arial, MDPI print sizes, Okabe-Ito colours), copied here so that importing it
(which creates a folder under results/mdpi_revision) is not needed. Every series also differs in marker, line style or hatch, so the figures
read in grayscale and for colour-blind readers.
Numbers come from:
  results/position_test/phase_c/phase_c_recall.csv              (Fig A, Table 3)
  results/heldout_accuracy/analysis_late.json                    (Fig C, Tables 1-2)
  results/heldout_accuracy/stage1/analysis.json                  (Fig B, frozen judge by bin)
  results/heldout_accuracy/stage1/oss.jsonl + results/position_test/phase_b/items.csv  (Fig B, gpt-oss judge by bin: computed per item,
      same bin rule and Wilson interval as analyze_stage1.py; the frozen-judge bins are recomputed the same way and checked against analysis.json)
  results/latency/summary.json                                   (Table 4)"""
import csv, json, math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[3]; OUT = ROOT / "results/final_figures"
FIG = OUT / "figures"; TAB = OUT / "tables"; FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
HA = ROOT / "results/heldout_accuracy"; PC = ROOT / "results/position_test/phase_c/phase_c_recall.csv"

# ---------- style (values from experiments/mdpi_revision/plot_style.py) ----------
avail = {f.name for f in font_manager.fontManager.ttflist}
matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [f for f in ["Arial", "Helvetica", "DejaVu Sans"] if f in avail] or ["DejaVu Sans"],
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.8, "axes.edgecolor": "#333333", "axes.labelcolor": "#222222", "xtick.color": "#333333", "ytick.color": "#333333",
    "lines.linewidth": 1.6, "lines.markersize": 4.5, "patch.linewidth": 0.8, "hatch.linewidth": 0.7, "grid.color": "#D9D9D9", "grid.linewidth": 0.5,
    "axes.grid": False, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42, "ps.fonttype": 42})
INK = "#222222"
COL = {"C0": "#7F7F7F", "dense": "#0072B2", "RawTrunc": "#D55E00", "M1": "#009E73", "M2": "#E69F00", "M3": "#CC79A7"}   # Okabe-Ito
def style_axis(ax):
    ax.grid(axis="y")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(direction="out", length=2.5, width=0.7, pad=2.0)
def panel(ax, s): ax.text(0.012, 0.985, s, transform=ax.transAxes, ha="left", va="top", fontsize=8.5, fontweight="bold", color=INK, zorder=20)
def save(fig, stem):
    fig.savefig(FIG / f"{stem}.pdf", format="pdf"); fig.savefig(FIG / f"{stem}.png", format="png", dpi=300); plt.close(fig)

def wilson(k, n, z=1.959963984540054):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]

# ---------- data ----------
AGG = [r for r in csv.DictReader(open(PC)) if r["row_type"] == "aggregate"]
def pc(group, value, arm):
    r = [x for x in AGG if x["group"] == group and x["group_value"] == str(value) and x["arm"] == arm]
    assert len(r) == 1, (group, value, arm); r = r[0]
    return None if not r["recall_pct"] else {"n": int(r["n"]), "pct": float(r["recall_pct"]), "ci": [float(r["ci_low"]), float(r["ci_high"])]}
S1 = json.load(open(HA / "stage1/analysis.json")); LA = json.load(open(HA / "analysis_late.json")); LT = json.load(open(ROOT / "results/latency/summary.json"))
ARMS = ["C0", "dense_top5_C1", "M1_B512", "M3_BGERerank_B512"]; NAME = {"C0": "C0 (no context)", "dense_top5_C1": "Dense top-5", "M1_B512": "M1 truncation", "M3_BGERerank_B512": "M3 rerank"}
KEY = {"C0": "C0", "dense_top5_C1": "dense", "M1_B512": "M1", "M3_BGERerank_B512": "M3"}
MK = {"C0": "o", "dense_top5_C1": "s", "M1_B512": "^", "M3_BGERerank_B512": "P"}

# per-item judge labels for the 500 random items, by position bin (rule of analyze_stage1.py)
ids500 = json.load(open(HA / "sample_500_ids.json"))["ids"]
OB = {r["item_id"]: r["offset_bin"] for r in csv.DictReader(open(ROOT / "results/position_test/phase_b/items.csv")) if r["split"] == "heldout"}
pbin = lambda i: "0-499" if OB[i] in ("0-99", "100-249", "250-499") else "500+" if OB[i] == "500+" else "not in top 10"
def labels(kind): return {(r["arm_id"], r["item_id"]): r["labels"]["correct"] for r in map(json.loads, open(HA / f"stage1/{kind}.jsonl")) if r.get("labels")}
LAB = {"frozen": labels("frozen"), "oss": labels("oss")}
BYBIN = {}
for j in ("frozen", "oss"):
    for b in ("0-499", "500+"):
        for a in ARMS:
            its = [i for i in ids500 if pbin(i) == b]; k = sum(LAB[j][(a, i)] == "yes" for i in its)
            BYBIN[(j, b, a)] = {"k": k, "n": len(its), "pct": round(100 * k / len(its), 1), "ci": wilson(k, len(its))}
for b in ("0-499", "500+"):                                    # check the recomputation against the saved analysis
    for a in ARMS:
        s = S1["by_position_bin"][b][a]["strict"]; m = BYBIN[("frozen", b, a)]
        assert (s["k"], s["n"], s["pct"], s["ci"]) == (m["k"], m["n"], m["pct"], m["ci"]), (b, a, s, m)
NB = {b: S1["by_position_bin"][b]["n_items"] for b in ("0-499", "500+")}

# ---------- Figure A: permutation recall by target rank ----------
RANKS = [1, 2, 3, 5, 7, 10]
fig, ax = plt.subplots(figsize=(5.6, 3.1))
SER = [("M1", "M1", "M1 truncation", "^", "-", True), ("RawTrunc", "RawTrunc", "RawTrunc (ranks 1–5 only)", "D", (0, (4, 2)), False),
       ("M2", "M2", "M2 sentence selection", "v", (0, (1, 1.2)), True), ("M3", "M3", "M3 rerank", "P", "-", True)]
for arm, ck, lab, mk, ls, filled in SER:
    pts = [(r, pc("rank", r, arm)) for r in RANKS]; pts = [(r, v) for r, v in pts if v]
    x = [r for r, _ in pts]; y = [v["pct"] for _, v in pts]
    ax.fill_between(x, [v["ci"][0] for _, v in pts], [v["ci"][1] for _, v in pts], color=COL[ck], alpha=0.16, lw=0, zorder=2)
    ax.plot(x, y, ls=ls, marker=mk, color=COL[ck], mfc=COL[ck] if filled else "none", mec=COL[ck], ms=8.5 if arm == "RawTrunc" else 5,
            lw=1.1 if arm == "RawTrunc" else 1.6, label=lab, zorder=6 if arm == "M1" else 4)   # RawTrunc: large open diamonds drawn around M1's triangles
d5 = [r for r in RANKS if pc("rank", r, "DenseTop5")]; ft = [r for r in RANKS if pc("rank", r, "FullTop10")]
assert all(pc("rank", r, "DenseTop5")["pct"] == 100.0 for r in d5) and all(pc("rank", r, "FullTop10")["pct"] == 100.0 for r in ft)
ax.plot([min(ft), max(ft)], [100, 100], ls=(0, (5, 3)), color="#555555", lw=1.0, zorder=3, label="Full top-10 (by construction)")
ax.plot([min(d5), max(d5)], [100, 100], ls=(0, (2, 2)), color=COL["dense"], lw=1.4, zorder=3, label="Dense top-5, ranks 1–5 (by construction)")
n = pc("rank", 1, "M1")["n"]
ax.set_xticks(RANKS); ax.set_xlim(0.6, 10.4); ax.set_ylim(-3, 106)
ax.set_xlabel(f"Rank at which the gold passage was placed (n = {n} test items)"); ax.set_ylabel("Evidence recall at B = 512 (%)")
style_axis(ax); ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=2.6)
save(fig, "figA_permutation_recall")

# ---------- Figure B: held-out accuracy by answer position ----------
fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.7), sharey=True)
for ax, b, pl in zip(axs, ("0-499", "500+"), ("a", "b")):
    for x, a in enumerate(ARMS):
        f = BYBIN[("frozen", b, a)]; o = BYBIN[("oss", b, a)]; c = COL[KEY[a]]
        ax.errorbar(x - 0.09, f["pct"], yerr=[[f["pct"] - f["ci"][0]], [f["ci"][1] - f["pct"]]], fmt=MK[a], color=c, mfc=c, mec=c, ms=6, capsize=2.5, elinewidth=1.0, zorder=4)
        ax.plot(x + 0.17, o["pct"], MK[a], ms=4, mfc="white", mec=c, mew=1.0, zorder=5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["C0", "Dense\ntop-5", "M1", "M3"]); ax.set_xlim(-0.5, 3.5)
    ax.set_title(f"Gold string at token {b.replace('-', '–')} (n = {NB[b]})", fontsize=8.5); style_axis(ax); panel(ax, pl)
axs[0].set_ylim(0, 100); axs[0].set_ylabel("Strict accuracy (%)")
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=INK, mfc=INK, ms=5, label="Frozen judge (95% Wilson interval)"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=4, label="gpt-oss-120b judge")], loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=7.5)
fig.text(0.5, -0.15, "Answer position: tokens before the first gold string in the dense top-10 list; 500 random held-out questions", ha="center", fontsize=7.5, color="#333333")
save(fig, "figB_heldout_accuracy_by_position")

# ---------- Figure C: late-answer set outcomes ----------
OC = LA["LATE223"]["outcomes_all"]; N = LA["LATE223"]["n"]
CATS = [("yes", "Yes", "#1A1A1A", ""), ("partly", "Partly", "#8C8C8C", ""), ("no", "No", "#D9D9D9", "////"), ("abst", "Abstention", "white", "xxxx")]
fig, ax = plt.subplots(figsize=(5.6, 2.3))
for y, a in enumerate(ARMS):
    o = OC[a]; assert o["n"] == N
    vals = {"yes": o["yes"]["k"], "partly": o["partly"]["k"], "no": o["no"]["k"], "abst": o["abstained"]["k"] + o["judge-abstained"]["k"]}
    assert sum(vals.values()) == N, a
    left = 0
    for k, lab, fc, h in CATS:
        w = 100 * vals[k] / N
        ax.barh(y, w, left=left, height=0.62, color=fc, hatch=h, edgecolor="#333333", lw=0.6)
        if w >= 6:
            ax.text(left + w / 2, y, str(vals[k]), ha="center", va="center", fontsize=7, color="white" if k == "yes" else INK,
                    bbox=None if k in ("yes", "partly") else dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
        left += w
ax.set_yticks(range(4)); ax.set_yticklabels([NAME[a] for a in ARMS]); ax.invert_yaxis(); ax.set_xlim(0, 100)
ax.set_xlabel(f"Share of answers (%), late-answer set, n = {N} questions (labels: counts)")
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(direction="out", length=2.5, width=0.7)
ax.legend(handles=[Patch(fc=fc, hatch=h, ec="#333333", lw=0.6, label=lab) for _, lab, fc, h in CATS], loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4, handlelength=1.6)
save(fig, "figC_late_answer_outcomes")

# ---------- LaTeX tables ----------
def f1(x): return f"{x:.1f}"
def pci(d): return f"{f1(d['pct'])} [{f1(d['ci'][0])}, {f1(d['ci'][1])}]"
def dci(d): return f"{d['diff_pp']:+.1f} [{d['ci_pp'][0]:+.1f}, {d['ci_pp'][1]:+.1f}]".replace("-", "$-$")
SH = {"C0": "C0 (no context)", "dense_top5_C1": "Dense top-5", "M1_B512": "M1 (truncation, $B=512$)", "M3_BGERerank_B512": "M3 (rerank, $B=512$)"}
def tex(name, body): (TAB / f"{name}.tex").write_text(body)

# Table 1: held-out accuracy, 500 random questions
R = LA["R500"]
for a in ARMS:   # the two saved analyses agree
    assert R["accuracy_frozen"][a]["strict"]["pct"] == S1["accuracy"][a]["strict"]["pct"] and R["accuracy_gpt_oss"][a]["strict"]["pct"] == S1["accuracy"][a]["gpt_oss_strict"]["pct"]
rows = "\n".join(f"{SH[a]} & {pci(R['accuracy_frozen'][a]['strict'])} & {pci(R['accuracy_frozen'][a]['lenient'])} & {pci(R['accuracy_gpt_oss'][a]['strict'])} & {pci(R['accuracy_gpt_oss'][a]['lenient'])} \\\\" for a in ARMS)
tex("table1_heldout_accuracy", f"""% Source: results/heldout_accuracy/analysis_late.json (R500.accuracy_frozen, R500.accuracy_gpt_oss)
\\begin{{tabular}}{{lcccc}}
\\toprule
 & \\multicolumn{{2}}{{c}}{{Frozen judge}} & \\multicolumn{{2}}{{c}}{{gpt-oss-120b judge}} \\\\
\\cmidrule(lr){{2-3}}\\cmidrule(lr){{4-5}}
Arm & Strict & Lenient & Strict & Lenient \\\\
\\midrule
{rows}
\\bottomrule
\\end{{tabular}}
% Accuracy (%) on {R['n']} random held-out questions, a separate external set never pooled with the 224 test items. 95% Wilson intervals in brackets.
% Strict = judged correct; lenient = correct or partly correct. Abstentions count as wrong (every held-out question is answerable).
""")

# Table 2: late-answer set with paired contrasts
L2 = LA["LATE223"]
rows = "\n".join(f"{SH[a]} & {pci(L2['accuracy_frozen'][a]['strict'])} & {pci(L2['accuracy_frozen'][a]['lenient'])} & {pci(L2['accuracy_gpt_oss'][a]['strict'])} & {pci(L2['accuracy_gpt_oss'][a]['lenient'])} \\\\" for a in ARMS)
CK = ["frozen_strict", "frozen_lenient", "gpt_oss_strict", "gpt_oss_lenient"]
crow = "\n".join(f"{c.replace(' - ', ' $-$ ')} & " + " & ".join(dci(L2["contrasts"][k][c]) for k in CK) + " \\\\" for c in L2["contrasts"]["frozen_strict"])
tex("table2_late_answer_set", f"""% Source: results/heldout_accuracy/analysis_late.json (LATE223.accuracy_frozen, LATE223.accuracy_gpt_oss, LATE223.contrasts)
\\begin{{tabular}}{{lcccc}}
\\toprule
 & \\multicolumn{{2}}{{c}}{{Frozen judge}} & \\multicolumn{{2}}{{c}}{{gpt-oss-120b judge}} \\\\
\\cmidrule(lr){{2-3}}\\cmidrule(lr){{4-5}}
 & Strict & Lenient & Strict & Lenient \\\\
\\midrule
\\multicolumn{{5}}{{l}}{{\\textit{{Accuracy (\\%), 95\\% Wilson interval}}}} \\\\
{rows}
\\midrule
\\multicolumn{{5}}{{l}}{{\\textit{{Paired difference (percentage points), 95\\% item-bootstrap interval}}}} \\\\
{crow}
\\bottomrule
\\end{{tabular}}
% Exploratory late-answer set: all {L2['n']} held-out questions whose gold string starts at token 500 or later in the dense top-10 list
% (selected on answer position; never pooled with the 500 random questions). Abstentions count as wrong. Bootstrap: 10,000 resamples, seed 20261110; no p-values.
% C0 is judge-dependent: report both judges.
""")

# Table 3: permutation recall by rank, all items and clean vs replaced
def cell(v): return "---" if v is None else pci(v)
nall = pc("rank", 1, "M1")["n"]; ncl = pc("robustness", "clean:1", "M1")["n"]; nrp = pc("robustness", "replaced:1", "M1")["n"]
r1 = "\n".join(f"{r} & " + " & ".join(cell(pc("rank", r, a)) for a in ("M1", "RawTrunc", "M2", "M3")) + " \\\\" for r in RANKS)
r2 = "\n".join(f"{r} & " + " & ".join(cell(pc("robustness", f"{s}:{r}", a)) for s in ("clean", "replaced") for a in ("M1", "M2", "M3")) + " \\\\" for r in RANKS)
tex("table3_permutation_recall", f"""% Source: results/position_test/phase_c/phase_c_recall.csv (aggregate rows: group=rank and group=robustness)
\\begin{{tabular}}{{ccccc}}
\\toprule
\\multicolumn{{5}}{{l}}{{\\textit{{(a) All items, n = {nall}}}}} \\\\
Target rank & M1 & RawTrunc & M2 & M3 \\\\
\\midrule
{r1}
\\bottomrule
\\end{{tabular}}

\\vspace{{0.6em}}
\\begin{{tabular}}{{ccccccc}}
\\toprule
\\multicolumn{{7}}{{l}}{{\\textit{{(b) Clean items (n = {ncl}) vs.\\ replaced items (n = {nrp})}}}} \\\\
 & \\multicolumn{{3}}{{c}}{{Clean}} & \\multicolumn{{3}}{{c}}{{Replaced}} \\\\
\\cmidrule(lr){{2-4}}\\cmidrule(lr){{5-7}}
Target rank & M1 & M2 & M3 & M1 & M2 & M3 \\\\
\\midrule
{r2}
\\bottomrule
\\end{{tabular}}
% Evidence recall (%) at B = 512 when the gold passage is placed at the target rank; 95% item-bootstrap intervals.
% ---: RawTrunc reads only the top 5. Dense top-5 (ranks 1-5) and full top-10 contain the gold passage by construction (100%).
% Clean: one natural gold-bearing passage; replaced: extra gold-bearing passages were replaced. M2/M3 natural-order contexts were verified against saved artifacts, not by a fresh rebuild.
""")

# Table 4: latency per stage
LR = LT["per_run"]["ac_run3"]; TC = LT["tokens_and_cost"]["arms"]
NM = {"retrieval": "Retrieval (shared)", "M1": "M1 truncation", "M2": "M2 sentence selection", "M3": "M3 rerank (10 passages)", "M4": "M4 LLMLingua-2"}
AM = {"M1": "M1_B512", "M2": "M2_B512", "M3": "M3_BGERerank_B512", "M4": "M4_LLMLingua2_B512"}
rows = []
for s in ("retrieval", "M1", "M2", "M3", "M4"):
    x = LR[s]; t = x.get("total_with_retrieval"); tok = "---" if s == "retrieval" else f1(TC[AM[s]]["answerable_224"]["context_o200k_mean"])
    rows.append(f"{NM[s]} & {'CPU' if s == 'M1' else 'GPU (MPS)'} & {f1(x['median_ms'])} & {f1(x['p95_ms'])} & " + ("---" if t is None else f"{f1(t['median_ms'])} / {f1(t['p95_ms'])}") + f" & {x['peak_rss_mb']} & {tok} \\\\")
dense_tok = f1(TC["dense_top5_C1"]["answerable_224"]["context_o200k_mean"])
tex("table4_latency", f"""% Source: results/latency/summary.json (per_run.ac_run3; tokens_and_cost.arms.*.answerable_224.context_o200k_mean)
\\begin{{tabular}}{{llccccc}}
\\toprule
Stage & Device & Median (ms) & p95 (ms) & Retrieval + stage, median / p95 (ms) & Peak memory (MB) & Context tokens \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
% Per query, {LT['n_items']} answerable test items, one CPU thread, models loaded once, 5 discarded warm-ups; torch.mps.synchronize() before each clock read.
% Peak memory: peak resident set size of the stage's process (excludes GPU memory allocated through MPS). Measured on an Apple M2 laptop with 8 GB, on AC power.
% Context tokens: mean over the 224 answerable test items, counted with the o200k_base tokenizer (tiktoken); dense top-5 without a budget: {dense_tok}.
""")

# ---------- Figure D: answer position, test vs held-out (fig:position_dist) ----------
# Source: results/position_test/phase_b/items.csv (columns split, rank_bin, offset_bin, offset_top10)
IR = list(csv.DictReader(open(ROOT / "results/position_test/phase_b/items.csv")))
SPL = [("test", "Test split", COL["dense"], ""), ("heldout", "Held-out", "white", "////")]
NS = {sp: sum(r["split"] == sp for r in IR) for sp, *_ in SPL}
assert all((r["rank_bin"] == "none") == (r["offset_bin"] == "none") for r in IR)
RB = [("1", "1"), ("2", "2"), ("3", "3"), ("4-5", "4–5"), ("6-10", "6–10"), ("none", "Not in\ntop 10")]
OBN = [("0-99", "0–99"), ("100-249", "100–\n249"), ("250-499", "250–\n499"), ("500+", "500+"), ("none", "Not in\ntop 10")]
CNT = {}
for col, bins in (("rank_bin", RB), ("offset_bin", OBN)):
    for sp, *_ in SPL:
        c = [sum(r["split"] == sp and r[col] == b for r in IR) for b, _ in bins]; assert sum(c) == NS[sp], (col, sp); CNT[(col, sp)] = c
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={"width_ratios": [6, 5]})
for ax, col, bins, xl, pl in ((axs[0], "rank_bin", RB, "Rank of the first gold passage", "a"), (axs[1], "offset_bin", OBN, "Tokens before the first gold string in the top-10 list", "b")):
    w = 0.38
    for j, (sp, lab, fc, h) in enumerate(SPL):
        c = CNT[(col, sp)]; pct = [100 * k / NS[sp] for k in c]; xs = [i + (j - 0.5) * w for i in range(len(bins))]
        ax.bar(xs, pct, w, color=fc, hatch=h, edgecolor=COL["dense"] if sp == "test" else "#333333", lw=0.7, label=f"{lab} (n = {NS[sp]:,})")
        for x, y, k in zip(xs, pct, c): ax.text(x, y + 1.2, str(k), ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.set_xticks(range(len(bins))); ax.set_xticklabels([l for _, l in bins]); ax.set_xlabel(xl); ax.set_ylim(0, 90); style_axis(ax)
    ax.text(-0.13, 1.02, pl, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5, fontweight="bold", color=INK)
axs[0].set_ylabel("Share of items (%)")
bx = 2.5   # boundary between the 250-499 and 500+ bins
axs[1].axvline(bx, ls=(0, (1, 1.5)), color=INK, lw=1.1, zorder=1)
axs[1].text(bx + 0.06, 88, "512-token\nbudget", ha="left", va="top", fontsize=7, color=INK)
axs[0].legend(loc="upper right")
save(fig, "figD_position_dist")
n_early = {sp: sum(1 for r in IR if r["split"] == sp and r["offset_top10"] and 500 <= int(r["offset_top10"]) < 512) for sp, *_ in SPL}
(FIG / "figD_position_dist_caption.tex").write_text(f"""% Source: results/position_test/phase_b/items.csv
\\begin{{figure}}[t]
\\centering
\\includegraphics[width=\\linewidth]{{figD_position_dist.pdf}}
\\caption{{Where answers occur in the dense ranked list, test split (n = {NS['test']}) vs.\\ held-out questions (n = {NS['heldout']:,}).
(a)~Share of items by the rank of the first gold-bearing passage.
(b)~Share of items by the number of o200k tokens before the first gold string when the top-10 passages are concatenated in rank order.
Numbers on the bars are item counts. The dotted line marks the 512-token budget; it is drawn at the 500-token bin edge, so the 500+ bin also holds
{n_early['test']} test and {n_early['heldout']} held-out items whose gold string starts at tokens 500--511, inside the budget.
``Not in top 10'': no gold string in the ten passages.}}
\\label{{fig:position_dist}}
\\end{{figure}}
""")
print("ok")
