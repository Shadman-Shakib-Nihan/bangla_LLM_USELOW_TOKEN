"""Corrected frozen-judge numbers, Figure 3, Figure 7 and the Qwen table. Writes only to corrected/."""
import contextlib, copy, csv, io, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
with contextlib.redirect_stdout(io.StringIO()): import audit_contrasts as ac
import qwen_full_metrics as qm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
C = ac.ROOT / "results/judge2_all_arms/corrected"; C.mkdir(exist_ok=True)
pub = json.load(open(ac.MD / "qwen_full_275_metrics.json"))
asis = qm.build_metrics()
assert all(asis[s][g] == pub[s][g] for s in ("answerable", "unanswerable") for g in ("gemini", "qwen")), "published file not reproduced"
def load_qwen_fixed():   # join on item, arm AND generator
    gens, _ = qm_load(); lab = {}
    for r in qm._latest_by_call_id(qm.read_jsonl(qm.QWEN_JUDGMENT_PATH)).values():
        g = ac.gens.get(str(r.get("generation_call_id")))
        if g and g["model"] == qm.GEN_QWEN and r["status"] == "ok" and r["judge_parse_ok"]: lab[qm._key(str(g["item_id"]), str(g["arm_id"]))] = r
    return gens, lab
qm_load = qm.load_qwen; qm.load_qwen = load_qwen_fixed
fix = qm.build_metrics(); fix["correction"] = "Judge labels joined on item, arm and generator. The published file let labels for Gemini's answers overwrite Qwen's on the 100-item subset."
for r in ac.q: assert fix["answerable"]["qwen"][r["arm"]]["strict"]["k"] == r["strict_correct"] and fix["unanswerable"]["qwen"][r["arm"]]["appropriate_abstention"]["k"] == r["abstain_correct"]
json.dump(fix, open(C / "qwen_full_275_metrics_corrected.json", "w"), indent=2, ensure_ascii=False)
def conv(v): return dict(n=v["n"], k_left=v["k_a"], k_right=v["k_b"], delta_pp=round(v["delta_pp"], 4), ci95_pp=[round(v["lo_pp"], 4), round(v["hi_pp"], 4)], p_boot=v["p"], **({"holm_p": v["holm"]} if "holm" in v else {}))
m = copy.deepcopy(ac.master); F = m["fixes"]; H = F["fix7_holm_families"] = {}
desc = {"family1": ("Strict accuracy vs M1 (n=224)", ac.f1), "family2": ("Abstention vs M1 (n=51): abstained, or abstain_appropriate=yes. RawTrunc has no unanswerable generations, so m=4", ac.f2), "family3": ("Held-out answer-evidence recall vs M1 (n=1,390)", ac.f3), "family4": ("Qwen strict accuracy vs M1, paired", ac.f4)}
for k, (d, f) in desc.items(): H[k] = dict(m=sum(v is not None for v in f.values()), description=d, contrasts={f"M1_B512_minus_{a}": conv(v) if v else None for a, v in f.items()})
H["family4"]["itt_M1_B512_minus_dense_top5_C1"] = conv(next(r["new"] for r in ac.rows if r["family"].startswith("4b")))
H["C0_family"] = dict(m=3, description="Separate family, strict accuracy vs C0 (n=224)", contrasts={f"{a}_minus_C0": conv(v) for (a, _), v in ac.fc.items()})
D = fix["answerable"]["qwen"]["dense_top5_C1"]; rate = lambda k, n: dict(k=k, n=n, rate=round(k / n, 6), wilson95=[qm.rate(k, n)["wilson95"][0], qm.rate(k, n)["wilson95"][1]])
F["fix2_cd_0095"]["qwen_dense_top5_answerable"] = dict(paired_n223=D, itt_n224=dict(n=224, strict=rate(D["strict"]["k"], 224), lenient=rate(D["lenient"]["k"], 224), note="cd_0095 counted as failure"))
F["fix3_telugu_judge_validity"]["judge_prompt_file"] = "results/judge_validation/model_judge_v1/judge_prompt_FROZEN.md"
m["models"]["judge"] = "gemini-3.5-flash-lite (api_seed 20261112, frozen prompt SHA 8b1457fc...)"
m["sources"]["qwen_full_275_metrics"] = "results/judge2_all_arms/corrected/qwen_full_275_metrics_corrected.json"
m["qwen_table"] = {s: fix[s]["qwen"] for s in ("answerable", "unanswerable")}
m["corrections"] = ["fix7 families recomputed on full samples with a fresh seed-20261110 generator per contrast", "family4 signs are now M1 minus the other arm", "family3 filled from existing per-item recall", "C0 family added", "fix2 dense counts, Qwen table, judge model name and prompt path corrected", "Telugu blocks, table1_rows and audit_summary are unchanged"]
json.dump(m, open(C / "manuscript_numbers_corrected.json", "w"), indent=2, ensure_ascii=False)
# Qwen table
rows = []
for a, lab in (("C0", "C0"), ("dense_top5_C1", "dense_top5 (paired)"), ("ITT", "dense_top5 (ITT)"), ("M1_B512", "M1_B512"), ("M2_B512", "M2_B512")):
    src = "dense_top5_C1" if a == "ITT" else a; A, U = fix["answerable"]["qwen"][src], fix["unanswerable"]["qwen"][src]["appropriate_abstention"]; pA, pU = pub["answerable"]["qwen"][src], pub["unanswerable"]["qwen"][src]["appropriate_abstention"]
    n = 224 if a == "ITT" else A["n"]; f = lambda k, n: (lambda w: f"{100*k/n:.1f}% ({k}/{n}) [{100*w[0]:.1f},{100*w[1]:.1f}]")(qm.rate(k, n)["wilson95"])
    rows.append([lab, f(A["strict"]["k"], n), f(A["lenient"]["k"], n), f(U["k"], 51), f"{100*(51-U['k'])/51:.1f}% ({51-U['k']}/51)", f"{pA['strict']['k']}, {pA['lenient']['k']}, {pU['k']}"])
hd = ["Arm (Qwen)", "Strict (Wilson 95%)", "Lenient (Wilson 95%)", "Abstention (Wilson 95%)", "Unans. hallucination", "Published counts (strict, lenient, abstention)"]
csv.writer(open(C / "qwen_table_corrected.csv", "w", newline="")).writerows([hd] + rows)
(C / "qwen_table_corrected.md").write_text("\n".join("| " + " | ".join(r) + " |" for r in [hd, ["---"] * 6] + rows) + "\n")
# figures
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
short = {"dense_top5_C1": "M1 − dense_top5", "RawTrunc_B512": "M1 − RawTrunc", "M2_B512": "M1 − M2", "M4_LLMLingua2_B512": "M1 − M4", "M3_BGERerank_B512": "M1 − M3"}
fig, axs = plt.subplots(1, 2, figsize=(10, 3.9)); data3 = {}
for ax, f, t, x in ((axs[0], ac.f1, "A. Bangla test (N=224 answerable)", "Δ strict accuracy (pp), 95% bootstrap CI"), (axs[1], ac.f3, "B. Held-out recall (N=1,390)", "Δ answer-evidence recall (pp), 95% bootstrap CI")):
    ks = [k for k in short if k in f]; y = range(len(ks), 0, -1); data3[t] = {short[k]: conv(f[k]) for k in ks}; top = max(f[k]["hi_pp"] for k in ks)
    for yy, k in zip(y, ks):
        v = f[k]; ax.errorbar(v["delta_pp"], yy, xerr=[[v["delta_pp"] - v["lo_pp"]], [v["hi_pp"] - v["delta_pp"]]], fmt="o", color="#333333", capsize=3)
        ax.text(top + 1.5, yy, "Holm p" + ("<0.001" if v["holm"] < .001 else f"={v['holm']:.3f}"), va="center", fontsize=8)
    ax.axvline(0, ls="--", lw=1, color="#999999"); ax.set_yticks(list(y), [short[k] for k in ks]); ax.set_ylim(.4, len(ks) + .6); ax.set_xlim(right=top + 9); ax.set_title(t, fontsize=10); ax.set_xlabel(x)
fig.suptitle("Paired differences vs M1_B512 (Holm-adjusted within family)", fontsize=11); fig.tight_layout(); fig.savefig(C / "fig3_corrected.png", dpi=300); json.dump(data3, open(C / "fig3_data.json", "w"), indent=1, ensure_ascii=False)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.9)); data7 = {}; arms = ["C0", "dense_top5_C1", "M1_B512", "M2_B512"]
for ax, s, met, t, x in ((axs[0], "answerable", "strict", "A. Answerable strict accuracy", "Strict answerable accuracy (%)"), (axs[1], "unanswerable", "appropriate_abstention", "B. Unanswerable abstention", "Appropriate abstention (%)")):
    for y, a in enumerate(arms):
        g, q = (100 * fix[s][w][a][met]["rate"] for w in ("gemini", "qwen")); data7[f"{s}|{a}"] = dict(gemini=g, qwen=q, qwen_published=100 * pub[s]["qwen"][a][met]["rate"])
        ax.plot([g, q], [y, y], color="#999999", lw=1.2, zorder=1); ax.scatter(g, y, color="#0072B2", s=60, zorder=2, label="Gemini 3.1 Flash-Lite" if y == 0 else None); ax.scatter(q, y, color="#D55E00", marker="s", s=55, zorder=3, label="Qwen3.8-27b" if y == 0 else None)
        if s == "answerable" and a == "dense_top5_C1": i = 100 * D["strict"]["k"] / 224; data7["dense_itt"] = i; ax.scatter(i, y - .22, color="#D55E00", marker="x", s=45, zorder=4, label="Qwen, ITT (cd_0095 = failure)")
    ax.set_yticks(range(4), ["C0", "dense_top5\n(n=223 paired, 224 ITT)" if s == "answerable" else "dense_top5", "M1_B512", "M2_B512"]); ax.set_ylim(-.5, 3.5); ax.set_title(t, fontsize=10); ax.set_xlabel(x)
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=8); fig.suptitle("Cross-family comparison (Gemini 3.1 Flash-Lite vs Qwen3.8-27b, N=275)", fontsize=11); fig.tight_layout(rect=(0, .06, 1, 1)); fig.savefig(C / "fig7_corrected.png", dpi=300); json.dump(data7, open(C / "fig7_data.json", "w"), indent=1)
print((C / "qwen_table_corrected.md").read_text()); print(json.dumps(data7, indent=0)); print("M1-M4", conv(ac.f1["M4_LLMLingua2_B512"]))
