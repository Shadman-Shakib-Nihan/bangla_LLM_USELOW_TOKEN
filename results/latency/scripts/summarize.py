"""Summarize raw/<run>_<stage>.json into summary.json and summary.md (no API calls).
Per-method totals are retrieval + stage computed per item (both stages time the same 100 items in the same order), then median/p95.
Run-to-run check: flags any stage whose median differs by more than 10% between the two runs.
Context tokens: o200k context_tokens saved with the main-study contexts. Generator input tokens: saved Gemini usage (input_tokens)
from the main-study generation records; cost at the saved price per million input tokens (bangla-rag/results/phase5_v3/config.json)."""
import ast, json, statistics, sys
from pathlib import Path
import numpy as np
L = Path(__file__).resolve().parents[1]; ROOT = L.parents[1]
RUNS = sys.argv[1:] or ["battery_run1", "battery_run2"]
STAGES = ["retrieval", "M1", "M2", "M3", "M4"]
R = {(r, s): json.load(open(L / "raw" / f"{r}_{s}.json")) for r in RUNS for s in STAGES}
ids = json.load(open(L / "sample_ids.json"))["ids"]
def q(v): return {"median_ms": round(statistics.median(v), 2), "p95_ms": round(float(np.percentile(v, 95)), 2)}
out = {"runs": RUNS, "n_items": len(ids), "per_run": {}, "run_to_run": {}}
for r in RUNS:
    d = {}
    for s in STAGES:
        x = R[(r, s)]
        d[s] = {**q(x["per_item_ms"]), "peak_rss_mb": round(x["peak_rss_mb"]), "mps_driver_allocated_mb": round(x["mps_driver_allocated_mb"] or 0), "device": x["device"],
                "output_matches_saved": x["output_matches_saved"], "threads_torch": x["threads"]["torch"], "threads_faiss": x["threads"]["faiss"],
                "blas_threads": sorted({p["num_threads"] for p in x["threads"]["blas_pools"]})}
        if s != "retrieval":
            tot = [a + b for a, b in zip(R[(r, "retrieval")]["per_item_ms"], x["per_item_ms"])]
            d[s]["total_with_retrieval"] = q(tot)
    out["per_run"][r] = d
# actual power source per run and stage, from power_log.txt (lines between the stage's before/after marks)
import re
PL = [l.rstrip("\n") for l in open(L / "power_log.txt")]
def ts(l): return l.split(" ")[0]
out["power"] = {}
for r in RUNS:
    for s in STAGES:
        t0 = next(ts(l) for l in PL if f" {r} {s} before:" in l); t1 = next(ts(l) for l in PL if f" {r} {s} after:" in l)
        src = {("battery" if "Battery Power" in l else "AC") for l in PL if t0 <= ts(l) <= t1 and "Now drawing" in l}
        out["power"].setdefault(r, {})[s] = "AC" if src == {"AC"} else "battery" if src == {"battery"} else "mixed (AC then battery)"
# run-to-run: the reference run (first argument) against each other run
for b_ in RUNS[1:]:
    for s in STAGES:
        m1, m2 = out["per_run"][RUNS[0]][s]["median_ms"], out["per_run"][b_][s]["median_ms"]
        diff = 100 * (m2 - m1) / m1
        out["run_to_run"].setdefault(b_, {})[s] = {"median_ref": m1, "median_other": m2, "diff_pct": round(diff, 1), "over_10pct": abs(diff) > 10}
# context tokens and generator input cost
sys.path.insert(0, str(ROOT / "results/heldout_accuracy/scripts"))
from bridge_check import load_gens
gens = load_gens()
price = json.load(open(ROOT / "bangla-rag/results/phase5_v3/config.json"))["pricing"]["input_per_m_usd"]
ctx = {}
for r in map(json.loads, open(ROOT / "results/mdpi_revision/contexts.jsonl")): ctx[(r["arm_id"], r["item_id"])] = r.get("context_tokens")
for r in map(json.loads, open(ROOT / "experiments/mdpi_revision/cache/baseline_contexts.jsonl")):
    if r["split"] == "test": ctx[(r["arm_id"], r["item_id"])] = r.get("context_tokens")
AR = {"dense_top5_C1": "Dense top-5 (no budget)", "M1_B512": "M1", "M2_B512": "M2", "M3_BGERerank_B512": "M3", "M4_LLMLingua2_B512": "M4"}
def usage_in(g):
    u = g["usage"]; u = ast.literal_eval(u) if isinstance(u, str) else u
    return int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
out["tokens_and_cost"] = {"price_input_per_m_usd": price, "arms": {}}
for a, lab in AR.items():
    for name, pool in (("sample_100", ids), ("answerable_224", sorted({k[1] for k in gens if gens[k]["category"] == "answerable" and k[0] == a}))):
        ct = [ctx[(a, i)] for i in pool if ctx.get((a, i)) is not None]
        gi = [usage_in(gens[(a, i)]) for i in pool if (a, i) in gens]
        out["tokens_and_cost"]["arms"].setdefault(a, {})[name] = {"n": len(gi), "context_o200k_mean": round(statistics.mean(ct), 1) if ct else None,
            "generator_input_tokens_mean": round(statistics.mean(gi), 1), "input_cost_usd_per_query": round(statistics.mean(gi) * price / 1e6, 7)}
json.dump(out, open(L / "summary.json", "w"), indent=1)
# markdown
lines = ["| Stage | Device | " + " | ".join(f"{r} median / p95 (ms)" for r in RUNS) + " | Peak RSS (MB) | Output = saved |", "|---|---|" + "---|" * len(RUNS) + "---|---|"]
for s in STAGES:
    x = out["per_run"][RUNS[0]][s]
    lines.append(f"| {s} | {x['device']} | " + " | ".join(f"{out['per_run'][r][s]['median_ms']:.1f} / {out['per_run'][r][s]['p95_ms']:.1f}" for r in RUNS)
                 + f" | {max(out['per_run'][r][s]['peak_rss_mb'] for r in RUNS)} | {x['output_matches_saved']}/100 |")
lines += ["", "| Method | " + " | ".join(f"{r} retrieval + stage, median / p95 (ms)" for r in RUNS) + " |", "|---|" + "---|" * len(RUNS)]
for s in STAGES[1:]:
    lines.append(f"| {s} | " + " | ".join(f"{out['per_run'][r][s]['total_with_retrieval']['median_ms']:.1f} / {out['per_run'][r][s]['total_with_retrieval']['p95_ms']:.1f}" for r in RUNS) + " |")
for b_, d_ in out["run_to_run"].items():
    lines += ["", f"Median difference, {b_} vs {RUNS[0]}: " + "; ".join(f"{s} {v['diff_pct']:+.1f}%" + (" (>10%)" if v["over_10pct"] else "") for s, v in d_.items())]
lines += ["", "Power source per stage (from power_log.txt): " + "; ".join(f"{r}: " + ", ".join(f"{s} {p}" for s, p in out["power"][r].items()) for r in RUNS)]
lines += ["", "| Arm | Context o200k tokens (mean, 224 answerable) | Generator input tokens (mean) | Input cost per query (US$) |", "|---|---|---|---|"]
for a, lab in AR.items():
    x = out["tokens_and_cost"]["arms"][a]["answerable_224"]
    lines.append(f"| {lab} | {x['context_o200k_mean']} | {x['generator_input_tokens_mean']} | {x['input_cost_usd_per_query']:.7f} |")
(L / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
