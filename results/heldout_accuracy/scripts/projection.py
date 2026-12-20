"""Cost projection for stage 1 (500 x 4 arms) and stage 2 (other late items x 3 or 4 arms). No API calls.
Per-call tokens are means from the saved main-study records (answerable items). Held-out context arms are scaled by the measured
held-out/test o200k ratio for dense top-5 (M1/M3 are capped at 512, so not scaled). Prices: OpenRouter Google AI Studio standard
(bridge: billed/listed = 1.000). gpt-oss cost per call from the all-arms second-judge run."""
import json, ast, statistics as st, csv
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; OUT = Path(__file__).resolve().parents[1]
P = {"gen": (0.25, 1.5), "judge": (0.30, 2.5)}
ARMS = ["C0", "dense_top5_C1", "M1_B512", "M3_BGERerank_B512"]
tok = defaultdict(list)
def add(kind, r):
    u = r["usage"]; u = ast.literal_eval(u) if isinstance(u, str) else u
    tok[(kind, r["arm_id"])].append((int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0)) + int(u.get("thinking_tokens") or 0)))
for s in (0, 1):
    for kind, f in (("gen", "generations"), ("judge", "judgments")):
        for l in open(ROOT / f"results/final_run/stage{s}_{f}.jsonl"):
            r = json.loads(l)
            if r["category"] == "answerable" and r["arm_id"] in ARMS: add(kind, r)
for kind, f in (("gen", "generations"), ("judge", "judges")):
    for l in open(ROOT / f"results/mdpi_revision/checkpoints/{f}.jsonl"):
        r = json.loads(l)
        if r["arm_id"] == "M3_BGERerank_B512" and r["category"] == "answerable" and r.get("status") == "ok" and r.get("usage"): add(kind, r)
g2 = defaultdict(list); resp = {json.loads(l)["prompt_sha256"]: json.loads(l) for l in open(ROOT / "results/judge2_all_arms/openrouter/responses.jsonl")}
for l in open(ROOT / "results/judge2_all_arms/openrouter/judgments.jsonl"):
    j = json.loads(l)
    if j["category"] == "answerable" and j["arm"] in ARMS: g2[j["arm"]].append(resp[j["prompt_sha256"]]["cost"])
# held-out/test dense top-5 o200k ratio on the 500 sample
S = set(json.load(open(OUT / "sample_500_ids.json"))["ids"]); ho, te = [], []
for l in open(ROOT / "bangla-rag/results/phase4_per_query_metrics.jsonl"):
    x = json.loads(l)
    if x["retriever"] == "Dense (e5-small)" and x["method"] == "M0" and str(x["top_k"]) == "5":
        if x["dataset"] == "tydi_heldout" and x["question_id"] in S: ho.append(int(x["o200k_tokens"]))
test_ctx = [len(r) for r in []]
import tiktoken; enc = tiktoken.get_encoding("o200k_base")
for l in open(ROOT / "results/mdpi_revision/contexts.jsonl"):
    r = json.loads(l)
    if r["arm_id"] == "dense_top5_C1" and r.get("category", "answerable") == "answerable": te.append(len(enc.encode(r["context_sent"])))
ratio = st.mean(ho) / st.mean(te)
per = {}
for a in ARMS:
    sc = ratio if a == "dense_top5_C1" else 1.0
    c = {}
    for kind in ("gen", "judge"):
        v = tok[(kind, a)]; base = st.mean(x[0] for x in v); ctx_part = 0
        i = base * sc if a == "dense_top5_C1" else base; o = st.mean(x[1] for x in v)
        c[kind] = {"n_ref": len(v), "in": round(i), "out": round(o, 1), "usd": i * P[kind][0] / 1e6 + o * P[kind][1] / 1e6}
    c["gpt_oss"] = {"n_ref": len(g2[a]), "usd": st.mean(g2[a]) * sc}
    c["total_usd"] = sum(c[k]["usd"] for k in ("gen", "judge", "gpt_oss")); per[a] = c
def proj(n, arms): e = n * sum(per[a]["total_usd"] for a in arms); return {"items": n, "arms": arms, "calls": n * len(arms) * 3, "usd": round(e, 3), "usd_x1.5": round(1.5 * e, 3)}
late = sum(1 for r in csv.DictReader(open(ROOT / "results/position_test/phase_b/items.csv")) if r["split"] == "heldout" and r["offset_bin"] == "500+")
late_in = sum(1 for r in csv.DictReader(open(ROOT / "results/position_test/phase_b/items.csv")) if r["split"] == "heldout" and r["offset_bin"] == "500+" and r["item_id"] in S)
R = {"heldout_over_test_dense_o200k": round(ratio, 4), "per_item_arm": {a: {k: (v if k == "total_usd" else v) for k, v in per[a].items()} for a in ARMS},
     "stage1": proj(500, ARMS), "stage2_late_total": late, "stage2_late_in_sample": late_in,
     "stage2_3arms": proj(late - late_in, ARMS[1:]), "stage2_4arms": proj(late - late_in, ARMS)}
json.dump(R, open(OUT / "projection.json", "w"), indent=1); print(json.dumps(R, indent=1))
