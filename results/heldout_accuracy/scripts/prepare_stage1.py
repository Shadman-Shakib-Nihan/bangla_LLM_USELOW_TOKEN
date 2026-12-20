"""Build stage-1 inputs (500 held-out items x C0, dense top-5, M1 B512, M3 B512). No API calls.
Checks:
 (1) the prompt builder reproduces the saved test generation prompts (by sha256) for all four arms;
 (2) held-out dense top-5 o200k counts equal phase-4 M0 top-5 records; M1 B512 o200k counts and evidence-recall equal phase-4 M1 B512;
 (3) M3 contexts come from the baseline cache, and the passages hash matches the top-10 used here.
Writes stage1/inputs.jsonl."""
import json, os, sys
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
STAGE = int(sys.argv[1]) if len(sys.argv) > 1 else 1   # 1: 500 random items; 2: the other held-out late items (offset 500+, top-10 list)
HERE = Path(__file__).resolve().parent; OUT = HERE.parent / f"stage{STAGE}"; OUT.mkdir(exist_ok=True)
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "results/judge2_all_arms/scripts"), str(ROOT / "experiments/mdpi_revision")]
import run_judge2 as j
from bridge_check import load_gens
from build_heldout_baseline_contexts import heldout_items, PHASE4_DENSE_SYSTEM
from phase4_context_compression import O200k, load_parent_texts, load_rankings
from src.compression import m1_hard_budget, contains_answer
from src.phase5_eval import build_prompt
from common import sha256_text
ARMS = ["M1_B512", "dense_top5_C1", "M3_BGERerank_B512", "C0"]

# (1) the prompt builder against saved test prompts
gens = load_gens(); chk = {a: [0, 0] for a in ARMS}
for (a, i), g in gens.items():
    if a in ARMS:
        chk[a][1] += 1; chk[a][0] += sha256_text(build_prompt(a, g["question"], g["context_sent"])) == g["prompt_sha256"]
print("test prompt rebuild ok/total:", chk); assert all(x[0] == x[1] and x[1] > 0 for x in chk.values())

# held-out contexts
ids = json.load(open(HERE.parent / "sample_500_ids.json"))["ids"]
if STAGE == 2:
    import csv
    late = sorted(r["item_id"] for r in csv.DictReader(open(ROOT / "results/position_test/phase_b/items.csv")) if r["split"] == "heldout" and r["offset_bin"] == "500+")
    ids = [q for q in late if q not in set(ids)]; print("stage 2 late items:", len(late), "new:", len(ids))
    json.dump({"rule": "held-out items with offset_bin 500+ (top-10 list) not in sample_500_ids", "ids": ids}, open(OUT / "late_item_ids.json", "w"), indent=1)
H = {r["question_id"]: r for r in heldout_items()}
rk = load_rankings()["tydi_train"][PHASE4_DENSE_SYSTEM]
need = {p for q in ids for p in rk[q][:10]}; txt = load_parent_texts(need); o = O200k()
p4 = {}
for l in open(ROOT / "bangla-rag/results/phase4_per_query_metrics.jsonl"):
    x = json.loads(l)
    if x["dataset"] == "tydi_heldout" and x["retriever"] == PHASE4_DENSE_SYSTEM:
        if x["method"] == "M0" and x["top_k"] == 5: p4[("dense", x["question_id"])] = x
        if x["method"] == "M1" and x.get("budget_tokens") == 512: p4[("M1", x["question_id"])] = x
m3 = {r["item_id"]: r for r in map(json.loads, open(ROOT / "experiments/mdpi_revision/cache/baseline_contexts.jsonl")) if r["split"] == "heldout" and r["arm_id"] == "M3_BGERerank_B512"}
ok = {"dense_tokens": 0, "m1_tokens": 0, "m1_recall": 0, "m3_present": 0, "m3_passages_hash": 0}
rows = []
for q in ids:
    h = H[q]; gold = [a for a in h["gold_answers"] if a]; assert len(gold) == 1
    top10 = [txt[p] for p in rk[q][:10]]
    ctx = {"C0": "", "dense_top5_C1": "\n\n".join(top10[:5]), "M1_B512": m1_hard_budget(top10, 512, o.count, o.truncate), "M3_BGERerank_B512": m3[q]["context_sent"]}
    ok["dense_tokens"] += o.count(ctx["dense_top5_C1"]) == p4[("dense", q)]["o200k_tokens"]
    ok["m1_tokens"] += o.count(ctx["M1_B512"]) == p4[("M1", q)]["o200k_tokens"]
    ok["m1_recall"] += bool(contains_answer(ctx["M1_B512"], gold)[0]) == bool(p4[("M1", q)]["answer_evidence_recall"])
    ok["m3_present"] += 1
    ok["m3_passages_hash"] += m3[q]["passages_sha256"] in (sha256_text("\n\n".join(top10)), sha256_text(json.dumps(top10, ensure_ascii=False)))
    for a in ARMS:
        p = build_prompt(a, h["question"], ctx[a])
        rows.append({"arm_id": a, "item_id": q, "category": "answerable", "question": h["question"], "gold_answer": gold[0], "context_sent": ctx[a],
                     "context_sha256": sha256_text(ctx[a]), "context_tokens": o.count(ctx[a]), "prompt": p, "prompt_sha256": sha256_text(p),
                     "gold_in_context": bool(contains_answer(ctx[a], gold)[0]) if ctx[a] else None})
print("held-out checks (of 500):", ok)
with open(OUT / "inputs.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("rows", len(rows))
