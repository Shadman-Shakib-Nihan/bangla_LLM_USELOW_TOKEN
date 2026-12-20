"""Step A2: recompute every contrast in manuscript_numbers_master.json on the full
intended sample, using frozen-judge labels only. Read-only on frozen results."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/judge2_all_arms/audit"
MD = ROOT / "results/mdpi_revision"
FR = ROOT / "results/final_run"
SEED, RESAMPLES = 20261110, 10000
GEM, QWEN = "gemini-3.1-flash-lite", "qwen/qwen3.8-27b"
M1, DENSE, M2 = "M1_B512", "dense_top5_C1", "M2_B512"
M3, M4, RAW, C0 = "M3_BGERerank_B512", "M4_LLMLingua2_B512", "RawTrunc_B512", "C0"

def jl(p): return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]

def boot(a, b):
    """Same estimator as build_master_manuscript_numbers.paired_bootstrap, but with a fresh
    seeded generator per contrast, so results do not depend on evaluation order."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a); assert n == len(b) and n
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(RESAMPLES, n))
    d = (a[idx] - b[idx]).mean(axis=1)
    lo, hi = np.quantile(d, 0.025), np.quantile(d, 0.975)
    p = min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / RESAMPLES))
    return dict(n=n, k_a=int(a.sum()), k_b=int(b.sum()), delta_pp=100 * float((a - b).mean()),
                lo_pp=100 * float(lo), hi_pp=100 * float(hi), p=float(p))

def holm(ps):
    items = sorted(ps.items(), key=lambda x: x[1]); m = len(items); prev = 0.0; adj = {}
    for i, (k, p) in enumerate(items):
        prev = max(prev, min(1.0, p * (m - i))); adj[k] = prev
    return adj

# ---- frozen labels, keyed by (generator, arm, item) ----
L = {}
for s in (0, 1):
    for r in jl(FR / f"stage{s}_judgments.jsonl"):
        assert r["parse_ok"]; L[(GEM, r["arm_id"], r["item_id"])] = r
gens = {r["call_id"]: r for r in jl(MD / "checkpoints/generations.jsonl") if r["status"] == "ok"}
for r in jl(MD / "checkpoints/judges.jsonl"):
    g = gens[r["generation_call_id"]]
    assert g["text"] == r["model_answer"] and r["status"] == "ok" and r["judge_parse_ok"]
    k = (g["model"], r["arm_id"], r["item_id"])
    if k in L:  # duplicate runs of one cell must carry the same label
        assert L[k]["correct"] == r["correct"], k
    L.setdefault(k, r)

cat = {r["item_id"]: r["category"] for r in jl(MD / "contexts.jsonl")}
ANS = sorted(i for i, c in cat.items() if c == "answerable")
UNA = sorted(i for i, c in cat.items() if c != "answerable")
assert (len(ANS), len(UNA)) == (224, 51)
strict = lambda r: int(r["correct"] == "yes")
abst = lambda r: int(r["correct"] == "abstained" or r["abstain_appropriate"] == "yes")

def pair(gen, a, b, items, f, itt=False):
    xs = [(L.get((gen, a, i)), L.get((gen, b, i))) for i in items]
    if itt: xs = [(f(x) if x else 0, f(y) if y else 0) for x, y in xs]
    else: xs = [(f(x), f(y)) for x, y in xs if x and y]
    return boot(*zip(*xs)) if xs else None

# ---- held-out recall, per item ----
sys.path[:0] = [str(ROOT / "experiments/mdpi_revision"), str(ROOT / "bangla-rag")]
import rerank_llmlingua_metrics as rl
questions = rl._heldout_questions()
ids = [str(q["question_id"]) for q in questions]
rec = {a: {} for a in (DENSE, M1, M2, M3, M4)}
for r in jl(ROOT / "bangla-rag/results/phase4_per_query_metrics.jsonl"):
    if r["dataset"] != "tydi_heldout" or r["retriever"] != "Dense (e5-small)": continue
    a = (DENSE if r["method"] == "M0" and str(r["top_k"]) == "5" else
         M1 if r["method"] == "M1" and r["budget_tokens"] == 512 else
         M2 if r["method"] == "M2" and r["budget_tokens"] == 512 else None)
    if a:
        assert r["question_id"] not in rec[a], (a, r["question_id"], r["setting"])
        rec[a][r["question_id"]] = int(bool(r["answer_evidence_recall"]))
cache = {(r["arm_id"], str(r["item_id"])): r for r in jl(ROOT / "experiments/mdpi_revision/cache/baseline_contexts.jsonl") if r["split"] == "heldout"}
for q in questions:
    i = str(q["question_id"])
    for a in (M3, M4):
        rec[a][i] = int(rl.contains_answer(cache[(a, i)]["context_sent"], [str(x) for x in q["gold_answers"] if x])[0])
assert all(set(v) == set(ids) for v in rec.values()), {a: len(v) for a, v in rec.items()}
stored = json.load(open(MD / "rerank_llmlingua_metrics.json"))["answer_evidence_recall"]["heldout_1390"]
for a in (M1, M3, M4): assert sum(rec[a].values()) == stored[a]["k"], a

# ---- Telugu ----
tg = {r["call_id"]: r for r in jl(MD / "second_language_checkpoints/generations.jsonl") if r["status"] == "ok"}
T = {}
for r in jl(MD / "second_language_checkpoints/judges.jsonl"):
    if r["status"] == "ok" and r["judge_parse_ok"]: T[(r["arm_id"], r["item_id"])] = r["labels"]
samp = json.load(open(MD / "second_language_summary.json"))["sampling"]
def tel(items, f): return boot(*zip(*[(f(T[(M1, i)]), f(T[("dense_top5", i)])) for i in items]))

# ---- families ----
master = json.load(open(MD / "manuscript_numbers_master.json"))
fam = master["fixes"]["fix7_holm_families"]
rows = []
def add(family, key, new, old, old_holm, note=""):
    rows.append(dict(family=family, contrast=key, old=old, old_holm=old_holm, new=new, note=note))

f1 = {a: pair(GEM, M1, a, ANS, strict) for a in (DENSE, M2, M3, M4, RAW)}
f2 = {a: pair(GEM, M1, a, UNA, abst) for a in (DENSE, M2, M3, M4, RAW)}
f3 = {a: boot([rec[M1][i] for i in ids], [rec[a][i] for i in ids]) for a in (DENSE, M2, M3, M4)}
f4 = {a: pair(QWEN, M1, a, ANS, strict) for a in (C0, DENSE, M2)}
fc = {(x, C0): pair(GEM, x, C0, ANS, strict) for x in (DENSE, M1, M2)}
for name, f, mk in (("1 strict accuracy", f1, "family1"), ("2 abstention", f2, "family2"), ("3 held-out recall", f3, "family3"), ("4 Qwen strict (paired)", f4, "family4")):
    h = holm({k: v["p"] for k, v in f.items() if v})
    for a, v in f.items():
        key = f"M1_B512_minus_{'dense_top5' if mk == 'family3' and a == DENSE else a}"
        o = fam[mk]["contrasts"].get(key) or {}
        if mk == "family4": o = o["paired"]
        if v: v["holm"] = h[a]
        add(name, key, v, o, fam[mk]["holm_adjusted_p"].get(key))
v = pair(QWEN, M1, DENSE, ANS, strict, itt=True)
add("4b Qwen strict (ITT)", "M1_B512_minus_dense_top5_C1", v, fam["family4"]["contrasts"]["M1_B512_minus_dense_top5_C1"]["itt"], None, "not in Holm family")
h = holm({k: v["p"] for k, v in fc.items()})
for k, v in fc.items():
    v["holm"] = h[k]; add("C0 family (new, separate)", f"{k[0]}_minus_C0", v, {}, None, "not in master file")
tp = master["telugu_paired"]
add("Telugu strict", "M1_minus_dense_top5", tel(samp["answerable_ids"], strict), tp["answerable_strict_M1_minus_dense_top5"], None)
add("Telugu abstention", "M1_minus_dense_top5", tel(samp["unanswerable_ids"], abst), tp["unanswerable_abstention_M1_minus_dense_top5"], None)

fm = lambda d, lo, hi: f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]"
pf = lambda p: "" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")
table = []
for r in rows:
    o, n = r["old"], r["new"]
    old_ok = bool(o) and o.get("delta_pp") is not None
    if not n: status = "cannot compute (no generations)"
    elif not old_ok: status = "ADDED (was missing)"
    elif o["n"] != n["n"]: status = "CHANGED (sample)"
    elif abs(o["delta_pp"] - n["delta_pp"]) > 0.01: status = "CHANGED (sign)" if abs(o["delta_pp"] + n["delta_pp"]) < 0.01 else "CHANGED"
    elif abs(o["ci95_pp"][0]-n["lo_pp"]) > .01 or abs(o["ci95_pp"][1]-n["hi_pp"]) > .01 or abs(o["p_boot"]-n["p"]) > 1e-6: status = "same estimate; resampling noise only"
    else: status = "unchanged"
    table.append(dict(family=r["family"], contrast=r["contrast"], status=status,
        n_before=o.get("n") if o else None, before=fm(o["delta_pp"], *o["ci95_pp"]) if old_ok else "n/a", p_before=o.get("p_boot") if old_ok else None, holm_before=r["old_holm"],
        n_after=n["n"] if n else 0, k_left=n["k_a"] if n else None, k_right=n["k_b"] if n else None, after=fm(n["delta_pp"], n["lo_pp"], n["hi_pp"]) if n else "n/a", p_after=n["p"] if n else None, holm_after=n.get("holm") if n else None, note=r["note"]))
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "contrasts_before_after.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, list(table[0])); w.writeheader(); w.writerows(table)

# ---- Qwen Table 3B: true labels vs published metrics file ----
pub = json.load(open(MD / "qwen_full_275_metrics.json"))
q = []
for a in (C0, DENSE, M1, M2):
    A = [L[(QWEN, a, i)] for i in ANS if (QWEN, a, i) in L]; U = [L[(QWEN, a, i)] for i in UNA]
    q.append(dict(arm=a, n=len(A), strict_published=pub["answerable"]["qwen"][a]["strict"]["k"], strict_correct=sum(map(strict, A)),
        lenient_published=pub["answerable"]["qwen"][a]["lenient"]["k"], lenient_correct=sum(r["correct"] in ("yes", "partly") for r in A),
        abstain_published=pub["unanswerable"]["qwen"][a]["appropriate_abstention"]["k"], abstain_correct=sum(map(abst, U)), n_unanswerable=len(U)))
with open(OUT / "qwen_table3b_before_after.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(q[0])); w.writeheader(); w.writerows(q)

# ---- judge agreement on the 200-answer sample ----
sec = {r["second_judge_key"]: r for r in jl(MD / "checkpoints/judges_second.jsonl")}
agree = {}
for m in json.load(open(MD / "second_judge_sample_200.json"))["rows"]:
    s = sec[f"{m['item_id']}|{m['arm']}|{m['generator_model']}|openai/gpt-oss-120b"]; f = L[(m["generator_model"], m["arm"], m["item_id"])]
    assert s["model_answer"] == f["model_answer"]
    x = agree.setdefault(m["generator_model"], [0, 0]); x[0] += s["correct"] == f["correct"]; x[1] += 1
json.dump(dict(seed=SEED, resamples=RESAMPLES, contrasts=table, qwen_table3b=q, agreement_200=agree), open(OUT / "audit.json", "w"), indent=1, ensure_ascii=False)

md = ["| Family | Contrast | Status | n before | Before (pp) | Holm p | n after | Counts | After (pp) | Raw p | Holm p |", "|" + "---|" * 11]
for t in table:
    md.append(f"| {t['family']} | {t['contrast'].replace('_minus_',' − ')} | {t['status']} | {t['n_before'] or ''} | {t['before']} | {pf(t['holm_before'])} | {t['n_after']} | {t['k_left']} vs {t['k_right']} | {t['after']} | {pf(t['p_after'])} | {pf(t['holm_after'])} |")
(OUT / "contrasts_before_after.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md)); print(json.dumps(q, indent=0)); print(agree)
