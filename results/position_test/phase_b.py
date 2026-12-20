"""Phase B: natural gold position (rank, o200k offset) and evidence recall by bin. Saved contexts only; no API, no generation."""
import csv, json, math, os, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).parent / "phase_b"
sys.path[:0] = [str(ROOT / "experiments/mdpi_revision"), str(ROOT / "bangla-rag"), str(ROOT / "bangla-rag/experiments"), str(ROOT / "results/judge2_all_arms/scripts")]
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / "bangla-rag/data/cache/tiktoken"))
from build_heldout_baseline_contexts import heldout_items, load_rankings, PHASE4_DENSE_SYSTEM
from src.phase3_artifacts import load_parent_texts
from src.compression import contains_answer, normalize_for_match as nm
from common import item_rows
import tiktoken
ENC = tiktoken.get_encoding("o200k_base")
def offset(ctx, golds):
    """Manuscript rule (reproduces Fig. 9a bins 155/29/8/6 and median 40.5 on test): o200k tokens of the normalized text before the first normalized gold match; earliest over gold answers."""
    n = nm(ctx); pos = [n.find(nm(g)) for g in golds if nm(g) and nm(g) in n]
    return len(ENC.encode(n[:min(pos)])) if pos else None
jl = lambda p: [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
txt = load_parent_texts(); ARMS = ("dense_top5", "M1", "M2", "M3")
def rank_bin(r): return "none" if r is None else {1: "1", 2: "2", 3: "3", 4: "4-5", 5: "4-5"}.get(r, "6-10")
def off_bin(o): return "none" if o is None else "0-99" if o < 100 else "100-249" if o < 250 else "250-499" if o < 500 else "500+"
def record(split, iid, golds, ranking, recall):
    ps = [txt[p] for p in ranking[:10]]; hit = [contains_answer(p, golds)[0] for p in ps]
    first = hit.index(True) + 1 if any(hit) else None
    o = offset("\n\n".join(ps), golds) if first else None
    o5 = offset("\n\n".join(ps[:5]), golds)
    return dict(split=split, item_id=iid, first_gold_rank=first, rank_bin=rank_bin(first), offset_top10=o, offset_bin=off_bin(o), offset_dense_top5=o5,
                n_gold_passages=sum(hit), min_gold_chars=min(len(nm(g)) for g in golds), **{f"recall_{a}": int(recall[a]) for a in ARMS})
rows = []
# test: recall recomputed from the contexts actually sent
C = {(r["arm_id"], r["item_id"]): r["context_sent"] for r in jl(ROOT / "results/mdpi_revision/contexts.jsonl")}
TR = {r["item_id"]: r["ranking"] for r in jl(Path(__file__).parent / "test_rankings_top100.jsonl")}
amap = dict(dense_top5="dense_top5_C1", M1="M1_B512", M2="M2_B512", M3="M3_BGERerank_B512")
for r in item_rows():
    if r["category"] != "answerable": continue
    g = [r["gold_answer"]]; rows.append(record("test", r["item_id"], g, TR[r["item_id"]], {a: contains_answer(C[(amap[a], r["item_id"])], g)[0] for a in ARMS}))
# held-out: dense/M1/M2 flags as stored by phase 4; M3 recomputed from the cached context
P4 = {}
for x in jl(ROOT / "bangla-rag/results/phase4_per_query_metrics.jsonl"):
    if x["dataset"] != "tydi_heldout" or x["retriever"] != PHASE4_DENSE_SYSTEM: continue
    k = {("M0", "None", "5"): "dense_top5", ("M1", "512", "None"): "M1", ("M2", "512", "None"): "M2"}.get((x["method"], str(x["budget_tokens"]), str(x["top_k"])))
    if k: P4[(k, x["question_id"])] = str(x["answer_evidence_recall"]) == "True"
M3 = {r["item_id"]: r["context_sent"] for r in jl(ROOT / "experiments/mdpi_revision/cache/baseline_contexts.jsonl") if r["split"] == "heldout" and r["arm_id"] == "M3_BGERerank_B512"}
HR = load_rankings()["tydi_train"][PHASE4_DENSE_SYSTEM]; chk = 0
for r in heldout_items():
    q = r["question_id"]; g = [a for a in r["gold_answers"] if a]
    rec = {a: P4[(a, q)] for a in ARMS[:3]}; rec["M3"] = contains_answer(M3[q], g)[0]
    chk += rec["dense_top5"] == contains_answer("\n\n".join(txt[p] for p in HR[q][:5]), g)[0]
    rows.append(record("heldout", q, g, HR[q], rec))
assert chk == 1390, chk
# checks against numbers reported before
tot = lambda s, a: sum(x[f"recall_{a}"] for x in rows if x["split"] == s)
assert [tot("heldout", a) for a in ARMS] == [1212, 1065, 1069, 1190], [tot("heldout", a) for a in ARMS]
assert [tot("test", a) for a in ARMS] == [198, 193, 182, 203], [tot("test", a) for a in ARMS]
def wil(k, n, z=1.959963984540054):
    if not n: return (None, None)
    p = k/n; d = 1+z*z/n; c = (p+z*z/2/n)/d; m = z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/d; return (round(100*(c-m), 1), round(100*(c+m), 1))
SUB = {"all": lambda x: True, "one_gold_passage": lambda x: x["n_gold_passages"] == 1, "gold_longer_than_3": lambda x: x["min_gold_chars"] > 3}
ORD = {"rank_bin": ["1", "2", "3", "4-5", "6-10", "none"], "offset_bin": ["0-99", "100-249", "250-499", "500+", "none"]}
table = []
for sub, f in SUB.items():
    for by, bins in ORD.items():
        for b in bins + ["total"]:
            for s in ("test", "heldout"):
                sel = [x for x in rows if x["split"] == s and f(x) and (b == "total" or x[by] == b)]
                row = dict(subset=sub, by=by, bin=b, split=s, n=len(sel))
                for a in ARMS:
                    k = sum(x[f"recall_{a}"] for x in sel); lo, hi = wil(k, len(sel))
                    row.update({f"{a}_k": k, f"{a}_pct": round(100*k/len(sel), 1) if sel else None, f"{a}_lo": lo, f"{a}_hi": hi})
                table.append(row)
OUT.mkdir(exist_ok=True)
for name, data in (("items.csv", rows), ("recall_by_bin.csv", table)):
    with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
def md(sub, by):
    L = [f"\n### {sub} by {by}\n", "| bin | test n | dense | M1 | M2 | M3 | held-out n | dense | M1 | M2 | M3 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in ORD[by] + ["total"]:
        c = {r["split"]: r for r in table if (r["subset"], r["by"], r["bin"]) == (sub, by, b)}
        cell = lambda r: [str(r["n"])] + ["—" if r["n"] == 0 else f'{r[a+"_pct"]:.1f} ({r[a+"_k"]})' for a in ARMS]
        L.append("| " + " | ".join([b] + cell(c["test"]) + cell(c["heldout"])) + " |")
    return "\n".join(L)
from statistics import median
meds = {s: median(x["offset_top10"] for x in rows if x["split"] == s and x["offset_top10"] is not None) for s in ("test", "heldout")}
d5 = {s: [x["offset_dense_top5"] for x in rows if x["split"] == s and x["offset_dense_top5"] is not None] for s in ("test", "heldout")}
d5s = {s: dict(n=len(v), median=median(v), bins=[sum(a <= y < b for y in v) for a, b in ((0, 100), (100, 250), (250, 500), (500, 10**9))], at_or_after_512=sum(y >= 512 for y in v)) for s, v in d5.items()}
assert d5s["test"]["bins"] == [155, 29, 8, 6] and d5s["test"]["median"] == 40.5, d5s
json.dump(d5s, open(OUT / "dense_top5_offsets.json", "w"), indent=1)
note = ("Recall is string-match evidence recall: the normalized gold string occurs in the context sent (NFC, Bangla digits to ASCII, lower-case, collapsed whitespace; any of the gold answers for held-out). "
        "It is an upper bound on usable evidence: a match can be coincidental (short strings, numbers), and a present string does not mean the generator used it. "
        "Rank = first top-10 passage containing the gold string; offset = o200k tokens before the first gold match in the rank-ordered top-10 concatenation (passages joined by a blank line), which equals the dense top-5 offset when gold is in the top 5. "
        "M1 and M2 read the top 10, M3 reranks the top 10, dense top-5 reads only the top 5 and has no budget (mean 1,082 o200k tokens on test answerable items).")
(OUT / "summary.md").write_text("# Phase B: natural gold position and evidence recall at B = 512\n\n" + note + f"\n\nOffsets use the manuscript rule (tokens of the normalized text before the match). Median offset in the top-10 concatenation (items with gold in top 10): test {meds['test']}, held-out {meds['heldout']}. In the dense top-5 context as in Fig. 9a: {json.dumps(d5s)}.\n" +
    "".join(md(s, b) for s in SUB for b in ORD), encoding="utf-8")
print((OUT / "summary.md").read_text())
