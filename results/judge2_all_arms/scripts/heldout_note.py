"""Token offset of the first gold-string match inside the dense top-5 context, held-out vs test."""
import json, os, statistics as st, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "experiments/mdpi_revision"), str(ROOT / "bangla-rag"), str(ROOT / "bangla-rag/experiments")]
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / "bangla-rag/data/cache/tiktoken"))
from build_heldout_baseline_contexts import heldout_items, load_parent_texts, load_rankings, O200k, PHASE4_DENSE_SYSTEM
from src.compression import contains_answer, normalize_for_match as nm
tok = O200k(); jl = lambda p: [json.loads(x) for x in open(p) if x.strip()]
def offset(ctx, golds):
    best = None
    for g in golds:
        if not contains_answer(ctx, [g])[0]: continue
        lo, hi = 1, len(ctx)                      # shortest prefix containing the gold string
        while lo < hi:
            mid = (lo + hi) // 2
            if nm(g) in nm(ctx[:mid]): hi = mid
            else: lo = mid + 1
        end = lo; a, b = 0, end                   # latest start that still contains it
        while a < b:
            mid = (a + b + 1) // 2
            if nm(g) in nm(ctx[mid:end]): a = mid
            else: b = mid - 1
        best = a if best is None else min(best, a)
    return None if best is None else tok.count(ctx[:best])
def summ(off, n):
    v = sorted(x for x in off if x is not None); q = st.quantiles(v, n=4)
    return dict(items=n, gold_found=len(v), median=st.median(v), q1=q[0], q3=q[2], starting_at_or_after_512=sum(x >= 512 for x in v))
items = heldout_items(); rk = load_rankings()["tydi_train"][PHASE4_DENSE_SYSTEM]
txt = load_parent_texts({p for r in items for p in rk[r["question_id"]][:5]})
p4 = {r["question_id"]: r for r in jl(ROOT / "bangla-rag/results/phase4_per_query_metrics.jsonl") if r["dataset"] == "tydi_heldout" and r["retriever"] == PHASE4_DENSE_SYSTEM and r["method"] == "M0" and str(r["top_k"]) == "5"}
H = []; ctx_ok = 0
for r in items:
    c = "\n\n".join(txt[p] for p in rk[r["question_id"]][:5]); H.append(offset(c, [a for a in r["gold_answers"] if a])); m = p4[r["question_id"]]
    assert (H[-1] is not None) == bool(m["answer_evidence_recall"]); ctx_ok += tok.count(c) == m["o200k_tokens"]
T = [offset(r["context_sent"], [r["gold_answer"]]) for r in jl(ROOT / "results/mdpi_revision/contexts.jsonl") if r["arm_id"] == "dense_top5_C1" and r["category"] == "answerable"]
out = dict(definition="o200k_base tokens before the first normalized match of the gold string in the dense top-5 context (passages joined by a blank line); items without a match are excluded", heldout=summ(H, len(H)), test=summ(T, len(T)), heldout_contexts_matching_stored_token_count=ctx_ok)
d = ROOT / "results/judge2_all_arms/corrected"; d.mkdir(exist_ok=True); json.dump(out, open(d / "heldout_offsets.json", "w"), indent=1); print(json.dumps(out, indent=1))
