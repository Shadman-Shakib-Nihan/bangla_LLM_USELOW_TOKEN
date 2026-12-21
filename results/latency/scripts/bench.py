"""Latency benchmark for the local pipeline stages (no API calls).
One process per stage, so peak resident memory is measured per method:
  retrieval: E5 query embedding + FAISS flat search over all units + max-over-units parent ranking (top-10 kept)
  M1: rank-order concatenation of the top-10 passages, cut at 512 o200k tokens
  M2: sentence splitting of the top-10 passages + E5 scoring of every sentence + selection up to 512 tokens
  M3: BGE cross-encoder rerank of the 10 passages + cut at 512 tokens
  M4: LLMLingua-2 compression of the top-5 passages + cut at 512 tokens
The stage functions are the ones used by the main experiments. Stage inputs (top-10 passages; the query vector for M2) come from
the saved, fingerprint-checked test rankings, so a stage process does not time retrieval. Each output is compared with the saved context.
Thread limits are set before numpy/torch are imported. Device: MPS, as in the main test-split runs.
Usage: bench.py <stage> <run_label>   (writes results/latency/raw/<run_label>_<stage>.json)"""
import os, sys
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "1"
os.environ.update(TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", BASELINE_DEVICE="mps")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; OUT = ROOT / "results/latency"
os.environ.setdefault("HF_HOME", str(ROOT / "bangla-rag/data/cache/huggingface")); os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / "bangla-rag/data/cache/tiktoken"))
sys.path[:0] = [str(ROOT / "experiments/mdpi_revision"), str(ROOT / "bangla-rag"), str(ROOT / "bangla-rag/experiments")]
import json, resource, statistics, time, platform
import numpy as np, torch
torch.set_num_threads(1); torch.set_num_interop_threads(1)
import faiss; faiss.omp_set_num_threads(1)
from threadpoolctl import threadpool_info
STAGE, RUN = sys.argv[1], sys.argv[2]
assert STAGE in ("retrieval", "M1", "M2", "M3", "M4")
WARMUP = 5
import contexts as cx
from common import item_rows
o = cx.O200k()
ids = json.load(open(OUT / "sample_ids.json"))["ids"]
rows = {r["item_id"]: r for r in item_rows()}
rk = {r["item_id"]: r["ranking"][:10] for r in map(json.loads, open(ROOT / "results/position_test/test_rankings_top100.jsonl"))}
txt = cx.load_parent_texts()
saved = {}
for r in map(json.loads, open(ROOT / "results/mdpi_revision/contexts.jsonl")):
    saved[(r["arm_id"], r["item_id"])] = r["context_sent"]
for r in map(json.loads, open(ROOT / "experiments/mdpi_revision/cache/baseline_contexts.jsonl")):
    if r["split"] == "test": saved[(r["arm_id"], r["item_id"])] = r["context_sent"]

def mps_sync():
    if torch.backends.mps.is_available(): torch.mps.synchronize()

if STAGE == "retrieval":
    _, _, _, pidx = cx.build_units_and_parent_index(); emb = np.load(cx.UNITS_EMB).astype(np.float32); index, _ = cx.build_dense_index()
    e5 = cx.E5Encoder()
    def run(i):
        q = e5.embed([cx.E5_QUERY_PREFIX + rows[i]["question"]])
        return cx.dense_rankings(index, emb, pidx, q, [{"question_id": i, "question": rows[i]["question"]}], top_k=10, full_search=True)[i]
    check = lambda i, out: out == rk[i]
    device = e5.device
elif STAGE == "M1":
    run = lambda i: cx.m1_hard_budget([txt[p] for p in rk[i]], 512, o.count, o.truncate)
    check = lambda i, out: out == saved[("M1_B512", i)]; device = "cpu (no model)"
elif STAGE == "M2":
    e5 = cx.E5Encoder()
    qv = {i: e5.embed([cx.E5_QUERY_PREFIX + rows[i]["question"]])[0] for i in ids}   # produced by retrieval in a pipeline; not timed here
    def run(i):
        cands = cx.build_candidates([txt[p] for p in rk[i]])
        vec = e5.embed([f"passage: {c.text}" for c in cands]); scores = vec @ qv[i]
        return cx.m2_e5(cands, scores, 512, o.count, o.truncate).context
    check = lambda i, out: out == saved[("M2_B512", i)]; device = e5.device
else:
    import baselines as bl
    fn = bl._m3_context if STAGE == "M3" else bl._m4_context; arm = "M3_BGERerank_B512" if STAGE == "M3" else "M4_LLMLingua2_B512"
    (bl.reranker if STAGE == "M3" else bl.compressor)()
    run = lambda i: fn(question=rows[i]["question"], passages=[txt[p] for p in rk[i]], o200k=o, strict_truncate=cx.strict_truncate)[0]
    check = lambda i, out: out == saved[(arm, i)]; device = bl._device()

rss_after_load = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
for i in ids[:WARMUP]: run(i); mps_sync()          # discarded warm-ups
ms, ok = [], 0
for i in ids:
    t = time.perf_counter(); out = run(i); mps_sync(); ms.append(1000 * (time.perf_counter() - t)); ok += bool(check(i, out))
ms_sorted = sorted(ms)
res = {"stage": STAGE, "run": RUN, "n": len(ms), "warmups_discarded": WARMUP, "device": str(device),
       "median_ms": statistics.median(ms), "p95_ms": float(np.percentile(ms, 95)), "mean_ms": statistics.mean(ms), "min_ms": ms_sorted[0], "max_ms": ms_sorted[-1],
       "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, "rss_after_model_load_mb": rss_after_load,
       "mps_driver_allocated_mb": (torch.mps.driver_allocated_memory() / 2**20) if torch.backends.mps.is_available() else None,
       "output_matches_saved": ok,
       "threads": {"env": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
                   "torch": torch.get_num_threads(), "torch_interop": torch.get_num_interop_threads(), "faiss": faiss.omp_get_max_threads(),
                   "blas_pools": [{"api": p.get("internal_api"), "num_threads": p.get("num_threads")} for p in threadpool_info()]},
       "versions": {"python": platform.python_version(), "torch": torch.__version__, "faiss": faiss.__version__}, "per_item_ms": ms}
(OUT / "raw").mkdir(exist_ok=True)
json.dump(res, open(OUT / "raw" / f"{RUN}_{STAGE}.json", "w"), indent=1)
print(f"[{RUN}] {STAGE} device={device} median={res['median_ms']:.1f}ms p95={res['p95_ms']:.1f}ms peak_rss={res['peak_rss_mb']:.0f}MB match={ok}/{len(ms)} threads={res['threads']['torch']},{res['threads']['faiss']}", flush=True)
