"""Phase A: re-retrieve test rankings locally, verify against frozen hashes, count gold-bearing passages. No API."""
import json, os, sys, time
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).parent
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"); os.environ.setdefault("HF_HOME", str(ROOT / "bangla-rag/data/cache/huggingface"))
sys.path.insert(0, str(ROOT / "experiments/mdpi_revision"))
import numpy as np
import contexts as cx
from common import item_rows, read_jsonl, sha256_text
from src.compression import contains_answer, normalize_for_match
from build_heldout_baseline_contexts import heldout_items
from phase4_context_compression import load_rankings
t0 = time.time(); rows = item_rows(); o200k = cx.O200k()
_, _, _, pidx = cx.build_units_and_parent_index(); emb = np.load(cx.UNITS_EMB).astype(np.float32); index, _ = cx.build_dense_index(); txt = cx.load_parent_texts()
e5 = cx.E5Encoder(); qv = e5.embed([cx.E5_QUERY_PREFIX + r["question"] for r in rows]); qr = [{"question_id": r["item_id"], "question": r["question"]} for r in rows]
rk = cx.dense_rankings(index, emb, pidx, qv, qr, top_k=100, full_search=True)
saved = {(r["arm_id"], r["item_id"]): r for r in read_jsonl(cx.CONTEXTS_PATH)}
bad = [r["item_id"] for r in rows if sha256_text("\n\n".join(txt[p] for p in rk[r["item_id"]][:10])) != saved[("C0", r["item_id"])]["dense_top10_sha256"]]
print(f"top-10 hash matches: {len(rows)-len(bad)}/{len(rows)}", bad[:5], f"{time.time()-t0:.0f}s")
m = Counter(); fffd = 0
for r in rows:
    i = r["item_id"]; p = [txt[x] for x in rk[i][:10]]
    c1 = cx.m1_hard_budget(p, 512, o200k.count, o200k.truncate); m["M1"] += c1 == saved[("M1_B512", i)]["context_sent"]; fffd += "\ufffd" in c1 and r["category"] == "answerable"
    m["RawTrunc"] += cx.strict_truncate("\n\n".join(p[:5]), 512, o200k)[0] == saved[("RawTrunc_B512", i)]["context_sent"]
print("rebuilt contexts equal to saved:", dict(m), "| answerable M1 contexts holding a broken character:", fffd)
def stats(name, its):
    c = Counter(); first = Counter(); need = drop = pool = 0; short = 0
    for q, g, ps in its:
        hit = [contains_answer(x, g)[0] for x in ps]; n = sum(hit[:10]); c[n] += 1
        joined = contains_answer("\n\n".join(ps[:10]), g)[0]; pool += joined and not n
        if n:
            first[hit.index(True) + 1] += 1; short += min(len(normalize_for_match(a)) for a in g if contains_answer("\n\n".join(ps[:10]), [a])[0]) <= 3
            if n > 1: need += 1; drop += sum(not h for h in hit[10:]) < n - 1
    tot = sum(c.values()); print(f"== {name}: items {tot}, gold in top-10: {tot-c[0]}, only across a passage boundary: {pool}\n passages with gold per item {dict(sorted(c.items()))}\n first gold rank {dict(sorted(first.items()))}\n needs replacement {need}, no clean replacement in ranks 11-100: {drop}, gold string of 3 characters or fewer: {short}")
T = [r for r in rows if r["category"] == "answerable"]; stats("TEST", [(r["question"], [r["gold_answer"]], [txt[x] for x in rk[r["item_id"]]]) for r in T])
H = heldout_items(); hr = load_rankings()["tydi_train"]["Dense (e5-small)"]; stats("HELD-OUT", [(r["question"], [a for a in r["gold_answers"] if a], [txt[x] for x in hr[r["question_id"]]]) for r in H])
tk = lambda a: np.mean([saved[(a, r["item_id"])]["context_tokens"] for r in T]); print("mean o200k tokens, dense top-5:", tk("dense_top5_C1"), "M1:", tk("M1_B512"), "| full top-10:", np.mean([o200k.count("\n\n".join(txt[x] for x in rk[r["item_id"]][:10])) for r in T]))
(OUT / "test_rankings_top100.jsonl").write_text("".join(json.dumps({"item_id": r["item_id"], "ranking": rk[r["item_id"]], "top10_hash_ok": r["item_id"] not in bad}, ensure_ascii=False) + "\n" for r in rows)); print(f"{time.time()-t0:.0f}s")
