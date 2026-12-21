"""Natural-order M2/M3 rebuild gate; writes its checkpoint before any report code."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["BASELINE_DEVICE"] = "cpu"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
import sys, json, csv, hashlib, time
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
try: torch.set_num_interop_threads(2)
except RuntimeError: pass
try:
    from threadpoolctl import threadpool_limits
    threadpool_limits(2)
except ImportError:
    pass
ROOT=Path(__file__).resolve().parents[3]; OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'experiments/mdpi_revision'),str(ROOT/'bangla-rag'),str(ROOT/'bangla-rag/experiments'),str(ROOT/'results/judge2_all_arms/scripts')]
from common import item_rows
from src.phase3_artifacts import load_parent_texts
from src.compression import build_candidates, contains_answer, m2_e5
from src.batch2_text import E5_QUERY_PREFIX
import phase4_context_compression as phase4
phase4.DEVICE='cpu'
from phase4_context_compression import O200k, E5Encoder
import baselines
from contexts import strict_truncate

def jl(p): return [json.loads(x) for x in open(p,encoding='utf-8') if x.strip()]
def sha(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()
def save(state):
    tmp=OUT/'rebuild_gate.json.tmp'
    tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(OUT/'rebuild_gate.json')

def main():
    started=time.time(); gate={'status':'running','n_expected':205,'completed':0,'items':[],'thread_limits':{'torch_intra':2,'torch_inter':2,'numpy_blas':2}}
    save(gate)
    items=[r for r in item_rows() if r['category']=='answerable']
    ranks={r['item_id']:r['ranking'] for r in jl(ROOT/'results/position_test/test_rankings_top100.jsonl')}
    saved_ctx={(r['item_id'],r['arm_id']):r['context_sent'] for r in jl(ROOT/'results/mdpi_revision/contexts.jsonl') if r['arm_id'] in ('M2_B512','M3_BGERerank_B512')}
    phaseb={r['item_id']:r for r in csv.DictReader(open(ROOT/'results/position_test/phase_b/items.csv',encoding='utf-8'))}
    texts=load_parent_texts(); o=O200k(); e5=E5Encoder()
    for i,row in enumerate(items,1):
        iid=row['item_id']; gold=[row['gold_answer']]; ps=[texts[p] for p in ranks[iid][:10]]
        if iid not in phaseb or phaseb[iid]['first_gold_rank']=='':
            continue
        cand=build_candidates(ps); qv=e5.embed([E5_QUERY_PREFIX+row['question']])[0]
        vec=e5.embed([f'passage: {c.text}' for c in cand])
        m2=m2_e5(cand,vec@qv,512,o.count,o.truncate).context
        m3,_=baselines._m3_context(question=row['question'],passages=ps,o200k=o,strict_truncate=strict_truncate)
        saved2=saved_ctx[(iid,'M2_B512')]; saved3=saved_ctx[(iid,'M3_BGERerank_B512')]
        b=phaseb[iid]
        rec2=int(contains_answer(m2,gold)[0]); rec3=int(contains_answer(m3,gold)[0])
        gate['items'].append({'item_id':iid,'m2_context_match':m2==saved2,'m3_context_match':m3==saved3,
            'm2_rebuilt_sha256':sha(m2),'m2_saved_sha256':sha(saved2),'m3_rebuilt_sha256':sha(m3),'m3_saved_sha256':sha(saved3),
            'm2_rebuilt_recall':rec2,'m2_phase_b_recall':int(b['recall_M2']),'m3_rebuilt_recall':rec3,'m3_phase_b_recall':int(b['recall_M3'])})
        gate['completed']=len(gate['items'])
        if i%5==0:
            gate['elapsed_seconds']=round(time.time()-started,1); save(gate); print(f'[gate] {i}/{len(items)} answerable processed, {gate["completed"]} in gate',flush=True)
    gate['n']=len(gate['items'])
    gate['counts']={
      'm2_context_matches':sum(x['m2_context_match'] for x in gate['items']),
      'm3_context_matches':sum(x['m3_context_match'] for x in gate['items']),
      'm2_phase_b_recall_matches':sum(x['m2_rebuilt_recall']==x['m2_phase_b_recall'] for x in gate['items']),
      'm3_phase_b_recall_matches':sum(x['m3_rebuilt_recall']==x['m3_phase_b_recall'] for x in gate['items']),
    }
    gate['elapsed_seconds']=round(time.time()-started,1); gate['status']='complete'; save(gate)
    del e5; baselines._RERANKER=None
    print(json.dumps({k:v for k,v in gate.items() if k!='items'},indent=2))
if __name__=='__main__':main()
