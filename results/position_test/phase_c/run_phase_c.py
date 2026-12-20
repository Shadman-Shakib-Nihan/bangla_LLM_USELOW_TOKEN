"""Phase C gold-passage permutation recall analysis. Writes only alongside this file."""
import os
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(__import__('pathlib').Path(__file__).resolve().parents[3] / "bangla-rag/data/cache/tiktoken"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("BASELINE_DEVICE", "cpu")
import sys, json, csv, time, gc, random, hashlib, resource
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
try: torch.set_num_interop_threads(2)
except RuntimeError: pass
np.random.seed(20261110)
ROOT=Path(__file__).resolve().parents[3]; OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'experiments/mdpi_revision'),str(ROOT/'bangla-rag'),str(ROOT/'bangla-rag/experiments'),str(ROOT/'results/judge2_all_arms/scripts')]
from common import item_rows
from src.phase3_artifacts import load_parent_texts
from src.compression import contains_answer, m1_hard_budget, build_candidates, m2_e5
import phase4_context_compression as phase4
phase4.DEVICE = "cpu"
from phase4_context_compression import O200k, E5Encoder
from src.batch2_text import E5_QUERY_PREFIX
import baselines
from contexts import strict_truncate

RANKS=(1,2,3,5,7,10); BINS=("0-99","100-249","250-499","500+"); SHUFFLES=5; SEED=20261110
def jl(p): return [json.loads(s) for s in open(p,encoding='utf-8') if s.strip()]
def offset(ctx, gold, enc):
    from src.compression import normalize_for_match
    n=normalize_for_match(ctx); g=normalize_for_match(gold)
    return len(enc.encode(n[:n.find(g)])) if g and g in n else None
def binof(x): return "0-99" if x<100 else "100-249" if x<250 else "250-499" if x<500 else "500+"
def boot(vals, seed):
    a=np.asarray(vals,dtype=float); n=len(a)
    if not n:return (None,None)
    rg=np.random.default_rng(seed); samples=a[rg.integers(0,n,size=(10000,n))].mean(axis=1)
    lo,hi=np.percentile(samples,[2.5,97.5]); return round(float(lo)*100,1),round(float(hi)*100,1)
def main():
    start=time.time(); torch.set_num_threads(2); np.set_num_threads(2) if hasattr(np,'set_num_threads') else None
    o=O200k(); enc=o.enc; texts=load_parent_texts()
    items={r['item_id']:r for r in item_rows() if r['category']=='answerable'}
    rankings={r['item_id']:r['ranking'] for r in jl(ROOT/'results/position_test/test_rankings_top100.jsonl')}
    saved={}
    for x in jl(ROOT/'results/mdpi_revision/contexts.jsonl'):
        if x['arm_id'] in ('M1_B512','M2_B512','M3_BGERerank_B512'): saved[(x['item_id'],x['arm_id'])]=x['context_sent']
    data=[]
    for iid,it in items.items():
        ps=[texts[p] for p in rankings[iid][:100]]; gold=it['gold_answer']; hits=[i for i,p in enumerate(ps[:10]) if contains_answer(p,[gold])[0]]
        if hits: data.append(dict(iid=iid,q=it['question'],gold=gold,ps=ps,natural=hits[0],gold_idxs=hits))
    assert len(data)==205, len(data)
    # Replacement pool: original non-gold passages ranks 11-100 in their original order.
    repl_count=dropped=0
    for item_no,d in enumerate(data,1):
        if item_no%10==0: print(f"[phase C] rebuild {item_no}/{len(data)}",flush=True)
        goldp=d['ps'][d['natural']]; distract=[p for i,p in enumerate(d['ps'][:10]) if i!=d['natural'] and not contains_answer(p,[d['gold']])[0]]
        # Multiple gold passages are removed. Replace count is number of affected items.
        if len(d['gold_idxs'])>1: repl_count+=1
        need=9-len(distract); pool=[p for p in d['ps'][10:] if not contains_answer(p,[d['gold']])[0]]
        distract += pool[:need]
        if len(distract)<9: dropped+=1; continue
        d['goldp']=goldp; d['distractors']=distract[:9]
        d['natural_ctx']=m1_hard_budget([d['ps'][i] for i in range(10)],512,o.count,o.truncate)
        d['offset']=offset('\n\n'.join(d['ps'][:10]),d['gold'],enc); d['offset_bin']=binof(d['offset'])
    data=[d for d in data if 'goldp' in d]
    assert len(data)==205-dropped
    # Natural M2/M3 rebuild checks before permutation use.
    e5=E5Encoder()
    natural_m2_match=natural_m3_match=0
    for item_no,d in enumerate(data,1):
        if item_no%10==0: print(f"[phase C] M2/M3 rebuild {item_no}/{len(data)}",flush=True)
        natural=[d['ps'][i] for i in range(10)]
        cand=build_candidates(natural); qv=e5.embed([E5_QUERY_PREFIX+d['q']])[0]
        vec=e5.embed([f"passage: {c.text}" for c in cand]); natural_scores=vec@qv
        got=m2_e5(cand,natural_scores,512,o.count,o.truncate).context
        natural_m2_match+=got==saved[(d['iid'],'M2_B512')]
        if len(d['gold_idxs'])==1:
            d['m2_score_by_text']={c.text:float(natural_scores[i]) for i,c in enumerate(cand)}
        # Score each distinct permutation passage set once, then retain its exact
        # per-passage scores for all six orderings.
        canonical=[d['goldp']]+d['distractors']
        natseq=[d['ps'][i] for i in range(10)]
        natural_ctx,natural_meta=baselines._m3_context(question=d['q'],passages=natseq,o200k=o,strict_truncate=strict_truncate)
        natural_m3_match+=natural_ctx==saved[(d['iid'],'M3_BGERerank_B512')]
        if len(d['gold_idxs'])==1:
            # The natural set is the permutation set for single-gold items.
            # Recover per-passage scores from the unchanged M3 metadata.
            meta=natural_meta
        else:
            _,meta=baselines._m3_context(question=d['q'],passages=canonical,o200k=o,strict_truncate=strict_truncate)
        order=meta['order']; scores=meta['scores']; score_by_index={idx:scores[j] for j,idx in enumerate(order)}
        d['m3_score_by_text']={canonical[i]:score_by_index[i] for i in range(10)}
        if len(d['gold_idxs'])>1:
            pcand=build_candidates(canonical); qv=e5.embed([E5_QUERY_PREFIX+d['q']])[0]
            pvec=e5.embed([f"passage: {c.text}" for c in pcand]); d['m2_score_by_text']={c.text:float(pvec[i]@qv) for i,c in enumerate(pcand)}
    # Single-gold natural M1 exactly unchanged.
    single=[d for d in data if len(d['gold_idxs'])==1]
    m1_natural=sum(m1_hard_budget([d['ps'][i] for i in range(10)],512,o.count,o.truncate)==saved[(d['iid'],'M1_B512')] for d in single)
    # Permutations and arms; shuffle control per item is mean over five random permutations.
    obs=[]; rng=random.Random(SEED)
    for item_no,d in enumerate(data,1):
        if item_no%10==0: print(f"[phase C] permutation {item_no}/{len(data)}",flush=True)
        g=d['goldp']; dis=d['distractors']
        for r in RANKS:
            seq=dis.copy(); seq.insert(r-1,g); seq=seq[:10]; d['target_rank']=r
            ctx1=m1_hard_budget(seq,512,o.count,o.truncate)
            arms={'M1':contains_answer(ctx1,[d['gold']])[0], 'M2':None,'M3':None,'FullTop10':contains_answer('\n\n'.join(seq),[d['gold']])[0]}
            if r<=5:
                raw,_=strict_truncate('\n\n'.join(seq[:5]),512,o); arms['RawTrunc']=contains_answer(raw,[d['gold']])[0]
                arms['DenseTop5']=contains_answer('\n\n'.join(seq[:5]),[d['gold']])[0]
            else: arms['RawTrunc']=arms['DenseTop5']=None
            cand=build_candidates(seq); scores=np.asarray([d['m2_score_by_text'][c.text] for c in cand]); m2=m2_e5(cand,scores,512,o.count,o.truncate).context
            arms['M2']=contains_answer(m2,[d['gold']])[0]
            order=sorted(range(10),key=lambda i:(-d['m3_score_by_text'][seq[i]],i)); m3,_=strict_truncate('\n\n'.join(seq[i] for i in order),512,o); arms['M3']=contains_answer(m3,[d['gold']])[0]
            sh=[]
            for _ in range(SHUFFLES):
                z=seq.copy(); rng.shuffle(z); sh.append(contains_answer(m1_hard_budget(z,512,o.count,o.truncate),[d['gold']])[0])
            arms['RandomShuffle']=float(np.mean(sh))
            for arm,val in arms.items(): obs.append(dict(item_id=d['iid'],target_rank=r,offset_bin=d['offset_bin'],arm=arm,recall=None if val is None else float(val)))
    # Aggregate by rank and offset bin with item-level bootstrap; shuffle unit is item mean.
    grouped={}
    for key in [('rank',r) for r in RANKS]+[('offset',b) for b in BINS]:
        typ,grp=key; grouped[key]={}
        for arm in ('M1','RawTrunc','DenseTop5','M2','M3','FullTop10','RandomShuffle'):
            vals=[]
            for d in data:
                if (typ=='rank' and d.get('target_rank')==grp): pass
            # data-level values are assembled from obs rows; each item is one bootstrap unit.
            selected=[x for x in obs if x['arm']==arm and x['recall'] is not None and ((x['target_rank']==grp) if typ=='rank' else (x['offset_bin']==grp))]
            byitem={x['item_id']:x['recall'] for x in selected}; vals=list(byitem.values()); lo,hi=boot(vals,SEED+sum(ord(c) for c in str(key)+arm))
            grouped[key][arm]=(len(vals),sum(vals) if vals else 0,round(100*np.mean(vals),1) if vals else None,lo,hi)
    # CSV: per item observations and all aggregate numbers.
    outrows=[]
    for x in obs: outrows.append(dict(row_type='item',item_id=x['item_id'],group='rank',group_value=x['target_rank'],arm=x['arm'],n=1,k=x['recall'],recall_pct=None if x['recall'] is None else 100*x['recall'],ci_low=None,ci_high=None,offset_bin=x['offset_bin']))
    for (typ,grp),arms in grouped.items():
        for arm,(n,k,p,lo,hi) in arms.items(): outrows.append(dict(row_type='aggregate',item_id='',group=typ,group_value=grp,arm=arm,n=n,k=k,recall_pct=p,ci_low=lo,ci_high=hi,offset_bin=''))
    OUT.mkdir(parents=True,exist_ok=True)
    with open(OUT/'phase_c_recall.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(outrows[0]));w.writeheader();w.writerows(outrows)
    # Figure; defer matplotlib import until models are no longer needed.
    del e5; baselines._RERANKER=None; gc.collect()
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5.5))
    styles={'M1':('o','tab:blue',2.7),'RawTrunc':('s','0.5',1.2),'DenseTop5':('^','0.55',1.2),'M2':('D','tab:green',1.4),'M3':('v','tab:red',2.7),'FullTop10':('*','tab:purple',1.4),'RandomShuffle':('x','tab:orange',1.4)}
    for arm,(mark,col,lw) in styles.items():
        xs=[];ys=[]
        for rank in RANKS:
            n,k,p,lo,hi=grouped[('rank',rank)][arm]
            if p is not None:xs.append(rank);ys.append(p)
        ax.plot(xs,ys,marker=mark,color=col,linewidth=lw,label=arm)
    ax.set(xlabel='Gold passage target rank',ylabel='Answer-evidence recall (%)',xticks=RANKS,ylim=(-3,103));ax.grid(alpha=.25);ax.legend(ncol=2)
    fig.text(.5,.01,'RawTrunc and DenseTop5 are shown only for target ranks 1–5.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.04,1,1));fig.savefig(OUT/'phase_c_recall.png',dpi=180);plt.close(fig)
    elapsed=time.time()-start; peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    def table(keys):
        lines=['| group | arm | n | recall % | 95% bootstrap CI |','|---|---:|---:|---:|---:|']
        for typ,g in keys:
            for arm in styles:
                n,k,p,lo,hi=grouped[(typ,g)][arm]; lines.append(f'| {g} | {arm} | {n} | {"NA" if p is None else f"{p:.1f}"} | {"NA" if lo is None else f"{lo:.1f}–{hi:.1f}"} |')
        return '\n'.join(lines)
    summary=f'''# Phase C: gold-position permutation test (recall only)\n\nThis analysis uses {len(data)} of the 205 answerable test items whose gold string occurs in the top 10. One gold-bearing passage per item was retained: the highest-ranked one. {repl_count} items had additional gold-bearing passages removed and replaced using clean passages from ranks 11–100; {dropped} items were dropped.\n\n**Sanity checks:** M2 natural-context rebuilds matched saved contexts for {natural_m2_match}/{len(data)} items. M3 natural-context rebuilds matched saved contexts for {natural_m3_match}/{len(data)} items. For the {len(single)} single-gold-passage items, natural-rank M1 reproduced the saved natural M1 context for {m1_natural}/{len(single)}.\n\nGold offset bins use the phase B manuscript definition: the number of o200k tokens in the normalized top-10 concatenation before the first normalized gold match, with passages joined by a blank line. Bin counts: { {b:sum(d['offset_bin']==b for d in data) for b in BINS} }. Intervals are 95% item-level percentile bootstrap intervals (10,000 resamples; seed {SEED}); each item contributes once, with the random-shuffle arm averaged over its five shuffles.\n\nPermuted contexts are artificial. M2 and M3 score passages individually, so their curves are near-flat by construction; small variation can arise from ties, packing order, and where the 512-token budget cut falls. FullTop10 is an upper reference.\n\n## Recall by target rank\n\n{table([('rank',r) for r in RANKS])}\n\n## Recall by natural gold token-offset bin\n\n{table([('offset',b) for b in BINS])}\n\nElapsed: {elapsed:.1f} seconds. Peak resident memory reported by getrusage: {peak} (platform units; macOS reports bytes).\n'''
    (OUT/'summary.md').write_text(summary,encoding='utf-8')
    print(summary)
if __name__=='__main__': main()
