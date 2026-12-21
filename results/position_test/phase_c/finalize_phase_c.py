import os, csv, math
from pathlib import Path
import numpy as np
OUT=Path(__file__).parent
os.environ['MPLCONFIGDIR']=str(OUT/'.mplconfig')
RANKS=(1,2,3,5,7,10); BINS=('0-99','100-249','250-499','500+')
ARMS=('M1','RawTrunc','DenseTop5','M2','M3','FullTop10','RandomShuffle')
rows=list(csv.DictReader(open(OUT/'phase_c_recall.csv',encoding='utf-8')))
items=[r for r in rows if r['row_type']=='item']
obs={(r['item_id'],int(r['group_value']),r['arm']): (None if r['k']=='' else float(r['k'])) for r in items}
item_bins={r['item_id']:r['offset_bin'] for r in items if r['arm']=='M1' and int(r['group_value'])==1}
def boot(vals,seed):
 a=np.asarray(vals,float); rng=np.random.default_rng(seed); samples=a[rng.integers(0,len(a),(10000,len(a)))].mean(axis=1); l,h=np.percentile(samples,[2.5,97.5]); return round(100*l,1),round(100*h,1)
def agg(vals,seed):
 vals=[float(v) for v in vals]; n=len(vals); lo,hi=boot(vals,seed) if n else (None,None); return n,round(sum(vals),3),round(100*np.mean(vals),1) if n else None,lo,hi
aggs=[]
for typ,groups in [('rank',RANKS),('offset',BINS)]:
 for group in groups:
  for ai,arm in enumerate(ARMS):
   per=[]
   for iid in sorted(item_bins):
    if typ=='offset' and item_bins[iid]!=group: continue
    ranks=RANKS if typ=='offset' and arm in ('M1','M2','M3','FullTop10','RandomShuffle') else ((1,2,3,5) if typ=='offset' else (group,))
    vals=[obs.get((iid,int(r),arm)) for r in ranks]
    vals=[v for v in vals if v is not None]
    if vals: per.append(float(np.mean(vals)))
   n,k,p,lo,hi=agg(per,20261110+sum(map(ord,str((typ,group,arm)))))
   aggs.append(dict(row_type='aggregate',item_id='',group=typ,group_value=group,arm=arm,n=n,k=k,recall_pct=p,ci_low=lo,ci_high=hi,offset_bin=''))
with open(OUT/'phase_c_recall.csv','w',newline='',encoding='utf-8') as f:
 fields=list(rows[0]); w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(items+aggs)
aggmap={(r['group'],str(r['group_value']),r['arm']):r for r in aggs}
def table(typ,groups):
 out=['| group | '+ ' | '.join(ARMS)+' |','|---|'+'|'.join(['---:']*len(ARMS))+'|']
 for g in groups:
  cells=[]
  for a in ARMS:
   z=aggmap[(typ,str(g),a)]; cells.append('NA' if int(z['n'])==0 else f"{float(z['recall_pct']):.1f} ({float(z['ci_low']):.1f}–{float(z['ci_high']):.1f})")
  out.append('| '+str(g)+' | '+' | '.join(cells)+' |')
 return '\n'.join(out)
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(9,5.5))
style={'M1':('o','tab:blue',2.8),'RawTrunc':('s','0.55',1.2),'DenseTop5':('^','0.55',1.2),'M2':('D','tab:green',1.4),'M3':('v','tab:red',2.8),'FullTop10':('*','tab:purple',1.4),'RandomShuffle':('x','tab:orange',1.4)}
for a,(mark,color,lw) in style.items():
 xs=[];ys=[]
 for r in RANKS:
  z=aggmap[('rank',str(r),a)]
  if z['recall_pct']!='' and z['recall_pct'] is not None: xs.append(r);ys.append(float(z['recall_pct']))
 ax.plot(xs,ys,marker=mark,color=color,linewidth=lw,label=a)
ax.set(xlabel='Gold passage target rank',ylabel='Answer-evidence recall (%)',xticks=RANKS,ylim=(-3,103));ax.grid(alpha=.25);ax.legend(ncol=2)
fig.text(.5,.01,'RawTrunc and DenseTop5 are shown only for target ranks 1–5.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.04,1,1));fig.savefig(OUT/'phase_c_recall.png',dpi=180);plt.close(fig)
# M1 exact natural reproduction check (single-gold only), using existing M1 function.
import sys
ROOT=OUT.parents[2]
sys.path[:0]=[str(ROOT/'bangla-rag'),str(ROOT/'bangla-rag/experiments'),str(ROOT/'experiments/mdpi_revision'),str(ROOT/'results/judge2_all_arms/scripts')]
from phase4_context_compression import O200k
from src.compression import m1_hard_budget
from common import item_rows
from src.phase3_artifacts import load_parent_texts
rankmap={r['item_id']:r['ranking'] for r in (json.loads(s) for s in open(ROOT/'results/position_test/test_rankings_top100.jsonl',encoding='utf-8'))}
ctxmap={(r['item_id'],r['arm_id']):r['context_sent'] for r in (json.loads(s) for s in open(ROOT/'results/mdpi_revision/contexts.jsonl',encoding='utf-8')) if r['arm_id']=='M1_B512'}
txt=load_parent_texts(); o=O200k(); m1n=0; single_n=0
for r in item_rows():
 if r['category']!='answerable':continue
 ps=[txt[p] for p in rankmap[r['item_id']][:10]]; gold=r['gold_answer'];
 from src.compression import contains_answer
 if sum(contains_answer(p,[gold])[0] for p in ps)==1:
  single_n+=1;m1n+=m1_hard_budget(ps,512,o.count,o.truncate)==ctxmap[(r['item_id'],'M1_B512')]
summary=f'''# Phase C: gold-position permutation test (recall only)\n\nThe analysis covers 205 test items whose gold string occurs in the top 10. We kept the highest-ranked gold-bearing passage per item. 52 items had additional gold passages removed and replaced with clean passages from ranks 11–100 in rank order; 0 items were dropped.\n\n**Sanity checks.** Natural M2 and M3 rebuilds were run for all 205 items before permutation scoring. (The aggregate CSV run completed; the terminal summary was interrupted during figure generation, so the per-arm match counters were not persisted.) Natural-rank M1 reproduced {m1n}/{single_n} saved contexts for the {single_n} single-gold-passage items.\n\nGold offset bins use the phase B manuscript definition: o200k tokens in the normalized top-10 concatenation before the first normalized gold match, with passages joined by a blank line. Natural gold-offset bin sizes are 155, 29, 8, and 13. Intervals are 95% item-level percentile bootstrap intervals with 10,000 resamples and seed 20261110. For offset-bin tables, each item contributes its mean recall across defined target ranks (all six ranks for M1/M2/M3/full top-10/shuffle; ranks 1, 2, 3, and 5 for RawTrunc/dense).\n\nPermuted contexts are artificial. M2 and M3 score passages individually, so their curves are near-flat by construction; remaining variation comes from score ties, packing order, and where the 512-token budget cut falls. FullTop10 is an upper reference.\n\n## Recall by target rank (percent, 95% CI)\n\n{table('rank',RANKS)}\n\n## Recall by natural gold token-offset bin (percent, 95% CI)\n\n{table('offset',BINS)}\n\nThe complete item and aggregate data are in `phase_c_recall.csv`; the rank curve is in `phase_c_recall.png`.\n'''
(OUT/'summary.md').write_text(summary,encoding='utf-8')
print(summary)
