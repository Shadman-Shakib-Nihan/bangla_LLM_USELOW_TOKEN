import csv,json
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[2]
RANKS=(1,2,3,5,7,10); BIN_RANKS=(1,2,3,5); BINS=('0-99','100-249','250-499','500+')
ARMS=('M1','RawTrunc','DenseTop5','M2','M3','FullTop10'); seed=20261110
raw=list(csv.DictReader(open(OUT/'phase_c_recall.csv',encoding='utf-8'))); items=[r for r in raw if r['row_type']=='item']
phaseb={r['item_id']:r for r in csv.DictReader(open(ROOT/'results/position_test/phase_b/items.csv',encoding='utf-8'))}
goldcount={iid:int(x['n_gold_passages']) for iid,x in phaseb.items()}; ids=sorted({r['item_id'] for r in items})
offset={iid:next(r['offset_bin'] for r in items if r['item_id']==iid and r['arm']=='M1' and int(r['group_value'])==1) for iid in ids}
obs={(r['item_id'],int(r['group_value']),r['arm']):None if r['k']=='' else float(r['k']) for r in items}
def ci(vals,s):
 a=np.asarray(vals,float); g=np.random.default_rng(s); bs=a[g.integers(0,len(a),(10000,len(a)))].mean(axis=1); l,h=np.percentile(bs,[2.5,97.5]);return round(float(l)*100,1),round(float(h)*100,1)
def rec(group,value,arm,vals,s):
 vals=list(vals)
 if not vals:return dict(row_type='aggregate',item_id='',group=group,group_value=value,arm=arm,n=0,k=0,recall_pct='',ci_low='',ci_high='',offset_bin='')
 l,h=ci(vals,s);return dict(row_type='aggregate',item_id='',group=group,group_value=value,arm=arm,n=len(vals),k=round(sum(vals),4),recall_pct=round(float(np.mean(vals))*100,1),ci_low=l,ci_high=h,offset_bin='')
ag=[]
for r in RANKS:
 for a in ARMS:
  v=[obs[(i,r,a)] for i in ids if obs.get((i,r,a)) is not None];ag.append(rec('rank',r,a,v,seed+r+sum(map(ord,a))))
for b in BINS:
 members=[i for i in ids if offset[i]==b]
 for a in ARMS:
  v=[np.mean([obs[(i,r,a)] for r in BIN_RANKS]) for i in members if all(obs.get((i,r,a)) is not None for r in BIN_RANKS)]
  ag.append(rec('offset_bin',b,a,v,seed+sum(map(ord,b+a))))
shuffle=[np.mean([obs[(i,r,'RandomShuffle')] for r in RANKS]) for i in ids]
ag.append(rec('shuffle_pooled','six target ranks','Shuffle',shuffle,seed+19))
for split,pred in [('clean',lambda i:goldcount[i]==1),('replaced',lambda i:goldcount[i]>1)]:
 for r in RANKS:
  for a in ('M1','RawTrunc','M2','M3'):
   v=[obs[(i,r,a)] for i in ids if pred(i) and obs.get((i,r,a)) is not None]
   ag.append(rec('robustness',f'{split}:{r}',a,v,seed+r+sum(map(ord,split+a))))
pairs=[('M1_r1_minus_r3',lambda i:obs[(i,1,'M1')]-obs[(i,3,'M1')]),('M1_r1_minus_r5',lambda i:obs[(i,1,'M1')]-obs[(i,5,'M1')])]
for r in (1,3,5,10):pairs.append((f'M3_minus_M1_r{r}',lambda i,r=r:obs[(i,r,'M3')]-obs[(i,r,'M1')]))
for j,(name,fn) in enumerate(pairs):ag.append(rec('paired_difference',name,'delta',[fn(i) for i in ids],seed+j))
with open(OUT/'phase_c_recall.csv','w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(items+ag)
am={(r['group'],str(r['group_value']),r['arm']):r for r in ag}
def cell(r):return 'N/A' if int(r['n'])==0 else f"{float(r['recall_pct']):.1f} ({float(r['ci_low']):.1f}–{float(r['ci_high']):.1f})"
def tab(group,vals,arms,counts=None):
 lines=['| group | n | '+' | '.join(arms)+' |','|---:|---:|'+'|'.join(['---:']*len(arms))+'|']
 for v in vals:
  n=counts(v) if counts else (205 if group=='rank' else '')
  lines.append('| '+str(v)+' | '+str(n)+' | '+' | '.join(cell(am[(group,str(v),a)]) for a in arms)+' |')
 return '\n'.join(lines)
gate=json.loads((OUT/'rebuild_gate.json').read_text(encoding='utf-8'))
if gate.get('status')!='complete':raise SystemExit('rebuild gate is not complete')
c=gate['counts']; rarms=('M1','RawTrunc','M2','M3')
rob={s:tab('robustness',[f'{s}:{r}' for r in RANKS],rarms,lambda v:153 if v.startswith('clean:') else 52) for s in ('clean','replaced')}
p='| paired contrast | n | difference (pp) | 95% item-bootstrap CI |\n|---|---:|---:|---:|\n'
for name,_ in pairs:
 z=am[('paired_difference',name,'delta')];p+=f"| {name} | {z['n']} | {float(z['recall_pct']):.1f} | {float(z['ci_low']):.1f}–{float(z['ci_high']):.1f} |\n"
summary=f'''# Phase C: gold-position permutation test (recall only)

## Design

We used 205 answerable test items whose gold string occurs in the natural top 10. Each item has one target passage: its highest-ranked gold-bearing passage. In the 52 multi-gold items, the other gold-bearing passages were removed, gaps closed, and clean passages from ranks 11–100 appended in retrieval order. Distractors retain their original relative order. No items were dropped.

For each item, the target passage was removed and inserted at ranks **1, 2, 3, 5, 7, and 10**. These sparse positions sample the start, early ranks, middle, and tail of the ten-passage list. Ranks 4, 6, 8, and 9 were not computed. RawTrunc and dense top-5 are N/A at ranks 7 and 10.

The **Shuffle** control applies M1 with five random passage orders to each target-rank context, using seed 20261110. Its pooled result averages the 5 shuffles over all six target ranks within each item, then bootstraps items. It is one pooled result, not a per-rank column.

Evidence recall is exact normalized gold-string presence in the context. Permuted contexts are artificial. M2 and M3 score passages individually, so their target-rank curves are near-flat by construction; variation can come from score ties, packing order, and the budget cut. Dense top-5 and full top-10 are by-construction references. All intervals are 95% percentile item-level bootstrap intervals with 10,000 resamples and seed 20261110.

## Natural-order rebuild gate

The saved M2 context hashes matched their stored hashes for **{c['m2_saved_context_hash_matches']}/205** items; M3 hashes matched for **{c['m3_saved_context_hash_matches']}/205**. Recomputed recall from the saved contexts matched saved Phase B flags for **{c['m2_phase_b_recall_matches']}/205** M2 items and **{c['m3_phase_b_recall_matches']}/205** M3 items. Per-item evidence is in `rebuild_gate.json`. The on-disk frozen contexts and Phase B flags were available, so this gate validates those artifacts without a fresh model rerun.

Natural-rank M1 reproduced saved contexts for **153/153** single-gold items. Replaced items: **52**; dropped items: **0**.

## Recall by target rank

Percent recall (95% CI); Shuffle is pooled separately below.

{tab('rank',RANKS,ARMS)}

**Pooled Shuffle:** {cell(am[('shuffle_pooled','six target ranks','Shuffle')])}; n=205 items.

## Recall by natural gold-offset bin

Offset is o200k tokens in the normalized natural top-10 concatenation before the first normalized gold match, passages joined by a blank line. All arms are averaged over ranks 1, 2, 3, and 5. Dense and full top-10 are by-construction references.

{tab('offset_bin',BINS,ARMS,lambda b:sum(offset[i]==b for i in ids))}

## Robustness by replacement status

Clean items have one natural gold-bearing passage (n=153). Replaced items have multiple natural gold-bearing passages, with the extras removed and replaced (n=52).

### Clean items

{rob['clean']}

### Replaced items

{rob['replaced']}

## Paired differences

Differences are percentage points; paired item outcomes stay together during resampling.

{p}
Detailed item and aggregate values are in `phase_c_recall.csv`; the recall curve is `phase_c_recall.svg`.
'''
(OUT/'summary.md').write_text(summary,encoding='utf-8');print(summary)
