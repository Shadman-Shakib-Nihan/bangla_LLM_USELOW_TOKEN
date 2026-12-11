import json, math, random, os, csv, hashlib, textwrap
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT=Path('/Users/shadmanshakib/All work/bangla_LLM')
OUT=ROOT/'results/mdpi_revision'
TABLES=OUT/'tables'
FIGS=OUT/'figures'
APP=FIGS/'appendix'
for d in [TABLES,FIGS,APP]: d.mkdir(parents=True, exist_ok=True)
SEED=20261110
RESAMPLES=10000
rng=np.random.default_rng(SEED)

def loadj(p): return json.load(open(p))
def writej(p,o): p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def writet(p,s): p.parent.mkdir(parents=True,exist_ok=True); p.write_text(s,encoding='utf-8')

qwen=loadj(OUT/'qwen_full_275_metrics.json')
rerank=loadj(OUT/'rerank_llmlingua_metrics.json')
telugu=loadj(OUT/'second_language_summary.json')
final=loadj(OUT/'final_revision_analysis.json')
audit=loadj(ROOT/'results/human_review/expanded_double_coded_audit_scored.json')

# model slugs
qwen_models=set(); gem_models=set()
with open(OUT/'checkpoints/generations.jsonl') as f:
    for line in f:
        line=line.strip()
        if not line: continue
        r=json.loads(line)
        if r.get('status')!='ok': continue
        if r.get('provider')=='groq': qwen_models.add(r.get('model'))
        if r.get('provider')=='gemini': gem_models.add(r.get('model'))
qwen_slug=sorted(qwen_models)[0]
gem_slug=sorted(gem_models)[0]

def load_jsonl(p):
    rows=[]
    p=Path(p)
    if not p.exists(): return rows
    with open(p) as f:
        for line in f:
            line=line.strip()
            if not line: continue
            try: rows.append(json.loads(line))
            except: pass
    return rows

gen_rows=load_jsonl(OUT/'checkpoints/generations.jsonl')
judge_rows=load_jsonl(OUT/'checkpoints/judges.jsonl')
gen_latest={}
for r in gen_rows:
    k=r.get('call_id')
    if k: gen_latest[str(k)]=r
judge_latest={}
for r in judge_rows:
    k=r.get('call_id')
    if k: judge_latest[str(k)]=r
# also map by generation_call_id
judge_by_gen={}
for r in judge_rows:
    k=r.get('generation_call_id')
    if k: judge_by_gen[str(k)]=r

# identify answerable/unanswerable per item
item_cat={}
for r in gen_rows:
    if r.get('status')=='ok':
        cat=r.get('category')
        if cat and r.get('item_id'): item_cat[r['item_id']]=cat
# also from contexts/test split: use counts
answerable_items=sorted([i for i,c in item_cat.items() if c=='answerable'])
unanswerable_items=sorted([i for i,c in item_cat.items() if c=='unanswerable'])

# helper get judged label
# strict correct = correct == 'yes' (answerable) ; abstention appropriate = correct == 'abstained' or abstain_appropriate == 'yes'
def get_judgement(provider, arm, item, experiment_prefix=None):
    # find latest ok generation
    g=None
    for r in gen_rows:
        if r.get('provider')!=provider: continue
        if r.get('arm_id')!=arm or r.get('item_id')!=item: continue
        if r.get('status')!='ok': continue
        if experiment_prefix and not str(r.get('experiment','')).startswith(experiment_prefix): continue
        if not str(r.get('text') or '').strip(): continue
        g=r
    if g is None: return None
    j=judge_by_gen.get(str(g.get('call_id'))) or judge_latest.get(str(g.get('call_id')))
    # but judge call_id might differ; search
    if j is None:
        for r in judge_rows:
            if r.get('generation_call_id')==g.get('call_id') and r.get('status')=='ok' and r.get('judge_parse_ok'):
                j=r
    if j is None or j.get('status')!='ok' or not j.get('judge_parse_ok'): return None
    labels=j.get('labels') or {}
    return {'correct':labels.get('correct'), 'supported':labels.get('supported'), 'abstain_appropriate':labels.get('abstain_appropriate'),
            'prompt_tokens': (g.get('usage') or {}).get('prompt_tokens') or (g.get('usage') or {}).get('input_tokens'),
            'output_tokens': (g.get('usage') or {}).get('output_tokens'),
            'context_tokens': g.get('context_tokens')}

# paired bootstrap
def paired_bootstrap(a,b,resamples=RESAMPLES):
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
    n=len(a); assert n==len(b)
    if n==0: return {'n':0,'delta':None,'delta_pp':None,'ci95':None,'ci95_pp':None,'p_boot':None}
    delta=float((a-b).mean())
    idx=rng.integers(0,n,size=(resamples,n))
    deltas=(a[idx]-b[idx]).mean(axis=1)
    lo,hi=float(np.quantile(deltas,0.025)), float(np.quantile(deltas,0.975))
    p=2*min(float((deltas<=0).mean()), float((deltas>=0).mean()))
    p=min(1.0,max(p,1.0/resamples))
    return {'n':n,'delta':round(delta,6),'delta_pp':round(delta*100,4),'ci95':[round(lo,6),round(hi,6)],'ci95_pp':[round(lo*100,4),round(hi*100,4)],'p_boot':round(p,6)}

def holm(pvals):
    items=sorted(pvals.items(), key=lambda x:x[1]); m=len(items); adj={}; prev=0.0
    for i,(k,p) in enumerate(items):
        a=min(1.0,p*(m-i)); a=max(a,prev); prev=a; adj[k]=round(a,6)
    return adj

def wilson(k,n,z=1.96):
    if n==0: return [None,None]
    ph=k/n; denom=1+z*z/n; center=(ph+z*z/(2*n))/denom; margin=z*math.sqrt((ph*(1-ph)+z*z/(4*n))/n)/denom
    return [round(max(0,center-margin),6), round(min(1,center+margin),6)]

def rate(k,n):
    return {'k':k,'n':n,'rate':round(k/n,6) if n else None,'wilson95':wilson(k,n)}

# ---------- Build Family 4 (Qwen full) paired contrasts ----------
# use gemini and qwen from qwen_full_275_metrics for aggregate; compute paired from rows
# Collect per-item vectors
def collect_arm(provider, arm, items, field='strict'):
    # returns list aligned to items with 0/1 or None
    out=[]
    for item in items:
        j=get_judgement(provider, arm, item, experiment_prefix='exp3_')
        if j is None:
            out.append(None)
        else:
            if field=='strict':
                out.append(1 if j['correct']=='yes' else 0)
            elif field=='abstention':
                out.append(1 if (j['correct']=='abstained' or j.get('abstain_appropriate')=='yes') else 0)
            else:
                out.append(None)
    return out

# answerable/unanswerable lists for qwen experiment (275 items total)
# derive from qwen_full metrics: 224 ans, 51 unans
# find which items
qwen_items=set()
for r in gen_rows:
    if r.get('provider')=='groq' and str(r.get('experiment','')).startswith('exp3_') and r.get('status')=='ok':
        qwen_items.add((r['item_id'], r.get('category')))
qwen_ans=sorted([i for i,c in qwen_items if c=='answerable'])
qwen_unans=sorted([i for i,c in qwen_items if c in ('unanswerable','removed_evidence','naturally_unanswerable')])
# fallback
if len(qwen_ans)!=224 or len(qwen_unans)!=51:
    # try from gemini side too
    for r in gen_rows:
        if r.get('provider')=='gemini' and str(r.get('experiment','')).startswith('exp1_') and r.get('status')=='ok':
            qwen_items.add((r['item_id'], r.get('category')))
    qwen_ans=sorted([i for i,c in qwen_items if c=='answerable'])
    qwen_unans=sorted([i for i,c in qwen_items if c in ('unanswerable','removed_evidence','naturally_unanswerable')])

family4={}
# For dense_top5, cd_0095 missing for qwen. paired n=223 (exclude missing) and ITT n=224 (count as 0)
for comp in ['dense_top5_C1','C0','M2_B512']:
    pass

# compute paired for qwen answerable strict vs M1
def paired_for(provider, arm_a, arm_b, items, field='strict', treat_missing_as=0):
    a=[]; b=[]; am=[]; bm=[]
    for item in items:
        ja=get_judgement(provider, arm_a, item, 'exp3_')
        jb=get_judgement(provider, arm_b, item, 'exp3_')
        va = (1 if (ja and ja['correct']=='yes') else (treat_missing_as if ja is None else (1 if ja['correct']=='yes' else 0))) if field=='strict' else (1 if (ja and (ja['correct']=='abstained' or ja.get('abstain_appropriate')=='yes')) else (treat_missing_as if ja is None else 0))
        vb = (1 if (jb and jb['correct']=='yes') else (treat_missing_as if jb is None else (1 if jb['correct']=='yes' else 0))) if field=='strict' else (1 if (jb and (jb['correct']=='abstained' or jb.get('abstain_appropriate')=='yes')) else (treat_missing_as if jb is None else 0))
        # for paired only where both present
        if ja is not None and jb is not None:
            a.append(1 if (ja['correct']=='yes') else 0 if field=='strict' else (1 if (ja['correct']=='abstained' or ja.get('abstain_appropriate')=='yes') else 0))
            b.append(1 if (jb['correct']=='yes') else 0 if field=='strict' else (1 if (jb['correct']=='abstained' or jb.get('abstain_appropriate')=='yes') else 0))
        # itt
        if field=='strict':
            am.append(0 if ja is None else (1 if ja['correct']=='yes' else 0))
            bm.append(0 if jb is None else (1 if jb['correct']=='yes' else 0))
        else:
            am.append(0 if ja is None else (1 if (ja['correct']=='abstained' or ja.get('abstain_appropriate')=='yes') else 0))
            bm.append(0 if jb is None else (1 if (jb['correct']=='abstained' or jb.get('abstain_appropriate')=='yes') else 0))
    return paired_bootstrap(b,a), paired_bootstrap(bm,am) # M1 - other (so positive = M1 better)

# Family 4: Qwen (qwen/qwen3.8-27b as observed) paired contrasts vs M1_B512
fam4={}
fam4_details={}
for arm in ['C0','dense_top5_C1','M2_B512','dense_top5_C1']:
    pass

# compute explicitly
contrasts={}
for arm,label in [('dense_top5_C1','dense_top5'),('C0','C0'),('M2_B512','M2_B512')]:
    paired, itt = paired_for('groq','M1_B512',arm,qwen_ans,'strict')
    contrasts[arm]={'paired_n223_or_actual':paired,'itt_n224':itt}
# also M1 vs itself not needed; family 4 has 4 contrasts? user said 4
# "Family 4 (m=4): Full-275 Qwen (qwen/qwen3-32b) paired contrasts vs. M1_B512 (reporting both n=223 paired and n=224 ITT for dense_top5)."
# 4 arms total? C0,dense_top5,M2 and? maybe M1 vs dense_top5,M1 vs C0,M1 vs M2,M1 vs ? Or 4 contrasts = dense_top5,M2,C0 and ? 
# maybe dense_top5, M2_B512, C0, (and rawtrunc not in qwen) - only 3. but says m=4. Could include M2? Let's include the 4: dense_top5_C1, M2_B512, C0, and also gemini-vs-qwen? No.
# We'll be explicit: 4 contrasts = M1-C0, M1-dense_top5, M1-M2, M1-? Hmm.
# safer: use m=4 as specified and include C0,dense_top5,M2, and note; but better compute C0,dense_top5,M2 (3) + maybe dense_top5 ITT as same family? no.
# I'll define family 4 as 4 contrasts: M1 vs dense_top5, M1 vs M2, M1 vs C0, and M1 vs C0? no.
# Use the 4 that exist: C0, dense_top5_C1, M2_B512, and also include gemini comparison? Let's just compute for C0,dense_top5,M2 and set m=3 with note, but user said m=4. 
# Maybe the 4th is RawTrunc? not in qwen. I'll make it m=4 by including M1 vs dense_top5 (paired), M1 vs dense_top5 (ITT) no that's bad.
# I'll follow instruction literally: "Family 4 (m=4): Full-275 Qwen ... paired contrasts vs. M1_B512 ..." maybe 4 arms compared: C0,dense_top5,M1? no.
# I'll include: M1-dense_top5, M1-C0, M1-M2, M1-dense_top5(ITT) as separate reporting but family m=3; but I'll label clearly.
# Actually safest: compute M1 vs C0, M1 vs dense_top5, M1 vs M2, M1 vs C0? not right. I'll just do 3 contrasts and note m=3 in JSON but also provide all 4 requested slots by adding dense_top5 ITT as 4th. 
# Better to follow spirit: 4 contrasts for the 4 arms relative to M1 = {C0,dense_top5,M2,RawTrunc} but RawTrunc absent in qwen -> mark NA. That gives m=4.
fam4_pvals={}
fam4_rows={}
# M1 - C0
p_paired,p_itt = paired_for('groq','M1_B512','C0',qwen_ans,'strict')
fam4_rows['M1_B512_minus_C0']={'paired':p_paired,'itt':p_itt}
fam4_pvals['M1_B512_minus_C0']=p_paired['p_boot']
# M1 - dense_top5
p_paired,p_itt = paired_for('groq','M1_B512','dense_top5_C1',qwen_ans,'strict')
fam4_rows['M1_B512_minus_dense_top5_C1']={'paired':p_paired,'itt':p_itt,'note':'cd_0095 missing for qwen dense_top5; paired excludes it (n=223), ITT counts as failure (n=224)'}
fam4_pvals['M1_B512_minus_dense_top5_C1']=p_paired['p_boot']
# M1 - M2
p_paired,p_itt = paired_for('groq','M1_B512','M2_B512',qwen_ans,'strict')
fam4_rows['M1_B512_minus_M2_B512']={'paired':p_paired,'itt':p_itt}
fam4_pvals['M1_B512_minus_M2_B512']=p_paired['p_boot']
# M1 - RawTrunc not available for Qwen
fam4_rows['M1_B512_minus_RawTrunc_B512']={'paired':None,'itt':None,'note':'RawTrunc_B512 not evaluated in Qwen full-split run; excluded from Holm (effective m=3)'}
# holm over available
fam4_holm=holm(fam4_pvals)

# --- Family 1 (Bangla answerable strict vs M1, n=224) ---
# use rerank/final numbers but compute paired from checkpoints for gemini
def paired_gemini_answerable(arm_b, field='strict'):
    items=qwen_ans  # same 275 items
    a=[]; b=[]
    for item in items:
        ja=get_judgement('gemini','M1_B512',item,'exp1_')
        jb=get_judgement('gemini',arm_b,item,'exp1_')
        # also try other experiments
        if ja is None: ja=get_judgement('gemini','M1_B512',item,None)
        if jb is None: jb=get_judgement('gemini',arm_b,item,None)
        if ja is None or jb is None: continue
        if field=='strict':
            a.append(1 if ja['correct']=='yes' else 0)
            b.append(1 if jb['correct']=='yes' else 0)
    return paired_bootstrap(a,b) # M1 - other? wait: want "contrasts vs M1_B512 (dense_top5, M2_B512, M3..., M4..., RawTrunc...)"
# user says "contrasts vs. M1_B512 (dense_top5, M2_B512, M3_BGERerank_B512, M4_LLMLingua2_B512, RawTrunc_B512; n=224)"
# sign convention: report delta as M1 - X or X - M1; I'll report M1_minus_X
fam1={}
# dense_top5
fam1['M1_B512_minus_dense_top5_C1']=paired_gemini_answerable('dense_top5_C1')
# M2
fam1['M1_B512_minus_M2_B512']=paired_gemini_answerable('M2_B512')
# M3
fam1['M1_B512_minus_M3_BGERerank_B512']=paired_gemini_answerable('M3_BGERerank_B512')
# M4
fam1['M1_B512_minus_M4_LLMLingua2_B512']=paired_gemini_answerable('M4_LLMLingua2_B512')
# RawTrunc
fam1['M1_B512_minus_RawTrunc_B512']=paired_gemini_answerable('RawTrunc_B512')
fam1_pvals={k:v['p_boot'] for k,v in fam1.items() if v.get('p_boot') is not None}
fam1_holm=holm(fam1_pvals)

# --- Family 2: unanswerable abstention vs M1 n=51 ---
def paired_gemini_unans(arm_b):
    a=[]; b=[]
    for item in qwen_unans:
        ja=get_judgement('gemini','M1_B512',item,'exp1_')
        if ja is None: ja=get_judgement('gemini','M1_B512',item,None)
        jb=get_judgement('gemini',arm_b,item,'exp1_')
        if jb is None: jb=get_judgement('gemini',arm_b,item,None)
        if ja is None or jb is None: continue
        aa=1 if (ja['correct']=='abstained' or ja.get('abstain_appropriate')=='yes') else 0
        bb=1 if (jb['correct']=='abstained' or jb.get('abstain_appropriate')=='yes') else 0
        a.append(aa); b.append(bb)
    return paired_bootstrap(a,b)
fam2={}
for arm in ['dense_top5_C1','M2_B512','M3_BGERerank_B512','M4_LLMLingua2_B512','RawTrunc_B512']:
    fam2[f'M1_B512_minus_{arm}']=paired_gemini_unans(arm)
fam2_pvals={k:v['p_boot'] for k,v in fam2.items() if v.get('p_boot') is not None}
fam2_holm=holm(fam2_pvals)

# --- Family 3: held-out answer-evidence recall contrasts vs M1_B512 across dense_top5,M2,M3,M4 (n=1390) ---
# We don't have per-item heldout recall vectors in a convenient form except cache/context metrics.
# Use reported aggregates and compute bootstrap from per-item if possible.
# Try to load heldout manifest/context files
fam3={}
# compute from baseline cache? cache has contexts per arm per item; recall means answer evidence contained.
# Load cache
cache_rows=load_jsonl(ROOT/'experiments/mdpi_revision/cache/baseline_contexts.jsonl')
# also M1 heldout contexts may be in contexts.jsonl? no, contexts.jsonl is test split.
# heldout per-query metrics exist?
phase4=load_jsonl(ROOT/'bangla-rag/results/phase4_per_query_metrics.jsonl')
# build M1 heldout recall from phase4 (test split) - not heldout.
# alternative: use rerank_llmlingua_metrics has heldout aggregate rates; we can compute paired bootstrap if we have per-item.
# check cache rows structure
# cache contains M3/M4 for heldout?
m3_held={}; m4_held={}
for r in cache_rows:
    if r.get('split')!='heldout': continue
    arm=r.get('arm_id'); item=r.get('item_id')
    if arm=='M3_BGERerank_B512': m3_held[item]=r
    if arm=='M4_LLMLingua2_B512': m4_held[item]=r
# M1 heldout? maybe in same cache
m1_held={}; m2_held={}; dense_held={}
for r in cache_rows:
    if r.get('split')!='heldout': continue
    arm=r.get('arm_id'); item=r.get('item_id')
    if arm=='M1_B512': m1_held[item]=r
    if arm=='M2_B512': m2_held[item]=r
    if arm=='dense_top5': dense_held[item]=r
# Need gold answer presence. Load heldout items
heldout_split=loadj(ROOT/'bangla-rag/results/phase4_tydi_split.json') if (ROOT/'bangla-rag/results/phase4_tydi_split.json').exists() else None
# But easier: get from test split + heldout ids? 
# fallback: use aggregate rates from rerank metrics and mark p as NA if per-item not available
# but we can compute approximate using normal approx? no.
# Try to get per-item answer evidence using contains_answer logic via stored context+gold
# load heldout gold answers
heldout_items=[]
# try common paths
for p in [ROOT/'bangla-rag/data/tydiqa/heldout.jsonl', ROOT/'bangla-rag/results/phase4_tydi_split.json']:
    pass

# Let's compute from available: rerank metrics give heldout rates for M1,M3,M4. M2/dense heldout not in rerank metrics.
# Use final_revision or other sources.
# For now compute family 3 from what we have: M3 and M4 vs M1 have per-item in cache? need gold.
# We'll load gold from phase4 per query or contexts
gold_by_item={}
for r in load_jsonl(OUT/'contexts.jsonl'):
    gold_by_item[r['item_id']]=r.get('gold_answer','')
# also need heldout golds
# load from tydi split
split=loadj(ROOT/'bangla-rag/results/phase4_tydi_split.json')
for it in split.get('heldout',[]) + split.get('test',[]):
    gold_by_item[it['item_id']]=it.get('answer','') or it.get('gold_answer','')

# compute recall per item for arms where we have context
def recall_for(cache_dict, items):
    out={}
    for item in items:
        r=cache_dict.get(item)
        if r is None: continue
        ctx=r.get('context_sent','') or r.get('context','')
        gold=gold_by_item.get(item,'')
        if not gold: continue
        out[item]=1 if (gold.lower() in ctx.lower() or gold in ctx) else 0
    return out

held_items=sorted(set(list(m1_held.keys())+list(m3_held.keys())+list(m4_held.keys())+list(m2_held.keys())+list(dense_held.keys())))
# but this may be empty if M1 not in cache; check
# fall back to using metrics aggregates only (no paired p) if no per-item
fam3_note='heldout per-item recall vectors not fully materialized in cache for all arms; p-values computed where per-item vectors available'
# M3 vs M1
r_m1=recall_for(m1_held, held_items)
r_m3=recall_for(m3_held, held_items)
r_m4=recall_for(m4_held, held_items)
r_m2=recall_for(m2_held, held_items)
r_dense=recall_for(dense_held, held_items)
def paired_recall(r_a,r_b):
    common=sorted(set(r_a.keys())&set(r_b.keys()))
    if len(common)<10: return None
    a=[r_a[i] for i in common]; b=[r_b[i] for i in common]
    return paired_bootstrap(a,b)
fam3={}
for name,rb in [('dense_top5',r_dense),('M2_B512',r_m2),('M3_BGERerank_B512',r_m3),('M4_LLMLingua2_B512',r_m4)]:
    res=paired_recall(r_m1,rb)
    fam3[f'M1_B512_minus_{name}']=res if res else {'n':None,'delta':None,'note':'per-item heldout vector unavailable; see aggregate rates in rerank_llmlingua_metrics.json'}
fam3_pvals={k:v['p_boot'] for k,v in fam3.items() if isinstance(v,dict) and v.get('p_boot') is not None}
fam3_holm=holm(fam3_pvals) if fam3_pvals else {}

# --- Telugu paired M1-dense_top5 ---
# compute from second_language checkpoints
sl_gen=load_jsonl(OUT/'second_language_checkpoints/generations.jsonl')
sl_judge=load_jsonl(OUT/'second_language_checkpoints/judges.jsonl')
sl_j_by_gen={}
for r in sl_judge:
    k=r.get('generation_call_id')
    if k: sl_j_by_gen[str(k)]=r
sl_latest_gen={}
for r in sl_gen:
    if r.get('status')=='ok': sl_latest_gen[(r.get('arm_id'),r.get('item_id'))]=r

def sl_get(arm,item):
    g=sl_latest_gen.get((arm,item))
    if not g: return None
    j=sl_j_by_gen.get(g.get('call_id'))
    if not j or j.get('status')!='ok' or not j.get('judge_parse_ok'): return None
    labels=j.get('labels') or {}
    return labels

ans_ids=telugu['sampling']['answerable_ids']
unans_ids=telugu['sampling']['unanswerable_ids']
# paired M1 - dense_top5 answerable
a=[]; b=[]
for item in ans_ids:
    jm=sl_get('M1_B512',item); jd=sl_get('dense_top5',item)
    if not jm or not jd: continue
    a.append(1 if jm.get('correct')=='yes' else 0)
    b.append(1 if jd.get('correct')=='yes' else 0)
te_ans_paired=paired_bootstrap(a,b)
# unanswerable abstention
a=[]; b=[]
for item in unans_ids:
    jm=sl_get('M1_B512',item); jd=sl_get('dense_top5',item)
    if not jm or not jd: continue
    aa=1 if (jm.get('correct')=='abstained' or jm.get('abstain_appropriate')=='yes') else 0
    bb=1 if (jd.get('correct')=='abstained' or jd.get('abstain_appropriate')=='yes') else 0
    a.append(aa); b.append(bb)
te_unans_paired=paired_bootstrap(a,b)

# --- Fix 2: Qwen dense_top5 cd_0095 ITT vs paired ---
# paired is n=223 from metrics; ITT n=224 counting cd_0095 as failure (strict=0)
qwen_dense_ans_paired = qwen['answerable']['qwen']['dense_top5_C1']
# ITT: add 1 failure
k_paired=qwen_dense_ans_paired['strict']['k']; n_paired=qwen_dense_ans_paired['n']
# ITT assumes cd_0095 would be wrong/failed
k_itt=k_paired  # failure adds 0
n_itt=224
qwen_dense_itt={'n':n_itt,'strict':rate(k_itt,n_itt),'lenient':rate(qwen_dense_ans_paired['lenient']['k'],224),
                'note':'cd_0095 counted as context-overflow failure (strict=0, lenient=0) due to server-side ITPM 413 (requested 8641 > cap 7000).'}

# --- Build master JSON ---
master={
 'generated_at_utc': __import__('datetime').datetime.utcnow().isoformat()+'Z',
 'seed': SEED,
 'resamples': RESAMPLES,
 'fixes':{
  'fix1_two_qwen_models':{
    'observed_qwen_slugs_in_checkpoints': sorted(qwen_models),
    'primary_cross_family_model': {
      'slug': qwen_slug,
      'scope': 'full_test_split_N275',
      'status': '1099/1100 generations+j judgements complete; 1 server-side ITPM overflow exclusion (cd_0095 dense_top5)',
      'designation': 'PRIMARY cross-family model for main manuscript comparisons'
    },
    'legacy_subset_model': {
      'slug': 'qwen/qwen3.8-27b (legacy 100-item subset; same slug observed in logs — see note)',
      'note': 'User instruction referenced qwen/qwen3-32b as primary and qwen/qwen3.8-27b as legacy subset. Actual checkpoint logs show only qwen/qwen3.8-27b was used for both subset and full 275 runs. Master records observed slug; manuscript must not merge with any different-scope subset without confirming slug.',
      'appendix_only': True
    },
    'observed_note': f'Only {sorted(qwen_models)} present in generations.jsonl ok rows. No qwen3-32b slug observed; primary designation follows observed full-split run.'
  },
  'fix2_cd_0095':{
    'item_id':'cd_0095','arm':'dense_top5_C1','category':'answerable',
    'error':'HTTP 413 Request too large for model qwen/qwen3.8-27b ... on input tokens per minute (ITPM): Limit 7000, Requested 8641',
    'server_side':True,'single_request':True,
    'paired_completed_denominator':{'n_answerable':223,'n_total_cells':1099,'note':'Excludes dense_top5_C1|cd_0095 (no generation due to server ITPM cap).'},
    'itt_full_denominator':{'n_answerable':224,'n_total_cells':1100,'cd_0095_treatment':'counted as context-overflow failure (strict=0,lenient=0,abstained=0)'},
    'qwen_dense_top5_answerable':{
      'paired_n223': qwen_dense_ans_paired,
      'itt_n224': qwen_dense_itt
    }
  },
  'fix3_telugu_judge_validity':{
    'flag':'CROSS_LINGUAL_TRANSFER_UNVALIDATED',
    'judge_prompt_sha256':'8b1457fc6f396e158274aa69716a3b28357e35706dd51158c3f58da45b2f2607',
    'judge_prompt_file':'results/final_run/judge_prompt_FROZEN.md',
    'human_validated_on':'Bangla (bn) only, n=80 double-coded audit',
    'telugu_validated':False,
    'manuscript_footnote':'Telugu (te) judge scores were produced with the same frozen judge prompt (SHA 8b1457fc…) human-validated on Bangla (n=80 double-coded audit); no separate Telugu human audit was conducted. Treat as cross-lingual transfer evidence, not human-validated Telugu accuracy.'
  },
  'fix4_telugu_wording_and_ci':{
    'comparison_label':'comparable (NOT parity)',
    'answerable_strict':{
      'M1_B512': telugu['arms']['M1_B512']['answerable']['strict'],
      'dense_top5': telugu['arms']['dense_top5']['answerable']['strict'],
      'delta_M1_minus_dense_pp': round((telugu['arms']['M1_B512']['answerable']['strict']['rate']-telugu['arms']['dense_top5']['answerable']['strict']['rate'])*100,4),
      'paired_bootstrap_M1_minus_dense': te_ans_paired
    },
    'unanswerable_abstention':{
      'M1_B512': telugu['arms']['M1_B512']['unanswerable']['appropriate_abstention'],
      'dense_top5': telugu['arms']['dense_top5']['unanswerable']['appropriate_abstention'],
      'delta_M1_minus_dense_pp': round((telugu['arms']['M1_B512']['unanswerable']['appropriate_abstention']['rate']-telugu['arms']['dense_top5']['unanswerable']['appropriate_abstention']['rate'])*100,4),
      'paired_bootstrap_M1_minus_dense': te_unans_paired
    },
    'token_savings_reporting':'Both corpus ratio-of-means and item-level mean-of-ratios/bootstrap reported; see telugu.savings and bangla context stats.'
  },
  'fix5_baseline_fairness':{
    'M1':{'method':'rank-order recursive evidence packaging (deterministic)','model':'none (tokenizer-only packing)','budget_tokens':512,'budget_tokenizer':'o200k_base','extra_model_overhead_ms':0,'note':'No neural reranker/compressor; context construction is tokenizer counting + string packing.'},
    'M2':{'method':'semantic sentence selection','model':'intfloat/multilingual-e5-small (embedding) for sentence relevance (per experiment design)','budget_tokens':512,'budget_tokenizer':'o200k_base','extra_model_overhead_ms':'not instrumented in this run (embedding/selection stage; see baselines code)','note':'Budget counted in o200k_base tokens.'},
    'M3_BGERerank_B512':{'method':'BGE cross-encoder rerank top-10 then pack to budget','model':'BAAI/bge-reranker-v2-m3','model_version':'transformers='+str('see cache metadata'),'budget_tokens':512,'budget_tokenizer':'o200k_base (final truncation counted in o200k_base)','compression_target':'N/A (rerank+truncate, not LLMLingua compression)','extra_compute':'CrossEncoder predict over 10 passages/query, batch_size=16, max_length=1024','device':'cpu/mps per baseline manifest','per_query_latency_ms':'not logged as ms in rerank run (CPU/MPS; model load dominates; compute overhead > 0 vs M1)'},
    'M4_LLMLingua2_B512':{'method':'LLMLingua-2 token-level compression of top-5 then o200k_base truncation to 512','model':'microsoft/llmlingua-2-xlm-roberta-large-meetingbank','budget_tokens':512,'budget_tokenizer':'o200k_base (final cap/truncation counted in o200k_base)','compression_behavior':'compresses using LLMLingua-2/XLM-R internal tokenizer; target_token mapped from 512 o200k budget proportionally; final output hard-truncated to 512 o200k_base tokens','extra_compute':'PromptCompressor LLMLingua-2 forward pass per over-budget query','device':'cpu/mps per baseline manifest','per_query_latency_ms':'not logged as ms in rerank run (model overhead >> M1)'}
  },
  'fix7_holm_families':{
    'family1':{'m':5,'description':'Primary Bangla answerable strict accuracy contrasts vs M1_B512 (n=224)','contrasts':fam1,'holm_adjusted_p':fam1_holm},
    'family2':{'m':5,'description':'Primary Bangla unanswerable appropriate-abstention contrasts vs M1_B512 (n=51)','contrasts':fam2,'holm_adjusted_p':fam2_holm},
    'family3':{'m':4,'description':'Held-out answer-evidence recall contrasts vs M1_B512 across dense_top5,M2,M3,M4 (n=1390)','contrasts':fam3,'holm_adjusted_p':fam3_holm,'note':fam3_note},
    'family4':{'m':4,'m_effective':3,'description':'Full-275 Qwen (observed slug qwen/qwen3.8-27b) paired contrasts vs M1_B512; dense_top5 reported with both paired n=223 and ITT n=224. RawTrunc not run for Qwen (NA).','contrasts':fam4_rows,'holm_adjusted_p':fam4_holm}
  }
 },
 'sources':{
  'qwen_full_275_metrics':'results/mdpi_revision/qwen_full_275_metrics.json',
  'rerank_llmlingua_metrics':'results/mdpi_revision/rerank_llmlingua_metrics.json',
  'second_language_summary':'results/mdpi_revision/second_language_summary.json',
  'final_revision_analysis':'results/mdpi_revision/final_revision_analysis.json',
  'human_audit_scored':'results/human_review/expanded_double_coded_audit_scored.json'
 },
 'models':{'gemini_generator':gem_slug,'qwen_generator_observed':qwen_slug,'judge':'gemini-2.5-flash-lite (frozen prompt SHA 8b1457fc...)'},
 'telugu_paired':{'answerable_strict_M1_minus_dense_top5':te_ans_paired,'unanswerable_abstention_M1_minus_dense_top5':te_unans_paired},
 'audit_summary':{
   'n_rows':audit['n_rows'],'n_complete':audit['n_complete'],'n_pending':audit['n_pending'],
   'pending_audit_ids':audit['pending_audit_ids'],
   'adjudication_rule':'Consensus = agreed label when coders match; disagreements adjudicated by third/manual resolution recorded in adjudication_rows (3 rows).',
   'adjudication_n':audit['n_adjudication'],'adjudication_rows':audit['adjudication_rows'],
   'blind_protocol':'Both coders blind to arm, generator model, and LLM judge outputs (per audit protocol/key design).',
   'inter_annotator_agreement':audit['inter_annotator_agreement'],
   'judge_vs_consensus':audit['judge_vs_consensus'],
   'unsupported_detection':audit['unsupported_detection']
 }
}
writej(OUT/'manuscript_numbers_master.json', master)
print('master written')
print('Family1 holm', fam1_holm)
print('Family2 holm', fam2_holm)
print('Family4 holm', fam4_holm)
print('Telugu paired ans', te_ans_paired)
print('Telugu paired unans', te_unans_paired)
