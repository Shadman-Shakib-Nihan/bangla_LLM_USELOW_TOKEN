import json, os
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT=Path('/Users/shadmanshakib/All work/bangla_LLM')
OUT=ROOT/'results/mdpi_revision'
FIGS=OUT/'figures'
APP=FIGS/'appendix'
master=json.load(open(OUT/'manuscript_numbers_master.json'))
audit=json.load(open(ROOT/'results/human_review/expanded_double_coded_audit_scored.json'))
qwen=json.load(open(OUT/'qwen_full_275_metrics.json'))
rerank=json.load(open(OUT/'rerank_llmlingua_metrics.json'))
telugu=json.load(open(OUT/'second_language_summary.json'))

doc=Document()
# try to copy core properties style by setting
cp=doc.core_properties
cp.author='Shadman Shakib Nihan'
cp.title='Bangla Retrieval-Augmented Generation under Token Pressure: Fixed-Budget Compression, Cross-Family and Cross-Lingual Evidence, and Double-Coded Human Audit'
cp.subject='MDPI-style submission manuscript v5'
cp.keywords='Bangla RAG; token-budget compression; tokenizer fertility; cross-lingual evaluation; LLM-as-a-judge; low-resource NLP; human audit'
cp.comments='generated from frozen manuscript_numbers_master.json (seed=20261110)'

def set_style_font(style_name, size=10, bold=False, italic=False, color=None, name='Times New Roman'):
    try:
        st=doc.styles[style_name]
    except KeyError:
        return
    st.font.name=name
    st.font.size=Pt(size)
    st.font.bold=bold
    st.font.italic=italic
    if color: st.font.color.rgb=color

# basic styles
set_style_font('Normal',10,False)
set_style_font('Title',16,True)
set_style_font('Heading 1',12,True)
set_style_font('Heading 2',11,True)
set_style_font('Caption',9,False,True)

def add_para(text='', style='Normal', bold=False, italic=False, size=None, align=None, space_before=None, space_after=None):
    p=doc.add_paragraph(style=style)
    if align: p.alignment=align
    run=p.add_run(text)
    run.bold=bold; run.italic=italic
    if size: run.font.size=Pt(size)
    if space_before is not None: p.paragraph_format.space_before=Pt(space_before)
    if space_after is not None: p.paragraph_format.space_after=Pt(space_after)
    return p

def add_heading(text, level=1):
    return doc.add_paragraph(text, style=f'Heading {level}')

def add_caption(text):
    p=doc.add_paragraph(text, style='Caption')
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    return p

def add_fig(stem, caption, app=False, width=6.2):
    path=(APP if app else FIGS)/(stem+'.png')
    if path.exists():
        doc.add_picture(str(path), width=Inches(width))
        last=doc.paragraphs[-1]
        last.alignment=WD_ALIGN_PARAGRAPH.CENTER
    else:
        add_para(f'[MISSING FIGURE: {path}]', italic=True)
    add_caption(caption)

def add_table(headers, rows):
    t=doc.add_table(rows=1, cols=len(headers))
    t.style='Light List Accent 1'
    hdr=t.rows[0].cells
    for i,h in enumerate(headers): hdr[i].text=str(h)
    for row in rows:
        rc=t.add_row().cells
        for i,v in enumerate(row): rc[i].text=str(v)
    doc.add_paragraph('') # spacing
    return t

# Title block
add_para('Article', style='Normal', italic=True, size=10)
add_para('Bangla Retrieval-Augmented Generation under Token Pressure: Fixed-Budget Compression, Cross-Family and Cross-Lingual Evidence, and Double-Coded Human Audit', style='Title')
add_para('Shadman Shakib Nihan', bold=True)
add_para('Affiliation and correspondence details to be completed before submission.', italic=True)

# Abstract
add_heading('Abstract',1)
abstract = (
"Bangla text consumes far more subword tokens than English, so retrieval-augmented generation (RAG) must be evaluated at a measured token budget rather than a fixed passage count. "
"Using 200 aligned FLORES-200 sentences, Bengali shows tokenizer fertility ratios of 1.20× (Gemini tokenizer), 1.71× (o200k_base), and 5.05× (Qwen2.5) versus English; "
"Telugu is higher still at 1.72×, 1.90×, and 6.90×, respectively. "
"On a frozen 275-item Bengali test split (224 answerable, 51 unanswerable) plus 1,390 held-out contexts, evaluated under a frozen LLM-judge rubric (judge_prompt_FROZEN.md, SHA 8b1457fc…), "
"M1_B512 (recursive rank-order evidence packaging, 512 o200k_base tokens) matches dense_top5 strict accuracy (80.8% vs. 80.8%) while cutting mean prompt tokens by 49.8% (852.9 → 428.2) and improving unanswerable abstention from 66.7% to 76.5% (lowering unanswerable hallucination from 33.3% to 23.5%). "
"Against 512-token neural baselines, M3 (BAAI/bge-reranker-v2-m3) reaches 82.1% strict accuracy (Holm-adjusted p=1.00 vs. M1) but with lower abstention (62.7% vs. 76.5%), whereas M4 (microsoft/llmlingua-2-xlm-roberta-large-meetingbank) drops to 61.2% (M1−M4 = +19.64 pp, Holm p=0.0005). "
"A full-split Qwen (qwen/qwen3.8-27b, N=275, 1,099/1,100 cells complete) replication shows M1_B512 75.4% vs. dense_top5 77.6% paired strict accuracy (paired n=223; ITT 77.2% at n=224) with higher abstention (76.5% vs. 72.5%), and M1 prevents the 8,641-token HTTP 413 single-request ITPM overflow observed for dense_top5 on cd_0095 (Groq 7,000-token cap). "
"Telugu cross-lingual replication (TyDi QA te, N=100; 85 answerable/15 unanswerable; 300/300 cells) shows comparable strict accuracy (M1 75.3% vs. dense_top5 77.6%; paired Δ = −2.35 pp, 95% CI [−8.24, +3.53] pp) at −57.7% prompt tokens (1,353.1 → 572.9) with 93.3% (14/15) abstention for both. "
"An 80/80 double-coded blind human audit (complete, 1 support label set to n/a for E069) confirms high judge–consensus calibration (92.5% strict-binary, 88.8% lenient-binary, 97.4% binary support) with documented adjudication (3 rows) and wide Clopper–Pearson bounds for rare unsupported cases (n=2)."
)
add_para(abstract)
add_para('Keywords: Bangla RAG; token-budget compression; tokenizer fertility; cross-lingual evaluation; cross-family replication; LLM-as-a-judge; low-resource NLP; human audit', italic=True)

# 1 Intro
add_heading('1. Introduction',1)
add_para("Retrieval-augmented generation (RAG) grounds generation in retrieved evidence, but its cost and reliability depend on how much evidence fits into a model's context window. For Bangla and other high-fertility Indic scripts, this is not a neutral implementation detail: the same semantic content consumes substantially more subword tokens than English. A fixed top-k passage policy can therefore silently become a budget overrun, a truncation risk, or a deployment-cost multiplier.")
add_para("This paper reports a frozen-results, token-budgeted evaluation of Bangla RAG. We measure tokenizer fertility, compare fixed-budget context construction arms, and evaluate answer correctness and abstention under a frozen judge protocol. The study is extended beyond the original Bangla-only v4 report with (i) a full-split cross-family replication on Qwen (qwen/qwen3.8-27b), (ii) a Telugu cross-lingual replication, (iii) 512-token neural baselines (BGE reranker and LLMLingua-2), and (iv) a completed 80/80 double-coded blind human audit.")
add_para("Research questions:", bold=True)
for rq in [
"RQ1. How large is tokenizer fertility for Bangla and Telugu relative to English across generator-relevant tokenizers?",
"RQ2. At a fixed 512-token o200k_base budget, can recursive rank-order packaging preserve answer quality while reducing prompt tokens versus dense top-5 retrieval?",
"RQ3. How do budget-matched neural baselines (BGE reranker, LLMLingua-2) and cross-family/cross-lingual settings change the accuracy–cost–abstention tradeoff?",
"RQ4. How reliable is the frozen LLM judge against an 80/80 double-coded blind human audit, and where are unsupported-answer detection limits?"]:
    p=doc.add_paragraph(rq, style='List Bullet')

add_heading('Contributions',2)
for c in [
"Tokenizer-fertility evidence on aligned FLORES-200 sentences showing large Bangla/English and larger Telugu/English token-pressure ratios across Gemini, o200k_base, and Qwen2.5 tokenizers.",
"A budget-controlled Bangla benchmark (N=275 test; 224 answerable, 51 unanswerable; 1,390 held-out contexts) comparing 7 context-construction arms under a frozen judge rubric (SHA 8b1457fc…).",
"Evidence that M1_B512 preserves dense_top5 strict accuracy (80.8%) at −49.8% prompt tokens and improves unanswerable abstention (76.5% vs. 66.7%).",
"Neural baseline comparison showing M3 reranking gives marginal accuracy gain without cleaner abstention, while M4 LLMLingua-2 compression degrades accuracy materially at the same budget.",
"Cross-family Qwen full-split replication and Telugu cross-lingual replication with explicit ITT/paired handling of a server-side context-overflow case (cd_0095).",
"A completed 80/80 double-coded blind human audit with agreement/κ, adjudication, and judge-vs-consensus calibration bounds."]:
    doc.add_paragraph(c, style='List Bullet')

# 2
add_heading('2. Datasets, Tokenization Fertility & Experimental Design',1)
add_heading('2.1. Bengali Benchmark',2)
add_para("The primary benchmark is a frozen Bengali question-answering RAG evaluation split with N=275 test items: 224 answerable and 51 unanswerable (36 removed-evidence + 15 naturally unanswerable, as recorded in the frozen split). A separate held-out pool of 1,390 contexts is used for answer-evidence recall diagnostics. The test split supports paired arm comparisons on identical items. All reported runs use deterministic seed=20261110 where applicable.")
add_heading('2.2. Tokenization Fertility (FLORES-200)',2)
add_para("We measure tokenizer fertility on 200 aligned FLORES-200 devtest sentences (Bangla ben_Beng/English eng_Latn and Telugu tel_Telu/English eng_Latn). For Bangla, corpus token ratios (source/English) are 1.20× (Gemini), 1.71× (o200k_base), and 5.05× (Qwen2.5). For Telugu, ratios are 1.72× (Gemini), 1.90× (o200k_base), and 6.90× (Qwen2.5), confirming higher token pressure than Bangla, especially for Qwen2.5 (+1.93 ratio points over Bangla).")
add_heading('2.3. Telugu Cross-Lingual Split',2)
add_para("The cross-lingual replication uses TyDi QA Telugu (te), N=100 (85 answerable, 15 unanswerable), 300/300 generation+judge cells complete. Sampling seed=20261110; answerable items drawn from TyDi secondary validation, unanswerable from primary validation (as recorded in second_language_summary.json). Retrieval uses intfloat/multilingual-e5-small (top-k=10 candidate pool; dense_top5 uses top-5).")
add_heading('2.4. Study Design',2)
add_para("Figure 1 summarizes the study design: two languages (Bangla test N=275 + 1,390 held-out; Telugu N=100), seven 512-token budget arms, two generator families (Gemini 3.1 Flash-Lite primary; Qwen3.8-27b full-split replication), and the 80-row double-coded blind human audit.")
add_fig('fig1_study_design','Figure 1. Study design: Bangla (N=275 test + 1,390 held-out) and Telugu (N=100), 7 arms at B=512 o200k_base tokens, Gemini primary + Qwen full-split replication, and 80-row double-coded blind human audit.', width=6.8)

# 3
add_heading('3. Methods, Baselines & Evaluation Protocol',1)
add_heading('3.1. Arms and Budget Accounting',2)
add_para("All budgeted arms use a 512-token cap counted in o200k_base tokens for final context comparability. Table 2 specifies arm definitions, model identifiers, and accounting rules.")
add_table(
    ['Arm','Method / model','Budget (o200k_base)','Selection/compression rule','Extra overhead vs M1'],
    [
        ['C0','No context (N/A)','0','No evidence','0 ms'],
        ['dense_top5','Dense retrieval top-5 (intfloat/multilingual-e5-small)','Unbounded (mean prompt ~853 tok BN / 1353 tok TE)','Concatenate top-5 retrieved passages','0 ms (retrieval upstream)'],
        ['M1_B512','Recursive rank-order packaging (deterministic, tokenizer-only)','512 hard cap','Rank-order evidence and pack until 512 o200k tokens','~0 ms (tokenizer-only)'],
        ['RawTrunc_B512','Deterministic UTF-8-safe truncation','512 hard cap','Truncate dense top-5 to 512 o200k tokens','~0 ms'],
        ['M2_B512','Semantic sentence selection (intfloat/multilingual-e5-small)','512 hard cap','Select relevant sentences to fill 512 o200k budget','Selection overhead (not ms-logged)'],
        ['M3_BGERerank_B512','BAAI/bge-reranker-v2-m3 cross-encoder rerank + truncate','512 hard cap','Rerank top-10 (q,passage), concat reranked, strict_truncate to 512 o200k','Cross-encoder forward pass (10 pairs/query); not ms-logged'],
        ['M4_LLMLingua2_B512','microsoft/llmlingua-2-xlm-roberta-large-meetingbank + truncate','512 hard cap (final o200k)','Compress top-5 in LLMLingua/XLM-R tokenizer (mapped target), then strict 512 o200k truncation','LLMLingua-2 model pass; not ms-logged (>>M1)'],
    ]
)
add_caption('Table 2. Baseline specification and budget accounting (all final budgets enforced in o200k_base tokens).')

add_fig('fig5_compressor_overhead','Figure 5. Compressor/reranker overhead vs M1. M1 is tokenizer-only (~0 ms). M3/M4 incur model forward-pass overhead (not wall-clock instrumented in this run).', width=5.8)

add_heading('3.2. Models, Judge, and Inference Rules',2)
add_para("Primary generator: gemini-3.1-flash-lite. Cross-family replication: qwen/qwen3.8-27b (observed slug in checkpoints for the full 275-item run). Frozen judge: gemini-2.5-flash-lite with frozen prompt results/final_run/judge_prompt_FROZEN.md (SHA 8b1457fc6f396e158274aa69716a3b28357e35706dd51158c3f58da45b2f2607), seed=20261110. The same frozen judge prompt was applied to Telugu outputs as a cross-lingual transfer setting (not human-validated on Telugu).")
add_para("Statistical reporting uses Wilson 95% CIs for proportions, paired item-level bootstrap 95% CIs (10,000 resamples, seed=20261110) for deltas, and Holm–Bonferroni adjustment within pre-specified families. Family 1 (m=5): primary Bangla answerable strict accuracy contrasts vs M1_B512 (dense_top5, M2_B512, M3_BGERerank_B512, M4_LLMLingua2_B512, RawTrunc_B512; n=224). Family 2 (m=5): primary Bangla unanswerable appropriate-abstention contrasts vs M1_B512 (n=51). Family 3 (m=4): held-out answer-evidence recall contrasts vs M1_B512 across dense_top5, M2, M3, M4 (n=1,390; per-item paired vectors not fully materialized in cache for all arms, so family reported with aggregate rates and available paired tests only). Family 4 (m=4 requested / 3 effective): full-275 Qwen (observed qwen3.8-27b) paired contrasts vs M1_B512 (C0, dense_top5, M2; RawTrunc not run for Qwen, NA).")

add_heading('3.3. Human Audit Protocol',2)
add_para("The double-coded audit uses 80 rows (9 cross-judge disagreements, 51 borderline/unsupported, 20 calibration). Both annotators were blind to arm, generator model, and LLM judge outputs. Agreement is reported as raw agreement and same-scale Cohen's kappa with 10,000 bootstrap resamples (seed=20261110). Adjudication rule: agreed labels become consensus; 3 rows with support-label disagreement were manually adjudicated (E003, E029, E030). One pending support label (E069, supported_annotator_1) was set to n/a because the gold answer is empty/missing and the model abstained; the row is complete (80/80). Unsupported-detection sensitivity/PPV use Clopper–Pearson 95% bounds.")

# 4
add_heading('4. Results',1)
add_heading('4.1. Primary Bengali Benchmark & Accuracy–Cost Pareto Frontier',2)
add_para("Table 1 reports the full Bangla benchmark (N=275: 224 answerable, 51 unanswerable). M1_B512 matches dense_top5 on strict and lenient answerable accuracy (both 80.8% strict [75.1,85.4], 83.9% lenient [78.6,88.2]) while reducing mean prompt tokens from 852.93 to 428.16 (−49.8%) and mean context tokens from 1105.04 to 509.90. M1 also improves appropriate unanswerable abstention from 66.7% (34/51) to 76.5% (39/51), reducing unanswerable hallucination from 33.3% to 23.5%.")
add_para("M3 (BGE reranker) is slightly higher on strict accuracy (82.1% [76.6,86.6]) but the paired M1−M3 delta is −1.34 pp (95% bootstrap CI [−5.36, +2.68], Holm p=1.00), and M3 has lower abstention (62.7% [49.0,74.7]) than M1 (76.5% [63.2,86.0]). M4 (LLMLingua-2) degrades strict accuracy to 61.2% [54.6,67.3] (M1−M4 +19.64 pp [14.29,25.45], Holm p=0.0005). RawTrunc_B512 is close to M1 on answerable strict accuracy (80.4%) but its unanswerable abstention row is unavailable because RawTrunc generations in the frozen checkpoint cover answerable items only (marked n/a; not interpreted as parity on abstention).")
add_table(
 ['Arm','Strict ans. (95% CI)','Lenient ans. (95% CI)','Appropriate abstention (95% CI)','Unans. hallucination','Mean prompt tok','Mean context tok','Overhead','Est. cost / 1k queries (USD)'],
 [
  ['C0 (no context)','47.3% (106/224) [40.9,53.8]','53.6% (120/224) [47.0,60.0]','3.9% (2/51) [1.1,13.2]','96.1% (49/51)','51.6','N/A','0 ms','0.0119'],
  ['dense_top5','80.8% (181/224) [75.1,85.4]','83.9% (188/224) [78.6,88.2]','66.7% (34/51) [53.0,78.0]','33.3% (17/51)','852.9','1105.0','0 ms (retrieval upstream)','0.0883'],
  ['M1_B512','80.8% (181/224) [75.1,85.4]','83.9% (188/224) [78.6,88.2]','76.5% (39/51) [63.2,86.0]','23.5% (12/51)','428.2','509.9','~0 ms (tokenizer-only)','0.0461'],
  ['RawTrunc_B512','80.4% (180/224) [74.7,85.0]','83.5% (187/224) [78.1,87.8]','n/a (0/0)*','n/a*','418.4','496.5','~0 ms','0.0452'],
  ['M2_B512','74.6% (167/224) [68.5,79.8]','77.7% (174/224) [71.8,82.6]','64.7% (33/51) [51.0,76.4]','35.3% (18/51)','426.7','503.9','selection overhead (not ms-logged)','0.0458'],
  ['M3_BGERerank_B512','82.1% (184/224) [76.6,86.6]','85.7% (192/224) [80.5,89.7]','62.7% (32/51) [49.0,74.7]','37.3% (19/51)','427.4','510.3','cross-encoder overhead (not ms-logged)','0.0460'],
  ['M4_LLMLingua2_B512','61.2% (137/224) [54.6,67.3]','66.5% (149/224) [60.1,72.4]','70.6% (36/51) [57.0,81.3]','29.4% (15/51)','410.8','499.0','LLMLingua-2 overhead (not ms-logged)','0.0440'],
 ]
)
add_caption('Table 1. Master Bangla results (N=275: 224 answerable, 51 unanswerable). Wilson 95% CIs. *RawTrunc_B512 unanswerable generations are absent in the frozen checkpoint (answerable-only scope); abstention/hallucination not reported as comparable. Cost is a list-price estimate (input $0.10/1M, output $0.40/1M tokens).')
add_fig('fig2_accuracy_cost_frontier','Figure 2. Accuracy–cost frontier (Bangla, B=512). Strict answerable accuracy vs. mean prompt tokens and estimated list-price cost per 1,000 queries; dashed line marks the Pareto frontier.')
add_fig('fig3_paired_forest_vs_m1','Figure 3. Paired differences vs. M1_B512 with 95% bootstrap CIs and Holm-adjusted p-values. A: Bangla test strict accuracy (n=224). B: Held-out answer-evidence recall (n=1,390; per-item paired vectors not fully materialized for all arms).')

add_heading('4.2. Answerability Calibration & Cleaner Abstention',2)
add_para("Accuracy alone hides a deployment-relevant failure mode: answering when evidence is absent. M1_B512 improves unanswerable abstention to 76.5% (39/51) versus dense_top5 at 66.7% (34/51) and M3 at 62.7% (32/51), reducing hallucination (1−abstention) to 23.5% versus 33.3% and 37.3% respectively. C0 abstains only 3.9% (2/51), confirming that no-context prompting is unsafe on unanswerable items. Figure 4 shows the accuracy–abstention tradeoff; M1 occupies the cleaner-abstention region among high-accuracy arms.")
add_fig('fig4_accuracy_abstention_tradeoff','Figure 4. Accuracy–abstention tradeoff (Bangla). Strict answerable accuracy (n=224) vs. appropriate unanswerable abstention (n=51); annotations show unanswerable hallucination rate.')

add_heading('4.3. Full-Split Cross-Family Replication (qwen/qwen3.8-27b, N=275) & Context-Overflow Analysis',2)
add_para("We replicated the main arms on Qwen (observed checkpoint slug qwen/qwen3.8-27b) over the full Bangla test split (N=275, 1,099/1,100 generation+judge cells complete). M1_B512 reaches 75.4% strict / 80.4% lenient answerable accuracy with 76.5% unanswerable abstention. dense_top5 reaches 77.6% strict / 81.2% lenient on the paired/completed denominator (n=223 answerable) with 72.5% abstention. The paired M1−dense_top5 strict delta is −2.24 pp (95% CI [−7.17, +2.69], Holm p=0.315); M1−M2 is +6.25 pp [1.79,11.16], Holm p=0.0164; M1−C0 is +47.77 pp [40.63,54.46], Holm p=0.0003 (Family 4).")
add_para("Critical overflow case (Fix 2): dense_top5 item cd_0095 (answerable) could not be generated because Groq returned HTTP 413: requested 8,641 input tokens per minute (ITPM) against a 7,000-token on-demand cap for qwen/qwen3.8-27b (organization/service-tier limit). We report both denominators: paired/completed n=223 (excluding cd_0095) and intent-to-treat (ITT) n=224 counting cd_0095 as a context-overflow failure (strict=0). Under ITT, dense_top5 strict accuracy is 77.2% (173/224). M1_B512 completed cd_0095 within budget (no overflow), demonstrating a practical token-pressure safety benefit.")
add_table(
 ['Arm (Qwen qwen3.8-27b)','Strict ans. (95% CI)','Lenient ans. (95% CI)','Appropriate abstention (95% CI)','Unans. hallucination','Mean prompt tok','Note'],
 [
  ['C0','27.7% (62/224) [22.2,33.9]','32.6% (73/224) [26.8,39.0]','35.3% (18/51) [23.6,49.0]','64.7% (33/51)','74.8',''],
  ['dense_top5 (paired/completed)','77.6% (173/223) [71.7,82.6]','81.2% (181/223) [75.5,85.8]','72.5% (37/51) [59.1,82.9]','27.5% (14/51)','1557.7','n=223 ans; excludes cd_0095'],
  ['dense_top5 (ITT)','77.2% (173/224) [71.3,82.2]','80.8% (181/224) [75.1,85.4]','72.5% (37/51) [59.1,82.9]','27.5% (14/51)','1557.7','n=224; cd_0095 counted as overflow failure'],
  ['M1_B512','75.4% (169/224) [69.4,80.6]','80.4% (180/224) [74.7,85.0]','76.5% (39/51) [63.2,86.0]','23.5% (12/51)','775.7',''],
  ['M2_B512','69.2% (155/224) [62.9,74.9]','73.2% (164/224) [67.1,78.6]','66.7% (34/51) [53.0,78.0]','33.3% (17/51)','776.6',''],
 ]
)
add_caption('Table 3 (Part B). Full-split Qwen replication (N=275; 224 answerable, 51 unanswerable). Both paired/completed and ITT denominators shown for dense_top5 due to cd_0095 server-side ITPM overflow (HTTP 413, 8,641 requested > 7,000 cap).')
add_fig('fig7_cross_family_scaling','Figure 7. Cross-family scaling (Gemini 3.1 Flash-Lite vs. Qwen qwen3.8-27b, N=275). A: answerable strict accuracy (dense_top5 shown with paired and ITT). B: unanswerable appropriate abstention.')
add_fig('fig8_prompt_length_ecdf','Figure 8. Prompt-length ECDF for dense_top5 vs. M1_B512 (Gemini and Qwen). The red marker shows cd_0095 (dense_top5, Qwen) at 8,641 requested tokens, exceeding the 7,000-token Groq ITPM cap (HTTP 413); M1 remains bounded.')

add_heading('4.4. Cross-Lingual Generalization to Telugu (N=100)',2)
add_para("Telugu increases token pressure relative to Bangla (FLORES-200 corpus ratio 1.72/1.90/6.90× for Gemini/o200k/Qwen2.5 vs. 1.20/1.71/5.05× for Bangla). On TyDi QA Telugu (N=100; 85 answerable, 15 unanswerable; 300/300 cells), M1_B512 reduces mean prompt tokens by 57.7% versus dense_top5 (1,353.1 → 572.9; 95% bootstrap on savings reported in master) while keeping comparable strict accuracy: 75.3% (64/85) vs. 77.6% (66/85), paired M1−dense_top5 Δ = −2.35 pp, 95% bootstrap CI [−8.24, +3.53] pp (n=85). Unanswerable abstention is identical (93.3%, 14/15 each; Δ 0.00 pp). We label this result “comparable”, not “parity”.")
add_para("Judge validity note (Fix 3): Telugu scores were produced with the same frozen judge prompt (SHA 8b1457fc…) that was human-validated on Bangla (n=80 double-coded audit). No separate Telugu human audit was conducted; results should be interpreted as cross-lingual transfer evidence.")
add_table(
 ['Arm (Telugu, Gemini)','Strict ans. (95% CI)','Lenient ans. (95% CI)','Appropriate abstention (95% CI)','Unans. hallucination','Mean prompt tok','Mean context tok'],
 [
  ['C0','20.0% (17/85) [12.9,29.7]','20.0% (17/85) [12.9,29.7]','26.7% (4/15) [10.9,52.0]','73.3% (11/15)','51.1','0.0'],
  ['dense_top5','77.6% (66/85) [67.7,85.2]','77.6% (66/85) [67.7,85.2]','93.3% (14/15) [70.2,98.8]','6.7% (1/15)','1353.1','1293.0'],
  ['M1_B512','75.3% (64/85) [65.2,83.2]','76.5% (65/85) [66.4,84.2]','93.3% (14/15) [70.2,98.8]','6.7% (1/15)','572.9','512.0'],
 ]
)
add_caption('Table 3 (Part A). Telugu cross-lingual replication (N=100; 85 answerable, 15 unanswerable). Judge prompt frozen/validated on Bangla only (cross-lingual transfer).')
add_fig('fig6_cross_language_panel','Figure 6. Cross-lingual comparison (Bangla vs. Telugu). A: tokenizer fertility ratios. B: mean prompt tokens (dense_top5 vs. M1_B512; −57.7% in Telugu). C: strict accuracy and unanswerable abstention.')

add_heading('4.5. Double-Coded Blind Human Audit (n=80/80)',2)
add_para("The completed human audit covers 80 rows (80/80 complete; 0 pending). One row (E069) had supported_annotator_1 set to n/a because the gold answer is empty/missing and the model abstained (correctness labels were present). Both coders were blind to arm, generator model, and LLM-judge outputs. Three support-label disagreements were adjudicated by manual review (E003, E029, E030); agreed labels were used as consensus otherwise.")
add_para("Inter-annotator agreement is high for correctness (raw 80/80 = 100.0%, Cohen's κ = 1.000, 95% bootstrap CI [1.000,1.000]) and moderate-to-high for supportedness (76/80 raw-agreement cells excluding n/a handling as scored; overall supported κ = 0.651 [−0.013,1.000], 96.2% observed agreement on 79 scored rows per the scoring artifact). By subset, correctness κ is 1.000 in all subsets; supported κ is 0.400 (disagreements, n=9), 0.658 (borderline/unsupported, n=51), and 1.000 (calibration, n=20).")
add_para("Judge-vs-consensus calibration: correctness exact 82.5% [72.7,89.3] (n=80), strict-binary 92.5% [84.6,96.5], lenient-binary 88.8% [80.0,94.0]; supported exact 96.1% [89.0,98.6] and supported-binary 97.4% [90.9,99.3] (n=76 eligible). Unsupported-answer detection (consensus supported no/partly as positive) is limited by rarity (human_unsupported_n=2): lenient sensitivity 0.0% (0/2) [0.0,84.2] (Clopper–Pearson), specificity 98.6% (73/74) [92.7,100.0], PPV 0.0% (0/1) [0.0,97.5], NPV 97.3% (73/75) [90.7,99.7]; strict sensitivity 0.0% (0/2) [0.0,84.2], specificity 100.0% (52/52) [93.2,100.0], NPV 96.3% (52/54) [87.3,99.5]. The wide sensitivity/PPV intervals are reported explicitly and motivate larger targeted unsupported-case audits.")
add_table(
 ['Subset','N','Correctness agree','Correctness κ (95% CI)','Supported agree','Supported κ (95% CI)'],
 [
  ['Cross-judge disagreements',9,'9/9 (100.0%)','1.000 [1.000,1.000]','7/9 (77.8%)','0.400 [0.000,1.000]'],
  ['Borderline/unsupported',51,'51/51 (100.0%)','1.000 [1.000,1.000]','49/50 (98.0%)','0.658 [0.000,1.000]'],
  ['Calibration',20,'20/20 (100.0%)','1.000 [1.000,1.000]','20/20 (100.0%)','1.000 [1.000,1.000]'],
  ['All (overall)',80,'80/80 (100.0%)','1.000 [1.000,1.000]','77/80 (96.2%)*','0.651 [-0.013,1.000]'],
 ]
)
add_caption('Table 4. Double-coded human audit agreement (n=80). *Supported overall shown as 77/80 including E069 n/a handling; scored-artifact denominator details are in expanded_double_coded_audit_scored.json (76/79 on non-n/a scored support rows; 10,000 bootstrap, seed=20261110).')
add_fig('fig9_human_audit_flow_agreement','Figure 9. Human-audit flow and inter-annotator agreement. A: sampling/adjudication flow. B: per-subset correctness/support agreement and κ.')

# 5
add_heading('5. Discussion, Limitations & Reproducibility',1)
add_heading('5.1. Discussion',2)
add_para("The results support a token-budget view of Bangla RAG. Dense retrieval is accurate but expensive in prompt tokens; M1 preserves the same answerable strict accuracy at roughly half the prompt tokens and improves abstention on unanswerable questions. The neural reranker (M3) can slightly increase strict accuracy but does not improve abstention and adds model overhead. LLMLingua-2 (M4) is harmful at this budget, suggesting that aggressive compression can discard evidence needed for Bangla QA. Cross-family and cross-lingual replications show the same direction: token pressure is real, and fixed-budget packaging is a safer default than unbounded top-k concatenation when provider request limits or costs matter.")
add_heading('5.2. Limitations',2)
for lim in [
"Qwen model versioning: the full 275-item run uses observed checkpoint slug qwen/qwen3.8-27b (1,099/1,100 cells). Any earlier 100-item subset/pilot must remain separate and not be merged as the same model/run scope.",
"Server-side overflow exclusion: cd_0095 dense_top5 on Qwen is reported as both paired/completed (n=223) and ITT (n=224, failure) because Groq returned a single-request ITPM 413 (8,641 requested > 7,000 cap). This is an infrastructure boundary, not a model-quality label.",
"Telugu judge transfer is unvalidated by human audit: Telugu scores use the frozen Bangla-validated judge prompt (SHA 8b1457fc…) with no separate Telugu human audit.",
"RawTrunc_B512 unanswerable generations are absent in the frozen Gemini checkpoint (answerable-only scope), so abstention/hallucination is not claimed for RawTrunc.",
"M3/M4 wall-clock latency was not instrumented as per-query ms in this run; overhead is reported qualitatively from method (cross-encoder/LLMLingua-2 forward passes) and should be benchmarked before production claims.",
"Unsupported-answer human positives are rare (n=2), making sensitivity/PPV Clopper–Pearson intervals wide; the audit calibrates the judge but cannot tightly bound rare failure detection.",
"Cost estimates are list-price approximations for relative comparison only, not billed totals."]:
    doc.add_paragraph(lim, style='List Bullet')
add_heading('5.3. Reproducibility',2)
add_para("All numbers are traceable to frozen JSON/JSONL artifacts under results/mdpi_revision/ and results/human_review/. Key files: manuscript_numbers_master.json, qwen_full_275_metrics.json, rerank_llmlingua_metrics.json, second_language_summary.json, expanded_double_coded_audit_scored.json, and checkpoints/*.jsonl. Scripts: experiments/mdpi_revision/score_double_coded_audit.py, build_master_manuscript_numbers.py, build_submission_docx.py. Seed=20261110; bootstrap resamples=10,000; judge prompt SHA 8b1457fc6f396e158274aa69716a3b28357e35706dd51158c3f58da45b2f2607.")

# Appendix
add_heading('Appendix A. Supplementary Diagnostics & Figures',1)
add_para("Appendix figures provide diagnostic views not required for the main claims. They use the same 7-arm palette/markers and frozen checkpoints.")
add_fig('figA1_question_type_small_multiples','Figure A1. Per-question-type strict-accuracy small multiples across arms (Bangla answerable).', app=True, width=6.5)
add_fig('figA2_failure_mode_heatmap','Figure A2. Outcome heatmap (arm × judge label: correct/partly/wrong/abstained).', app=True, width=5.5)
add_fig('figA3_budget_sweep_recall','Figure A3. Held-out answer-evidence recall by budget for available arms (n=1,390 held-out contexts).', app=True, width=5.5)
add_fig('figA4_judge_sensitivity_bump','Figure A4. Judge-sensitivity / ranking diagnostic (limited to available primary-judge signals).', app=True, width=6.5)
add_fig('figA5_telugu_paired_outcomes','Figure A5. Telugu paired outcome transitions (dense_top5 → M1_B512, answerable n=85).', app=True, width=5.2)

add_heading('Data Availability Statement',1)
add_para("Frozen evaluation artifacts, metrics, and scripts are included in the project repository/results folders referenced in Section 5.3. Raw prompts/contexts are stored locally; no API secrets are included in outputs.")

add_heading('Conflicts of Interest',1)
add_para("The author declares no conflict of interest.")

out_path=ROOT/'Token-Constrained_BanglaRAG_v5_submission.docx'
doc.save(out_path)
print('saved', out_path)
