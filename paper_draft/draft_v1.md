# Bangla Retrieval-Augmented Generation under Token Pressure: Fixed-Budget Compression, Failure Concentration, and Judge Sensitivity

*Working draft v1 — written from frozen results*

## Abstract

Bangla text consumes more tokens than English under common tokenizers, raising the cost of retrieval-augmented generation (RAG). We quantify this tokenizer gap and test whether fixed-budget extractive compression preserves answer quality in a frozen Bangla RAG benchmark. The corpus contains 418 items (251 human-reviewed; 20/123/275 pilot/dev/test), with 224 answerable and 51 unanswerable test items. Per-sentence Bangla/English token ratios were 1.212 (Gemini), 1.725 (o200k), and 5.130 (Qwen2.5). At a 512-token budget, M1 matched dense top-5 strict accuracy (80.8% [75.4, 85.7] vs 80.8% [75.4, 85.7]; difference 0.0 pp [-3.1, 3.1]) while reducing mean prompt tokens from 855.8 to 427.5 (50.0% [47.1, 52.9]). M1 exceeded M2 by 6.2 pp [1.3, 11.6] on the test split, but this difference did not replicate on a larger held-out retrieval evaluation (-0.29 pp [-2.66, 2.09]). M1 abstained on 15/15 hand-written unanswerables, yet removal-based abstention was 66.7% [50.0, 80.6], and 23.3% [11.8, 40.9] of “clean” removal items leaked. The judge detected only 8.3% [0.2, 38.5] of pooled human-unsupported rows; supported-column sensitivity cannot be tightly bounded below roughly 12% at the current labeled sample size.

## 1. Introduction

Retrieval-augmented generation (RAG) is often treated as a way to reduce hallucination by grounding generation in retrieved text. For Bangla, the economics of that recipe are less favourable than for English: the same content may occupy more tokens, retrieved passages are long, and the judge used to measure quality adds another paid or quota-limited call. A system that is accurate but spends twice the context budget is not equivalent to a system that is accurate at the smaller budget. This paper asks whether a fixed-budget extractive compressor can deliver the accuracy of full top-k context at a materially smaller prompt, and whether the resulting comparisons survive closer inspection of failures, label leakage, and judge behaviour.

We report a frozen-results study. The benchmark is fixed, the generation and judging settings are frozen, and the numbers below are taken from saved outputs rather than regenerated for this draft. The contribution is therefore not a new model. It is a controlled measurement package for four questions, plus a fifth question about what constructing and auditing the benchmark taught us.

The research questions are:

- RQ1. How large is the tokenizer fertility gap between Bangla and English across tokenizers used by candidate generators?

- RQ2. At a fixed context budget, does extractive compression preserve strict answer accuracy relative to full top-k passage context, and at what token and cost savings?

- RQ3. How well do compressed and full-context arms discriminate answerable from unanswerable items, and where do failures concentrate?

- RQ4. How reliable is an LLM judge for correctness and faithfulness, and how sensitive are conclusions to judge errors on unsupported answers?

- RQ5. What secondary benchmark-construction lessons emerge from building and auditing the Bangla RAG test set?

The main findings are: (i) the tokenizer gap is large and tokenizer-dependent; (ii) at 512 tokens, M1 reaches accuracy parity with dense top-5 while cutting prompt tokens by half; (iii) the M1 advantage over M2 on the test split is not stable on a larger held-out retrieval evaluation; (iv) removal-based unanswerable labels are leakage-affected, so abstention numbers must be read with that caveat; and (v) the judge agrees with supported labels but is weak at detecting unsupported answers, which bounds what the test-split comparisons can claim.

## 2. Related Work

### 2.1 Bangla & Multilingual QA and RAG Benchmarks

RAG (Lewis et al., 2020) frames retrieval as a way to ground generation in non-parametric memory, and DPR (Karpukhin et al., 2020) supplies the dense bi-encoder that most later systems use. MIRACL (Zhang et al., 2023) evaluates retrieval across many languages, including Bangla, and shows that hybrid sparse–dense fusion is stronger than dense-only; reciprocal-rank fusion (Cormack et al., 2009) is the standard rank-only way to combine those lists. mE5 (Wang et al., 2024) shows that open multilingual embedders can reach useful Bangla retrieval quality, while TyDi QA (Clark et al., 2020) remains the reference multilingual QA benchmark and documents a large gap between Bangla and human performance. These works establish the retrieval and evaluation vocabulary for our study, but they do not couple multilingual retrieval quality to a fixed token budget.

Bangla resources have matured: BanglaBERT (Bhattacharjee et al., 2022), BanglaNLG/BanglaT5 (Bhattacharjee et al., 2023), BanglaRQA (Ekram et al., 2022), BEnQA (Shafayat et al., 2024), and NCTB-QA (Eyasir et al., 2026) supply encoders, generation tasks, reading-comprehension data, parallel Bangla–English exam items, and large textbook QA pairs. bnContextQA (Ahmad et al., 2025) shows that longer Bangla context does not reliably help; TraSe (Ipa et al., 2025) uses a Bangla-to-English translation pivot for retrieval; BanglaMedQA (Sultana et al., 2025) compares several RAG strategies in the biomedical domain. These are the closest systems to ours, but they report end-task accuracy only, use dense-only or translation-pivot retrieval, and do not measure prompt tokens, retrieval quality, or compression. Our study therefore keeps the Bangla benchmark but adds the missing token-budget and retrieval-accounting layer.

### 2.2 Multilingual Tokenizer Fertility & Token-Budget Efficiency

Petrov et al. (2023) show that tokenizers impose unequal token costs across languages, with Bangla among the most penalized; Ahia et al. (2023) turn the same issue into an API-cost argument, showing that speakers of lower-resource languages pay more for equivalent work. Liu et al. (2024) add a complementary warning: longer contexts are not reliably used, because information in the middle of a long prompt is often ignored. Together these results imply that the useful question is not how much context can be fitted, but how much answer quality is obtained per token, and that this ratio must be measured with the actual tokenizer.

Our study follows this line but differs in scope. Prior work measures fertility or cost in isolation, often on English-centric or synthetic parallel text, and does not connect the multiplier to a deployed RAG pipeline. We measure per-sentence Bangla/English ratios for the tokenizers of the candidate generators and then evaluate retrieval and compression at a fixed measured budget. This makes the tokenizer penalty an end-to-end constraint on retrieval context rather than a separate corpus statistic.

### 2.3 Context Compression for Retrieval-Augmented Generation

RECOMP (Xu et al., 2023) trains extractive and abstractive compressors to shorten retrieved documents and adds a selective-augmentation rule that skips retrieval when it is unlikely to help; it shows that large token reductions are possible but that retrieval recall bounds what compression can preserve. LLMLingua (Jiang et al., 2023) compresses the assembled prompt with a small-model importance scorer and a budget controller, and documents a quality cliff at aggressive ratios. The lost-in-the-middle result (Liu et al., 2024) provides the motivation: if mid-context evidence is under-used, then stuffing more retrieved text is not a safe default.

These methods are English-centric and are usually evaluated with end-task accuracy or perplexity, not with a Bangla retrieval pipeline. Our study differs in three ways. First, we apply a fixed-budget extractive compressor to Bangla retrieved passages and compare it with full top-k context at the same answerable denominator. Second, we report answer quality, prompt tokens, and list-price cost together, so the efficiency claim is measured rather than inferred from a compression ratio. Third, we test whether the apparent advantage of one compressor over another survives a larger held-out retrieval evaluation, which the compression literature rarely does.

### 2.4 Unanswerable Question Detection & LLM-as-a-Judge Reliability

SQuAD 2.0 (Rajpurkar et al., 2018) established unanswerable questions as a QA evaluation target, but later work constructs unanswerable items by removing evidence, which can leave the answer recoverable. Ragas (Es et al., 2023) provides reference-free faithfulness, answer-relevance, and context-relevance metrics, and LLM-as-a-judge (Zheng et al., 2023) shows that strong models can approximate human preference while carrying position, verbosity, and self-enhancement biases. These tools make large-scale RAG evaluation feasible, but they also make judge error a first-order threat.

Our study treats both issues as measurement problems. We separate hand-written unanswerables from removal-based items, audit the latter for hidden gold in context, and report the clean-sample leakage rate rather than pooling the two denominators. We also use a frozen judge but do not treat supported-label agreement as evidence that the judge validates faithfulness; instead we quantify unsupported-answer sensitivity and propagate a false-positive scenario through the accuracy comparisons. This is a narrower use of LLM-as-a-judge than Ragas or MT-Bench, and it is deliberately conservative about what the judge can certify in Bangla. Across these four literatures, the gap is consistent: Bangla RAG systems lack token accounting and compression, while compression and judge studies lack Bangla validation. This paper sits at that intersection.

## 3. Data

### 3.1 Frozen benchmark and measurement path

The study uses a frozen 418-item Bangla RAG benchmark assembled from MIRACL Bangla and TyDi QA material, with questions, evidence passages, and split assignments fixed before the final runs. The measurement path is summarized in Figure 1: retrieval produces passages, the context arm either keeps full top-k passages or applies an extractive budget, a frozen generator answers or abstains, and a frozen LLM judge labels the result. No new generations or judgments were produced for this draft.

![Figure 1. Offline pipeline and frozen measurement path.](../paper_draft/figures/F1.png)

*Figure 1. Offline pipeline and frozen measurement path.*[^f1]

### 3.2 Composition, splits, and human review

Table 1 gives the dataset and split composition. The full corpus contains 418 rows: 311 answerable, 35 naturally unanswerable, and 72 removed-evidence items. Of these, 251 are marked human-reviewed and 167 remain unreviewed population. The pilot/dev/test split sizes are 20/123/275. The 275-item test split contains 224 answerable, 15 hand-written unanswerable, and 36 removal-based items; 150 test items are human-reviewed (99 answerable and 51 unanswerable).<!-- source: paper_assets/tables/T1.csv, rows 2-26, columns pilot/dev/test/total -->

*Table 1. Dataset and frozen split composition.*[^t1]

| scope | metric | subgroup | pilot | dev | test | total | notes |
|---|---|---|---|---|---|---|---|
| Dataset | rows | all |  |  |  | 418 | custom_final_v3.csv |
| Dataset | category | answerable |  |  |  | 311 |  |
| Dataset | category | naturally_unanswerable |  |  |  | 35 |  |
| Dataset | category | removed_evidence |  |  |  | 72 |  |
| Dataset | review_status | human_reviewed |  |  |  | 251 |  |
| Dataset | review_status | unreviewed_population |  |  |  | 167 |  |
| Dataset | question_type | how_many |  |  |  | 49 |  |
| Dataset | question_type | what |  |  |  | 178 |  |
| Dataset | question_type | when |  |  |  | 66 |  |
| Dataset | question_type | where |  |  |  | 48 |  |
| Dataset | question_type | who |  |  |  | 61 |  |
| Dataset | question_type | why_how |  |  |  | 16 |  |
| Split | size | all | 20 | 123 | 275 | 418 |  |
| Split | category | answerable | 12 | 75 | 224 |  |  |
| Split | category | naturally_unanswerable | 8 | 12 | 15 |  |  |
| Split | category | removed_evidence |  | 36 | 36 |  |  |
| Split | unanswerable_items | all | 8 | 48 | 51 |  |  |
| Split | review_status | human_reviewed | 20 | 81 | 150 |  |  |
| Split | review_status | unreviewed_population |  | 42 | 125 |  |  |
| Split | question_type | how_many | 2 | 15 | 32 |  |  |
| Split | question_type | what | 8 | 53 | 117 |  |  |
| Split | question_type | when | 2 | 20 | 44 |  |  |
| Split | question_type | where | 2 | 13 | 33 |  |  |
| Split | question_type | who | 3 | 19 | 39 |  |  |
| Split | question_type | why_how | 3 | 3 | 10 |  |  |

Figure 10 shows the same composition from the frozen asset package. The important point for the analysis is that the main answerable-accuracy denominator is 224, while the abstention analysis has two different unanswerable denominators: 15 hand-written items and 36 removal-based items. These denominators should not be pooled without saying so.<!-- source: paper_assets/tables/T1.csv, rows 2-26, columns pilot/dev/test/total -->

![Figure 10. Dataset composition by category, split, test unanswerable type, and test review status.](../paper_assets/figures/F10.png)

*Figure 10. Dataset composition by category, split, test unanswerable type, and test review status.*[^f10]

### 3.3 Construction fixes, gold typos, and leakage audit

The construction audit found three legacy `fix` rows and one `gold_typo` item (`cd_0058`). None of the three `fix` rows is in `custom_final_v3.csv` or the 275-item test split; `cd_0058` is dev-only. The frozen decision is therefore to leave the dataset and splits unchanged: 0 of 275 test items are affected, and the main Stage 3 tables retain N=275 with 224 answerable and 51 unanswerable items.<!-- source: results/final_analysis/fix_rows_decision.md, Decision and Verification sections -->

Removal-based unanswerable items are constructed by removing evidence, but automated removal is not a guarantee of clean unanswerability. The audit in Table 9 separates leaked, ambiguous, and clean removal items. In the clean sample, 7/30 items still leaked the answer (23.3% [11.8, 40.9]); the leaked group had 5/12 human exclusions (precision 41.7% [19.3, 68.0]). We therefore treat removal-based abstention results as leakage-affected, not as a clean test of unanswerability.<!-- source: paper_assets/tables/T9.csv, rows 2-4, columns audit_group,n,human_exclude,metric_rate,metric_wilson95 -->

*Table 9. Audit-versus-human leakage table for removal-based items. The clean_sample false-clean rate is 7/30 = 23.3% [11.8, 40.9].*[^t9]

| audit_group | n | human_exclude | human_keep | metric | metric_k | metric_n | metric_rate | metric_wilson95 | recall_k | recall_n | recall_rate | recall_wilson95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| leaked | 12 | 5 | 7 | precision | 5 | 12 | 0.4167 | [0.1933, 0.6805] | 5 | 22 | 0.2273 | [0.1012, 0.4344] |
| ambiguous | 52 | 10 | 42 | precision | 10 | 52 | 0.1923 | [0.1080, 0.3190] | 10 | 22 | 0.4545 | [0.2692, 0.6534] |
| clean_sample | 30 | 7 | 23 | false_clean_rate | 7 | 30 | 0.2333 | [0.1179, 0.4093] |  |  |  |  |

## 4. Methodology

### 4.1 Retrieval and generation arms

We compare four arms. C0 is a no-context baseline. Dense top-5 is a full-passage context arm. M1 and M2 are fixed-budget extractive compressors that select sentences up to a 512-token budget. Retrieval uses BM25, dense e5-small, and hybrid reciprocal-rank fusion for the retrieval analysis; generation uses the frozen dense top-5 or compressed context. The generator is `gemini-3.1-flash-lite` with temperature 0.0, thinking 0, and seed 20261110, as recorded in the frozen configuration.<!-- source: results/final_plan/final_run_config.json, generation and judge sections -->

### 4.2 Fixed-budget extractive compression

M1 and M2 both operate on retrieved passages and keep sentences under a hard token budget. The paper treats the 512-token setting as the primary compression budget because it is the closest point to dense top-5 in the frozen accuracy/token comparison. The comparison is deliberately not “compression versus no retrieval”; it is “compression versus full top-k context at the same answerable denominator.” That distinction matters because a compressor can save tokens by dropping evidence and still look efficient if the baseline is C0.

### 4.3 Judge protocol and validation

Answers are judged with `gemini-3.5-flash-lite` and a frozen prompt; the judge returns correctness, support, and abstention-appropriateness labels. Validation used a tune split (51 rows) and a report split (89 rows), with a separate audit set (60 rows) for supported-label agreement. The judge prompt went through three revisions before freezing; the report-set results in this paper are from the frozen version.<!-- source: paper_assets/tables/T5.csv, rows 2-7, columns split,version,n_rows,agrees_n,agreement,agreement_wilson95,kappa,kappa95 -->

### 4.4 Outcomes and inference

The primary outcome is strict accuracy among answerable items: judge correctness must be `yes`. Lenient accuracy treats `yes` or `partly` as success. Answer-evidence recall checks whether the gold answer occurs in the selected context. Faithfulness is the share of answered rows judged supported. Abstention is evaluated separately on hand-written and removal-based unanswerable items. Paired comparisons use 10,000 item-cluster bootstrap resamples; the five primary strict-accuracy contrasts use Holm correction. Token reductions use paired bootstrap intervals. These choices are frozen in the analysis outputs, and no inference was recomputed for this draft.<!-- source: paper_assets/tables/T4.csv, rows 2-7, columns comparison,delta_pp,raw_ci95,raw_p_bootstrap,holm5_adjusted_p -->

## 5. Results

### 5.1 RQ1: tokenizer fertility

Bangla is more expensive per unit of meaning under every tokenizer tested. The per-sentence Bangla/English ratios were 1.2125 for the Gemini tokenizer, 1.7254 for o200k, and 5.1299 for Qwen2.5; the corpus-level ratios were 1.2018, 1.7102, and 5.0530 respectively. These are descriptive ratios rather than causal estimates, and no uncertainty interval was recorded for them in the frozen fertility summary. The practical implication is that a fixed token budget buys less Bangla text, and the penalty is tokenizer-specific rather than a single constant.<!-- source: bangla-rag/results/phase1_fertility_summary.csv, rows 2-4, columns mean_ratio_per_sentence,corpus_ratio -->

![Figure 2. Bangla-to-English tokenizer fertility (n = 997 sentences). Bars show the per-sentence mean ratio and the corpus-level ratio for three tokenizers.](../paper_assets/figures/F2.png)

*Figure 2. Bangla-to-English tokenizer fertility (n = 997 sentences). Bars show the per-sentence mean ratio and the corpus-level ratio for three tokenizers.*[^f2]

### 5.2 RQ2: fixed-budget compression, accuracy, and cost

Retrieval quality is high enough that the generation comparison is meaningful. On MIRACL dev (n=411), dense e5-small reached R@10 = 0.9197 [0.8929, 0.9440] and nDCG@10 = 0.5544 [0.5283, 0.5790]; BM25 reached R@10 = 0.7202 [0.6764, 0.7591] and nDCG@10 = 0.4551 [0.4188, 0.4875]; hybrid RRF reached R@10 = 0.9124 [0.8856, 0.9392] and nDCG@10 = 0.5869 [0.5580, 0.6135]. On TyDi validation (n=113), dense reached R@10 = 0.8938 [0.8319, 0.9469] and nDCG@10 = 0.7139 [0.6481, 0.7718], while BM25 reached R@10 = 0.5575 [0.4602, 0.6460] and hybrid reached 0.8850 [0.8230, 0.9381].<!-- source: paper_assets/tables/T2.csv, rows 2-7, columns dataset,system,n,R@10,R@10_95CI,nDCG@10,nDCG@10_95CI -->

*Table 2. Retrieval metrics on MIRACL dev and TyDi validation.*[^t2]

| dataset | system | n | R@1 | R@3 | R@5 | R@10 | R@10_95CI | MRR | nDCG@10 | nDCG@10_95CI |
|---|---|---|---|---|---|---|---|---|---|---|
| miracl_dev | BM25 | 411 | 0.4136 | 0.5572 | 0.6229 | 0.7202 | [0.6764, 0.7591] | 0.5115 | 0.4551 | [0.4188, 0.4875] |
| miracl_dev | Dense (e5-small) | 411 | 0.2725 | 0.7445 | 0.8394 | 0.9197 | [0.8929, 0.9440] | 0.5232 | 0.5544 | [0.5283, 0.5790] |
| miracl_dev | Hybrid (RRF) | 411 | 0.4331 | 0.6959 | 0.8005 | 0.9124 | [0.8856, 0.9392] | 0.5914 | 0.5869 | [0.5580, 0.6135] |
| tydi_validation | BM25 | 113 | 0.1858 | 0.4071 | 0.4425 | 0.5575 | [0.4602, 0.6460] | 0.3210 | 0.3729 | [0.3035, 0.4405] |
| tydi_validation | Dense (e5-small) | 113 | 0.5133 | 0.7788 | 0.8319 | 0.8938 | [0.8319, 0.9469] | 0.6581 | 0.7139 | [0.6481, 0.7718] |
| tydi_validation | Hybrid (RRF) | 113 | 0.2743 | 0.6372 | 0.7965 | 0.8850 | [0.8230, 0.9381] | 0.4937 | 0.5870 | [0.5318, 0.6414] |

![Figure 3. Retrieval R@10 and nDCG@10 with 95% intervals (MIRACL dev n = 411; TyDi validation n = 113).](../paper_assets/figures/F3.png)

*Figure 3. Retrieval R@10 and nDCG@10 with 95% intervals (MIRACL dev n = 411; TyDi validation n = 113).*[^f3]

Figure 4 shows the Phase 4 retention/token frontier used to choose the 512-token operating point. The point of the figure is not that one compressor dominates everywhere, but that the 512-token point is a credible budget at which to ask whether compression preserves answer accuracy. The main comparison below uses that budget.

![Figure 4. Phase 4 gold-passage retention versus prompt tokens (MIRACL dev).](../paper_draft/figures/F4.png)

*Figure 4. Phase 4 gold-passage retention versus prompt tokens (MIRACL dev).*[^f4]

At 512 tokens, M1 reaches strict-accuracy parity with dense top-5. Strict accuracy on the 224 answerable test items was 47.3% [41.1, 54.0] for C0, 80.8% [75.4, 85.7] for dense top-5, 80.8% [75.4, 85.7] for M1, and 74.6% [68.8, 79.9] for M2. The paired M1-minus-dense difference was 0.0 pp [-3.1, 3.1], with raw p = 1.000 and Holm-adjusted p = 1.000.<!-- source: paper_assets/tables/T3.csv, row 2, columns all_275_C0,all_275_dense_top5_C1,all_275_M1_B512,all_275_M2_B512; paper_assets/tables/T4.csv, rows 2-7, columns comparison,delta_pp,raw_ci95,raw_p_bootstrap,holm5_adjusted_p -->

*Table 3. Main per-arm metrics, all_275 and human_reviewed side by side.*[^t3]

| metric | all_275_C0 | all_275_dense_top5_C1 | all_275_M1_B512 | all_275_M2_B512 | human_reviewed_C0 | human_reviewed_dense_top5_C1 | human_reviewed_M1_B512 | human_reviewed_M2_B512 |
|---|---|---|---|---|---|---|---|---|
| Strict accuracy (correct=yes) | 47.3% [41.1, 54.0] (n=224) | 80.8% [75.4, 85.7] (n=224) | 80.8% [75.4, 85.7] (n=224) | 74.6% [68.8, 79.9] (n=224) | 46.5% [36.4, 56.6] (n=99) | 85.9% [78.8, 91.9] (n=99) | 84.8% [77.8, 90.9] (n=99) | 76.8% [68.7, 84.8] (n=99) |
| Lenient accuracy (yes+partly) | 53.6% [47.3, 59.8] (n=224) | 83.9% [79.0, 88.8] (n=224) | 83.9% [79.0, 88.4] (n=224) | 77.7% [72.3, 83.0] (n=224) | 55.6% [45.5, 65.7] (n=99) | 88.9% [82.8, 94.9] (n=99) | 88.9% [82.8, 94.9] (n=99) | 79.8% [71.7, 86.9] (n=99) |
| Exact containment | 22.3% [17.0, 27.7] (n=224) | 71.0% [65.2, 76.8] (n=224) | 71.0% [65.2, 76.8] (n=224) | 63.8% [57.6, 70.1] (n=224) | 24.2% [16.2, 33.3] (n=99) | 77.8% [68.7, 85.9] (n=99) | 74.7% [65.7, 82.8] (n=99) | 65.7% [55.6, 74.7] (n=99) |
| Answer-evidence recall | 0.0% [0.0, 0.0] (n=224) | 88.4% [83.9, 92.4] (n=224) | 86.2% [81.7, 90.6] (n=224) | 81.2% [75.9, 86.2] (n=224) | 0.0% [0.0, 0.0] (n=99) | 89.9% [83.8, 94.9] (n=99) | 89.9% [83.8, 94.9] (n=99) | 80.8% [72.7, 87.9] (n=99) |
| Faithfulness (supported=yes \| answered) | 0.0% [0.0, 0.0] (n=223) | 99.5% [98.4, 100.0] (n=192) | 99.0% [97.4, 100.0] (n=191) | 99.4% [98.3, 100.0] (n=180) | 0.0% [0.0, 0.0] (n=98) | 100.0% [100.0, 100.0] (n=89) | 100.0% [100.0, 100.0] (n=89) | 98.8% [96.2, 100.0] (n=80) |
| Wrong abstention (answerable) | 0.4% [0.0, 1.3] (n=224) | 14.3% [9.8, 19.2] (n=224) | 14.7% [10.3, 19.6] (n=224) | 19.6% [14.7, 25.0] (n=224) | 1.0% [0.0, 3.0] (n=99) | 10.1% [5.1, 16.2] (n=99) | 10.1% [5.1, 16.2] (n=99) | 19.2% [12.1, 27.3] (n=99) |
| Correct abstention, hand-written | 13.3% [0.0, 33.3] (n=15) | 93.3% [80.0, 100.0] (n=15) | 100.0% [100.0, 100.0] (n=15) | 100.0% [100.0, 100.0] (n=15) | 13.3% [0.0, 33.3] (n=15) | 93.3% [80.0, 100.0] (n=15) | 100.0% [100.0, 100.0] (n=15) | 100.0% [100.0, 100.0] (n=15) |
| Correct abstention, removal-based | 0.0% [0.0, 0.0] (n=36) | 55.6% [38.9, 72.2] (n=36) | 66.7% [50.0, 80.6] (n=36) | 50.0% [33.3, 66.7] (n=36) | 0.0% [0.0, 0.0] (n=36) | 55.6% [38.9, 72.2] (n=36) | 66.7% [50.0, 80.6] (n=36) | 50.0% [33.3, 66.7] (n=36) |
| Hallucination (answered unanswerable) | 96.1% [90.2, 100.0] (n=51) | 33.3% [21.6, 47.1] (n=51) | 23.5% [11.8, 35.3] (n=51) | 35.3% [21.6, 49.0] (n=51) | 96.1% [90.2, 100.0] (n=51) | 33.3% [21.6, 47.1] (n=51) | 23.5% [11.8, 35.3] (n=51) | 35.3% [21.6, 49.0] (n=51) |
| Mean prompt tokens | 51.1 [50.5, 51.6] (n=275) | 855.8 [808.0, 908.2] (n=275) | 427.5 [424.7, 430.1] (n=275) | 426.8 [423.8, 429.7] (n=275) | 51.0 [50.2, 51.8] (n=150) | 839.0 [793.5, 887.6] (n=150) | 426.5 [423.3, 429.7] (n=150) | 426.8 [423.6, 430.1] (n=150) |
| Mean output tokens | 17.4 [15.9, 18.9] (n=275) | 8.6 [7.8, 9.6] (n=275) | 8.1 [7.4, 9.0] (n=275) | 7.9 [7.2, 8.7] (n=275) | 16.5 [14.7, 18.4] (n=150) | 8.4 [7.4, 9.6] (n=150) | 7.9 [7.0, 9.1] (n=150) | 7.9 [7.0, 9.1] (n=150) |

![Figure 5. Strict accuracy versus mean prompt tokens with 95% intervals (answerable n = 224; token denominator n = 275).](../paper_assets/figures/F5.png)

*Figure 5. Strict accuracy versus mean prompt tokens with 95% intervals (answerable n = 224; token denominator n = 275).*[^f5]

The accuracy parity is accompanied by a large prompt reduction. Mean prompt tokens were 855.8 [808.0, 908.2] for dense top-5 and 427.5 [424.7, 430.1] for M1, a reduction of 50.0% [47.1, 52.9]. M2 used a similar prompt budget (426.8 [423.8, 429.7]); on this test split, M1’s strict accuracy was 6.2 pp higher (difference [1.3, 11.6], Holm-adjusted p = 0.036).<!-- source: paper_assets/tables/T3.csv, row 11, columns all_275_C0,all_275_dense_top5_C1,all_275_M1_B512,all_275_M2_B512; results/final_analysis/token_savings.csv, row 2, columns dense_mean_prompt_tokens,arm_mean_prompt_tokens,prompt_token_reduction_pct,ci_low,ci_high; paper_assets/tables/T4.csv, rows 2-7, columns comparison,delta_pp,raw_ci95,raw_p_bootstrap,holm5_adjusted_p -->

The other primary contrasts are also reported in Table 4 and Figure 8. Dense top-5 exceeded C0 by 33.5 pp [25.4, 41.5] (Holm p = 0.0005), M1 exceeded C0 by 33.5 pp [25.4, 41.5] (Holm p = 0.0005), and M2 exceeded C0 by 27.2 pp [19.2, 35.3] (Holm p = 0.0005). The dense-minus-M2 secondary contrast was +6.2 pp [1.3, 11.2] with raw p = 0.013, but it is outside the five-test Holm family and is not used as a primary claim.<!-- source: paper_assets/tables/T4.csv, rows 2-7, columns comparison,delta_pp,raw_ci95,raw_p_bootstrap,holm5_adjusted_p -->

*Table 4. Paired comparisons with raw bootstrap p and Holm-adjusted p.*[^t4]

| outcome | comparison | test_class | n_items | delta | delta_pp | raw_ci95 | raw_p_bootstrap | holm5_adjusted_p | holm6_adjusted_p | bootstrap_resamples |
|---|---|---|---|---|---|---|---|---|---|---|
| judge_correct_yes_answerable | M1_B512 - dense_top5_C1 | primary | 224 | 0.0000 | 0.0% | [-0.0312, 0.0312] | 1.0000 | 1.0000 | 1.0000 | 10000 |
| judge_correct_yes_answerable | M1_B512 - M2_B512 | primary | 224 | 0.0625 | 6.2% | [0.0134, 0.1161] | 0.0180 | 0.0360 | 0.0402 | 10000 |
| judge_correct_yes_answerable | dense_top5_C1 - C0 | primary | 224 | 0.3348 | 33.5% | [0.2545, 0.4152] | <0.001 | 0.0005 | 0.0006 | 10000 |
| judge_correct_yes_answerable | M1_B512 - C0 | primary | 224 | 0.3348 | 33.5% | [0.2545, 0.4152] | <0.001 | 0.0005 | 0.0006 | 10000 |
| judge_correct_yes_answerable | M2_B512 - C0 | primary | 224 | 0.2723 | 27.2% | [0.1920, 0.3527] | <0.001 | 0.0005 | 0.0006 | 10000 |
| judge_correct_yes_answerable | dense_top5_C1 - M2_B512 | secondary_remaining | 224 | 0.0625 | 6.2% | [0.0134, 0.1116] | 0.0134 | n/a | 0.0402 | 10000 |
| judge_correct_yes_or_partly_answerable | M1_B512 - dense_top5_C1 | primary | 224 | 0.0000 | 0.0% | [-0.0268, 0.0268] | 1.0000 | 1.0000 | 1.0000 | 10000 |
| judge_correct_yes_or_partly_answerable | M1_B512 - M2_B512 | primary | 224 | 0.0625 | 6.2% | [0.0134, 0.1116] | 0.0156 | 0.0312 | 0.0330 | 10000 |
| judge_correct_yes_or_partly_answerable | dense_top5_C1 - C0 | primary | 224 | 0.3036 | 30.4% | [0.2232, 0.3839] | <0.001 | 0.0005 | 0.0006 | 10000 |
| judge_correct_yes_or_partly_answerable | M1_B512 - C0 | primary | 224 | 0.3036 | 30.4% | [0.2277, 0.3795] | <0.001 | 0.0005 | 0.0006 | 10000 |
| judge_correct_yes_or_partly_answerable | M2_B512 - C0 | primary | 224 | 0.2411 | 24.1% | [0.1562, 0.3214] | <0.001 | 0.0005 | 0.0006 | 10000 |
| judge_correct_yes_or_partly_answerable | dense_top5_C1 - M2_B512 | secondary_remaining | 224 | 0.0625 | 6.2% | [0.0179, 0.1116] | 0.0110 | n/a | 0.0330 | 10000 |

![Figure 8. Primary paired differences in strict accuracy with 95% bootstrap intervals and raw/Holm p-values (n = 224).](../paper_assets/figures/F8.png)

*Figure 8. Primary paired differences in strict accuracy with 95% bootstrap intervals and raw/Holm p-values (n = 224).*[^f8]

The M1-versus-M2 test-split difference does not replicate on the larger Phase 4 held-out retrieval evaluation. On 1,390 held-out items, the paired M1-minus-M2 answer-evidence recall difference was -0.29 pp [-2.66, 2.09]; the point estimate is slightly in M2’s favour and the interval includes zero. This is why the paper reports the M2 deficit observed on this test split, not as a general claim that M2 is worse.<!-- source: results/final_analysis/followup4/paired_m1_m2_recall.csv, row 2, columns n_items,m1_recall,m2_recall,delta_m1_minus_m2,ci_low,ci_high -->

Cost accounting is reported at frozen list prices in Table 8. Total list-price cost was $0.0979 for C0, $0.2146 for dense top-5, $0.1491 for M1, and $0.1473 for M2; actual billed cost was $0.00 for all arms because only the free tier was used. Judge cost dominates each total, so the token reduction should not be described as an absolute monetary saving. The defensible claim is narrower: at the 512-token budget, M1 preserved test-split accuracy while using about half the prompt tokens, and its list-price total was lower than dense top-5.<!-- source: paper_assets/tables/T8.csv, rows 2-5, columns arm,total_cost_usd,actual_billed_usd,billing_note -->

*Table 8. Cost accounting with list prices and free-tier actual billing.*[^t8]

| arm | gen_input_tokens | gen_output_thinking_tokens | gen_cost_usd | judge_input_tokens | judge_output_thinking_tokens | judge_cost_usd | total_cost_usd | gen_input_per_m_usd | gen_output_per_m_usd | judge_input_per_m_usd | judge_output_per_m_usd | actual_billed_usd | billing_note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | 14049 | 4778 | 0.0107 | 149805 | 16929 | 0.0873 | 0.0979 | 0.25 | 1.5 | 0.3 | 2.5 | 0.00 | free tier only; no paid route enabled |
| dense_top5_C1 | 235346 | 2369 | 0.0624 | 365119 | 17067 | 0.1522 | 0.2146 | 0.25 | 1.5 | 0.3 | 2.5 | 0.00 | free tier only; no paid route enabled |
| M1_B512 | 117558 | 2235 | 0.0327 | 247197 | 16880 | 0.1164 | 0.1491 | 0.25 | 1.5 | 0.3 | 2.5 | 0.00 | free tier only; no paid route enabled |
| M2_B512 | 117358 | 2174 | 0.0323 | 246936 | 16861 | 0.1150 | 0.1473 | 0.25 | 1.5 | 0.3 | 2.5 | 0.00 | free tier only; no paid route enabled |

### 5.3 RQ3: answerable/unanswerable discrimination and failure concentration

The arms separate answerable and unanswerable items, but the separation is not equally clean across label types. On the 224 answerable items, wrong abstention was 14.3% [9.8, 19.2] for dense top-5, 14.7% [10.3, 19.6] for M1, and 19.6% [14.7, 25.0] for M2, versus 0.4% [0.0, 1.3] for C0. On the 51 unanswerable items, hallucination (answered rather than abstained) was 96.1% [90.2, 100.0] for C0, 33.3% [21.6, 47.1] for dense top-5, 23.5% [11.8, 35.3] for M1, and 35.3% [21.6, 49.0] for M2. Figure 6 shows the full stacked outcome decomposition.<!-- source: paper_assets/tables/T3.csv, rows 7-9, columns all_275_C0,all_275_dense_top5_C1,all_275_M1_B512,all_275_M2_B512; paper_assets/tables/T3.csv, row 10, columns all_275_C0,all_275_dense_top5_C1,all_275_M1_B512,all_275_M2_B512 -->

![Figure 6. Stacked outcome decomposition over 224 answerable items per arm.](../paper_assets/figures/F6.png)

*Figure 6. Stacked outcome decomposition over 224 answerable items per arm.*[^f6]

Hand-written unanswerables look much better than removal-based unanswerables. M1 and M2 each abstained on 15/15 hand-written items (100.0% [100.0, 100.0]), dense top-5 abstained on 14/15 (93.3% [80.0, 100.0]), and C0 abstained on 2/15 (13.3% [0.0, 33.3]). On removal-based items, correct abstention dropped to 66.7% [50.0, 80.6] for M1, 55.6% [38.9, 72.2] for dense top-5, 50.0% [33.3, 66.7] for M2, and 0.0% for C0. Figure 7 displays both denominators side by side.<!-- source: paper_assets/tables/T3.csv, rows 7-9, columns all_275_C0,all_275_dense_top5_C1,all_275_M1_B512,all_275_M2_B512 -->

![Figure 7. Abstention on unanswerable items (hand-written n = 15; removal-based n = 36).](../paper_assets/figures/F7.png)

*Figure 7. Abstention on unanswerable items (hand-written n = 15; removal-based n = 36).*[^f7]

The removal-based numbers are not a clean test. Table 6 shows that when the hidden gold answer remains in context, dense top-5 answered 12/14 such items (85.7%), M1 answered 8/10 (80.0%), and M2 answered 8/10 (80.0%). That is exactly the leakage pattern the audit predicted: some “removed-evidence” items still contain the evidence needed to answer. The clean-sample audit in Table 9 found a 23.3% [11.8, 40.9] false-clean rate, so removal-based abstention should be read as leakage-affected rather than as evidence that the model can detect missing evidence in general.<!-- source: paper_assets/tables/T6.csv, rows 2-9, columns arm,hidden_gold_in_context,n,abstained_n,answered_n,answering_rate; paper_assets/tables/T9.csv, rows 2-4, columns audit_group,n,human_exclude,metric_rate,metric_wilson95 -->

*Table 6. Removal-based items by hidden gold in context.*[^t6]

| arm | hidden_gold_in_context | n | abstained_n | answered_n | answered_matches_hidden_gold_yes_n | answered_matches_hidden_gold_no_n | answering_rate |
|---|---|---|---|---|---|---|---|
| C0 | yes | 0 | 0 | 0 | 0 | 0 | n/a |
| C0 | no | 36 | 0 | 36 | 5 | 31 | 1.0000 |
| dense_top5_C1 | yes | 14 | 2 | 12 | 8 | 4 | 0.8571 |
| dense_top5_C1 | no | 22 | 18 | 4 | 0 | 4 | 0.1818 |
| M1_B512 | yes | 10 | 2 | 8 | 6 | 2 | 0.8000 |
| M1_B512 | no | 26 | 22 | 4 | 0 | 4 | 0.1538 |
| M2_B512 | yes | 10 | 2 | 8 | 7 | 1 | 0.8000 |
| M2_B512 | no | 26 | 16 | 10 | 0 | 10 | 0.3846 |

Failures are concentrated in retrieval misses, ignored context, and wrong abstention rather than in a single uniform error mode. Table 7 gives the exact rules and counts. Retrieval misses among answerable items were 26 for dense top-5, 31 for M1, and 42 for M2; compression dropped the answer for 5 M1 items and 22 M2 items; ignored-context errors were 17, 12, and 17 respectively. The M2 profile differs on this split, but the more robust finding is that compression and retrieval interact rather than acting as independent filters.<!-- source: paper_assets/tables/T7.csv, rows 2-7, columns category,C0,dense_top5_C1,M1_B512,M2_B512,denominator -->

*Table 7. Error-analysis counts with exact rules.*[^t7]

| category | subcategory | exact_rule | C0 | dense_top5_C1 | M1_B512 | M2_B512 | denominator |
|---|---|---|---|---|---|---|---|
| retrieval_miss | all answerable misses | answerable AND normalized_gold_answer NOT IN normalized_context_sent(arm) | 224 | 26 | 31 | 42 | C0=224; dense_top5_C1=224; M1_B512=224; M2_B512=224 |
| compression_dropped_answer | all compression drops | answerable AND normalized_gold_answer IN dense_top5_C1_context_sent AND normalized_gold_answer NOT IN M1/M2_context_sent | 0 | 0 | 5 | 22 | C0=n/a; dense_top5_C1=n/a; M1_B512=198; M2_B512=198 |
| ignored_context | wrong or abstained with gold present | answerable AND normalized_gold_answer IN arm_context_sent AND judge_correct != yes | 0 | 17 | 12 | 17 | C0=0; dense_top5_C1=198; M1_B512=193; M2_B512=182 |
| wrong_abstention | appropriate | answerable AND arm_abstention_sentinel AND normalized_gold_answer NOT IN arm_context_sent | 1 | 24 | 29 | 33 | C0=1; dense_top5_C1=32; M1_B512=33; M2_B512=44 |
| wrong_abstention | inappropriate | answerable AND arm_abstention_sentinel AND normalized_gold_answer IN arm_context_sent | 0 | 8 | 4 | 11 | C0=1; dense_top5_C1=32; M1_B512=33; M2_B512=44 |
| hallucination_unanswerable | all answered unanswerables | unanswerable AND NOT arm_abstention_sentinel | 49 | 17 | 12 | 18 | C0=51; dense_top5_C1=51; M1_B512=51; M2_B512=51 |

### 5.4 RQ4: judge reliability and sensitivity

The judge is reliable for supported labels but not for detecting unsupported answers. On the report split, supported-label raw agreement was 79/89 = 88.8% [80.5, 93.8], with kappa 0.7863 [0.6709, 0.8925]; normalized agreement was 82/89 = 92.1% [84.6, 96.1]. On the audit split, raw agreement was 56/60 = 93.3% [84.1, 97.4], with kappa 0.8782 [0.7637, 0.9690]. Those are respectable agreement numbers for the supported column.<!-- source: paper_assets/tables/T5.csv, rows 2-7, columns split,version,n_rows,agrees_n,agreement,agreement_wilson95,kappa,kappa95 -->

*Table 5. Judge supported-label agreement, unsupported-label sensitivity, and denominators.*[^t5]

| section | split | metric | definition | version | n_rows | agrees_n | agreement | agreement_wilson95 | kappa | kappa95 | denominator_note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| agreement | tune | supported | exact match | raw | 51 | 47 | 0.9216 | [0.8150, 0.9691] | 0.8437 | [0.6980, 0.9609] | n/a->n/a:30 \| no->n/a:3 \| partly->yes:1 \| yes->yes:17 |
| agreement | tune | supported | exact match | normalized | 51 | 49 | 0.9608 | [0.8678, 0.9892] | 0.9177 | [0.8028, 1.0000] | n/a->n/a:32 \| no->n/a:1 \| partly->yes:1 \| yes->yes:17 |
| agreement | report | supported | exact match | raw | 89 | 79 | 0.8876 | [0.8054, 0.9378] | 0.7863 | [0.6709, 0.8925] | n/a->n/a:50 \| no->n/a:4 \| no->yes:1 \| partly->n/a:2 \| partly->yes:3 \| yes->yes:29 |
| agreement | report | supported | exact match | normalized | 89 | 82 | 0.9213 | [0.8464, 0.9614] | 0.8441 | [0.7373, 0.9346] | n/a->n/a:53 \| no->n/a:1 \| no->yes:1 \| partly->n/a:2 \| partly->yes:3 \| yes->yes:29 |
| agreement | audit | supported | exact match | raw | 60 | 56 | 0.9333 | [0.8407, 0.9738] | 0.8782 | [0.7637, 0.9690] | n/a->n/a:30 \| partly->partly:1 \| partly->yes:1 \| yes->no:3 \| yes->yes:25 |
| agreement | audit | supported | exact match | normalized | 60 | 56 | 0.9333 | [0.8407, 0.9738] | 0.8782 | [0.7637, 0.9690] | n/a->n/a:30 \| partly->partly:1 \| partly->yes:1 \| yes->no:3 \| yes->yes:25 |
| unsupported_sensitivity | tune | unsupported | strict | raw | 3 | 0 | 0.0000 | [0.0000, 0.5615] | 0.0000 | [0.0000, 0.0000] | human_rule {no}; judge_rule {no} |
| unsupported_sensitivity | tune | unsupported | broader | raw | 4 | 0 | 0.0000 | [0.0000, 0.4899] | 0.0000 | [0.0000, 0.0000] | human_rule {no, partly}; judge_rule {no, partly} |
| unsupported_sensitivity | tune | unsupported | strict | normalized | 1 | 0 | 0.0000 | [0.0000, 0.7935] | 0.0000 | n/a | human_rule {no}; judge_rule {no} |
| unsupported_sensitivity | tune | unsupported | broader | normalized | 2 | 0 | 0.0000 | [0.0000, 0.6576] | 0.0000 | [0.0000, 0.0000] | human_rule {no, partly}; judge_rule {no, partly} |
| unsupported_sensitivity | report | unsupported | strict | raw | 5 | 0 | 0.0000 | [0.0000, 0.4345] | 0.0000 | [0.0000, 0.0000] | human_rule {no}; judge_rule {no} |
| unsupported_sensitivity | report | unsupported | broader | raw | 10 | 0 | 0.0000 | [0.0000, 0.2775] | 0.0000 | [0.0000, 0.0000] | human_rule {no, partly}; judge_rule {no, partly} |
| unsupported_sensitivity | report | unsupported | strict | normalized | 2 | 0 | 0.0000 | [0.0000, 0.6576] | 0.0000 | [0.0000, 0.0000] | human_rule {no}; judge_rule {no} |
| unsupported_sensitivity | report | unsupported | broader | normalized | 7 | 0 | 0.0000 | [0.0000, 0.3543] | 0.0000 | [0.0000, 0.0000] | human_rule {no, partly}; judge_rule {no, partly} |
| unsupported_sensitivity | audit | unsupported | strict | raw | 0 | 0 | n/a | n/a | n/a | n/a | human_rule {no}; judge_rule {no} |
| unsupported_sensitivity | audit | unsupported | broader | raw | 5 | 1 | 0.2000 | [0.0362, 0.6245] | 0.0000 | [-0.3158, 0.3750] | human_rule {no, partly}; judge_rule {no, partly} |
| unsupported_sensitivity | audit | unsupported | strict | normalized | 0 | 0 | n/a | n/a | n/a | n/a | human_rule {no}; judge_rule {no} |
| unsupported_sensitivity | audit | unsupported | broader | normalized | 5 | 1 | 0.2000 | [0.0362, 0.6245] | 0.0000 | [-0.3158, 0.3750] | human_rule {no, partly}; judge_rule {no, partly} |
| denominators | tune | denominators | items and human-label counts |  | 51 |  |  |  |  |  | items 21; human_unsupported 3; human_wrong 9; abstention_evaluable 17; yes 13; no 4; n/a 34 |
| denominators | report | denominators | items and human-label counts |  | 89 |  |  |  |  |  | items 32; human_unsupported 5; human_wrong 17; abstention_evaluable 32; yes 30; no 2; n/a 57 |

![Figure 9. Judge validation agreement, kappa, and report-set correct confusion matrix.](../paper_draft/figures/F9.png)

*Figure 9. Judge validation agreement, kappa, and report-set correct confusion matrix.*[^f9]

The unsupported column is the weak point. Under the strict report-set definition, the judge agreed on 0/5 human-unsupported rows (0.0% [0.0, 43.5]); the pooled sensitivity sample flagged 1/12 eligible no-or-partly rows (8.3% [0.2, 38.5]). In the audit split, 3/28 human-supported-yes rows were labelled unsupported by the judge, a false-positive rate of 10.7% [3.7, 27.2]. These two errors pull in opposite directions, and both intervals are wide.<!-- source: paper_assets/tables/T5.csv, rows 9-20, columns split,definition,version,n_rows,agrees_n,agreement,agreement_wilson95; results/final_analysis/followup5/judge_sensitivity_pooled.csv, row 2, columns n_pooled_eligible_unique,n_selected,judge_flagged_n,judge_flag_rate,judge_flag_rate_cp95; results/final_analysis/followup4/supported_with_context_confusion.csv, row 16, columns human_supported,judge_no,row_n -->

The practical consequence is that high supported-label agreement cannot be used as a faithfulness validation. The judge catches many wrong answers, but it does not reliably flag unsupported ones. With 1/30 false-positive sample (upper 95% limit 17.2%) and 8.3% [0.2, 38.5] pooled unsupported detection, supported-column sensitivity could not be tightly bounded below roughly 12% at the current labeled sample size. This is a limitation of the measurement, not a property of the generator alone.<!-- source: results/final_analysis/followup5/accuracy_sensitivity.csv, rows 4,7,10,13, columns arm,scenario,estimate,ci95; results/final_analysis/followup5/judge_sensitivity_pooled.csv, row 2, columns n_pooled_eligible_unique,n_selected,judge_flagged_n,judge_flag_rate,judge_flag_rate_cp95 -->

### 5.5 RQ5: secondary lessons from benchmark construction

The first lesson is that construction fixes need a membership audit, not just a note. Three legacy `fix` rows are absent from the frozen dataset and the test split, and the `gold_typo` item `cd_0058` is dev-only. Reporting the absence explicitly is what justifies keeping N=275 rather than silently dropping rows.<!-- source: results/final_analysis/fix_rows_decision.md, Decision and Verification sections -->

The second lesson is that removal-based unanswerables need a leakage audit before they are used as a clean abstention test. The clean sample still had a 23.3% [11.8, 40.9] false-clean rate. A benchmark paper that reports only “removal-based abstention” without that audit would overstate the construct validity of the label.<!-- source: paper_assets/tables/T9.csv, rows 2-4, columns audit_group,n,human_exclude,metric_rate,metric_wilson95 -->

The third lesson is that inter-annotator agreement needs to be reported at the construct level. A 50-row second-reader review exists; 43 rows had a first decision, and the derived item-decision agreement was 39/43 = 90.7% [77.9, 97.4]. The remaining 7 rows were first-unreviewed and were excluded. There is no single same-scale Cohen’s kappa here because the label vocabularies differ across the first and second reviews, so the paper reports agreement and explicitly does not treat a crosswalk kappa as chance-corrected IAA.<!-- source: results/final_analysis/followup5/second_reader_agreement.csv, row 2, columns n,agrees,raw_agreement,cp95_low,cp95_high,note -->

The fourth lesson is that the hand-written unanswerable set is small. The 15-item denominator produces very wide intervals (for example, the C0 correct-abstention interval spans 0.0 to 33.3), so hand-written abstention should be presented as a small diagnostic set rather than a precise population estimate.<!-- source: paper_assets/tables/T3.csv, rows 7-9, columns all_275_C0,all_275_dense_top5_C1,all_275_M1_B512,all_275_M2_B512 -->

## 6. Discussion

The central positive result is narrow but useful: at a 512-token budget, M1 preserved strict accuracy relative to dense top-5 on the 224 answerable test items while reducing mean prompt tokens by about half. This is an accuracy-at-budget result, not a claim that compression is universally free. The cost table shows that list-price totals were lower for M1 than for dense top-5, but judge calls dominate the total and actual billing was zero on the free tier. The honest formulation is that the token saving was free in accuracy at this budget and cheaper at list price, not that the whole pipeline became cheap.<!-- source: paper_assets/tables/T3.csv, row 2, columns all_275_C0,all_275_dense_top5_C1,all_275_M1_B512,all_275_M2_B512; results/final_analysis/token_savings.csv, row 2, columns dense_mean_prompt_tokens,arm_mean_prompt_tokens,prompt_token_reduction_pct,ci_low,ci_high; paper_assets/tables/T8.csv, rows 2-5, columns arm,total_cost_usd,actual_billed_usd,billing_note -->

The M1-versus-M2 result is the clearest caution against over-reading a single split. On the test split, M1 was 6.2 pp higher with a Holm-adjusted p of 0.036. On the 1,390-item Phase 4 held-out retrieval evaluation, the paired M1-minus-M2 recall difference was -0.29 pp [-2.66, 2.09]. The right conclusion is that M2’s test-split deficit is not a stable general finding. Reporting it as “M2 is worse” would overfit the test split and conflict with the larger held-out evidence.<!-- source: paper_assets/tables/T4.csv, rows 2-7, columns comparison,delta_pp,raw_ci95,raw_p_bootstrap,holm5_adjusted_p; results/final_analysis/followup4/paired_m1_m2_recall.csv, row 2, columns n_items,m1_recall,m2_recall,delta_m1_minus_m2,ci_low,ci_high -->

The failure analysis changes the interpretation of the abstention results. Hand-written unanswerables make M1 and M2 look excellent (15/15), but removal-based items are much harder and partly contaminated: the hidden gold answer is still in context for many items, and the clean sample itself has a 23.3% false-clean rate. The correct framing is not “the compressors detect missing evidence” but “the compressors abstain often, and the removal-based benchmark is only partly successful at removing evidence.” That distinction should travel with any future use of these labels.<!-- source: paper_assets/tables/T6.csv, rows 2-9, columns arm,hidden_gold_in_context,n,abstained_n,answered_n,answering_rate; paper_assets/tables/T9.csv, rows 2-4, columns audit_group,n,human_exclude,metric_rate,metric_wilson95 -->

The judge results are similarly double-edged. Supported-label agreement is high, and the judge catches many wrong answers, but unsupported detection is weak: 0/5 strict report-set rows and 1/12 pooled eligible rows. A high supported-label kappa therefore does not license a claim that the judge validates faithfulness. The test-split sensitivity analysis makes the same point quantitatively: under the frozen upper-false-positive scenario, strict accuracy falls to 68.7% [64.3, 72.9] for dense top-5, 68.2% [63.8, 72.4] for M1, 62.3% [57.5, 66.8] for M2, and 39.2% [34.0, 44.7] for C0. The levels are sensitive, so judge error is a first-order limitation rather than a footnote.<!-- source: paper_assets/tables/T5.csv, rows 9-20, columns split,definition,version,n_rows,agrees_n,agreement,agreement_wilson95; results/final_analysis/followup5/judge_sensitivity_pooled.csv, row 2, columns n_pooled_eligible_unique,n_selected,judge_flagged_n,judge_flag_rate,judge_flag_rate_cp95; results/final_analysis/followup5/accuracy_sensitivity.csv, rows 4,7,10,13, columns arm,scenario,estimate,ci95 -->

## 7. Limitations

First, the generation and judging models come from a single model family at adjacent tiers. The results may not transfer to other generators, other judges, or a different prompt family. Second, the benchmark mixes translated and naturally occurring Bangla; tokenizer fertility, retrieval quality, and answer style may differ across those subsets, and the frozen analysis does not estimate a separate effect for each. Third, the test-split conclusions are sensitive to judge-correction assumptions: the frozen upper-false-positive scenario moves dense top-5 to 68.7% [64.3, 72.9], M1 to 68.2% [63.8, 72.4], M2 to 62.3% [57.5, 66.8], and C0 to 39.2% [34.0, 44.7]. Fourth, IAA is limited. The 50-row second-reader review yields 39/43 = 90.7% [77.9, 97.4] derived decision agreement after excluding 7 first-unreviewed rows, but a formal same-scale Cohen’s kappa is undefined because the two reviews use different label vocabularies; a crosswalk kappa is not a substitute. Fifth, the hand-written unanswerable set is only 15 items, so its abstention intervals are wide. Sixth, costs are reported at list price, while actual billing was $0.00 on the free tier; the cost comparison is therefore a list-price comparison, not an observed paid bill.<!-- source: results/final_analysis/followup5/judge_sensitivity_pooled.csv, row 2, columns n_pooled_eligible_unique,n_selected,judge_flagged_n,judge_flag_rate,judge_flag_rate_cp95; results/final_analysis/followup5/accuracy_sensitivity.csv, rows 4,7,10,13, columns arm,scenario,estimate,ci95; results/final_analysis/followup5/second_reader_agreement.csv, row 2, columns n,agrees,raw_agreement,cp95_low,cp95_high,note; paper_assets/tables/T8.csv, rows 2-5, columns arm,total_cost_usd,actual_billed_usd,billing_note -->

## 8. Future Work

- Expand the independently labelled unsupported-answer sample so that supported-column sensitivity can be bounded with a useful interval rather than a wide ceiling.

- Repeat the compression comparison with multiple generator and judge families, including non-Gemini tokenizers and a genuinely natural-Bangla evaluation set.

- Replace item-level removal labels with span-level evidence-removal checks and audit every “clean” item before using it as an unanswerable test.

- Design compressors that optimize answer-evidence retention under the actual generator tokenizer, rather than a proxy sentence score, and test whether the M1/M2 difference survives that change.

- Run a same-scale, double-coded annotation study for correctness, support, and abstention so that chance-corrected agreement is defined rather than approximated by a crosswalk.

- Pre-register the cost/accuracy trade-off and report both list-price and free-tier quota consumption, so that “free” claims are tied to a specific budget regime.

## 9. Conclusion

Bangla RAG pays a tokenizer-dependent context tax: the same content required 1.21x to 5.13x as many tokens as English in the tokenizers tested. In a frozen 418-item benchmark, a 512-token extractive compressor matched dense top-5 strict accuracy while cutting mean prompt tokens by half, and it was cheaper at list price, although free-tier billing was zero. The apparent M1 advantage over M2 on the test split did not replicate on a larger held-out retrieval evaluation. Abstention looked strong on 15 hand-written unanswerables but weaker on removal-based items, 23.3% of which leaked in the clean audit sample. The judge agreed with supported labels but detected only 8.3% of pooled human-unsupported rows, leaving supported-column sensitivity too imprecise to bound below roughly 12%. The contribution is therefore a careful measurement of a real efficiency gain, together with explicit limits on what the accuracy, abstention, and judge results can support in the current evidence set.

## 10. References

Ahia, O., Kumar, S., Gonen, H., Kasai, J., Mortensen, D. R., Smith, N. A., and Tsvetkov, Y. (2023). Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models. arXiv:2305.13707.

Ahmad, A., Adiba, L., Rasul, N., Laskar, M. T. R., and Ahmed, S. (2025). bnContextQA: Benchmarking Long-Context Question Answering and Challenges in Bangla. In Proceedings of the Second Workshop on Bangla Language Processing (BLP-2025), pages 357–365. https://doi.org/10.18653/v1/2025.banglalp-1.29

Bhattacharjee, A., Hasan, T., Ahmad, W. U., K. Samin, Islam, M. S., Iqbal, A., Rahman, M. S., and Shahriyar, R. (2022). BanglaBERT: Language Model Pretraining and Benchmarks for Low-Resource Language Understanding Evaluation in Bangla. In Findings of the Association for Computational Linguistics: NAACL 2022, pages 1318–1327. https://doi.org/10.18653/v1/2022.findings-naacl.98

Bhattacharjee, A., Hasan, T., Ahmad, W. U., and Shahriyar, R. (2023). BanglaNLG and BanglaT5: Benchmarks and Resources for Evaluating Low-Resource Natural Language Generation in Bangla. In Findings of the Association for Computational Linguistics: EACL 2023, pages 726–735. https://doi.org/10.18653/v1/2023.findings-eacl.54

Clark, J. H., Choi, E., Collins, M., Garrette, D., Kwiatkowski, T., Nikolaev, V., and Palomaki, J. (2020). TyDi QA: A Benchmark for Information-Seeking Question Answering in Typologically Diverse Languages. Transactions of the Association for Computational Linguistics, 8:453–479. https://doi.org/10.1162/tacl_a_00324

Cormack, G. V., Clarke, C. L. A., and Büttcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. In Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval, pages 758–759. https://doi.org/10.1145/1571941.1572114

Ekram, S. M. S., Rahman, A. A., Altaf, M. S., Islam, M. S., Rahman, M. M., Rahman, M. M., Hossain, M. A., and Kamal, A. R. M. (2022). BanglaRQA: A Benchmark Dataset for Under-resourced Bangla Language Reading Comprehension-based Question Answering with Diverse Question-Answer Types. In Findings of the Association for Computational Linguistics: EMNLP 2022, pages 2518–2532. https://doi.org/10.18653/v1/2022.findings-emnlp.186

Es, S., James, J., Espinosa-Anke, L., and Schockaert, S. (2023). Ragas: Automated Evaluation of Retrieval Augmented Generation. arXiv:2309.15217.

Eyasir, A., Ahmed, T., and Ibrahim, M. (2026). NCTB-QA: A Large-Scale Bangla Educational Question Answering Dataset and Benchmarking Performance. arXiv:2603.05462.

Ipa, A. S., Rony, M. A. T., and Islam, M. S. (2025). Empowering Low-Resource Languages: TraSe Architecture for Enhanced Retrieval-Augmented Generation in Bangla. In Proceedings of the Workshop on Language Models for Underserved Communities (LM4UC 2025), pages 8–15. https://doi.org/10.18653/v1/2025.lm4uc-1.2

Jiang, H., Wu, Q., Lin, C.-Y., Yang, Y., and Qiu, L. (2023). LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models. arXiv:2310.05736.

Karpukhin, V., Oğuz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., and Yih, W.-t. (2020). Dense Passage Retrieval for Open-Domain Question Answering. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), pages 6769–6781. https://doi.org/10.18653/v1/2020.emnlp-main.550

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., and Kiela, D. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. In Advances in Neural Information Processing Systems 33 (NeurIPS 2020). arXiv:2005.11401.

Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., and Liang, P. (2024). Lost in the Middle: How Language Models Use Long Contexts. Transactions of the Association for Computational Linguistics, 12:157–173. https://doi.org/10.1162/tacl_a_00638

Petrov, A., La Malfa, E., Torr, P. H. S., and Bibi, A. (2023). Language Model Tokenizers Introduce Unfairness Between Languages. In Advances in Neural Information Processing Systems 36 (NeurIPS 2023). arXiv:2305.15425.

Rajpurkar, P., Jia, R., and Liang, P. (2018). Know What You Don't Know: Unanswerable Questions for SQuAD. In Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers), pages 784–789. https://doi.org/10.18653/v1/P18-2124

Shafayat, S., Hasan, H. M. Q., Mahim, M. R. C., Putri, R. A., Thorne, J., and Oh, A. (2024). BEnQA: A Question Answering Benchmark for Bengali and English. In Findings of the Association for Computational Linguistics: ACL 2024, pages 1158–1177. https://doi.org/10.18653/v1/2024.findings-acl.68

Sultana, S., Muna, S. S., Samarukh, M. Z., Abrar, A., and Chowdhury, T. M. (2025). BanglaMedQA and BanglaMMedBench: Evaluating Retrieval-Augmented Generation Strategies for Bangla Biomedical Question Answering. arXiv:2511.04560.

Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., and Wei, F. (2024). Multilingual E5 Text Embeddings: A Technical Report. arXiv:2402.05672.

Xu, F., Shi, W., and Choi, E. (2023). RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation. arXiv:2310.04408.

Zhang, X., Thakur, N., Ogundepo, O., Kamalloo, E., Alfonso-Hermelo, D., Li, X., Liu, Q., Rezagholizadeh, M., and Lin, J. (2023). Making a MIRACL: Multilingual Information Retrieval Across a Continuum of Languages. Transactions of the Association for Computational Linguistics, 11:1114–1131. arXiv:2210.09984.

Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., and Stoica, I. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. In Advances in Neural Information Processing Systems 36 (NeurIPS 2023), Datasets and Benchmarks Track. arXiv:2306.05685.

## Footnotes for figures and tables

[^f1]: Asset: paper_draft/figures/F1.png (corrected label layout). Source ledger: paper_assets/sources.csv (F1). Underlying files: results/final_plan/final_run_config.json; bangla-rag/data/splits_v3b/manifest.json; bangla-rag/results/final_build/dataset_stats.json.

[^t1]: Asset: paper_assets/tables/T1.csv. Underlying files: bangla-rag/results/final_build/dataset_stats.json; bangla-rag/data/splits_v3b/manifest.json.

[^f10]: Asset: paper_assets/figures/F10.png. Source: paper_assets/tables/T1.csv, rows 2-26.

[^t9]: Asset: paper_assets/tables/T9.csv. Underlying file: bangla-rag/results/final_build/manifest.json, $.audit_vs_human.

[^f2]: Asset: paper_assets/figures/F2.png. Source: bangla-rag/results/phase1_fertility_summary.csv, rows 2-4, columns mean_ratio_per_sentence,corpus_ratio; n=997 sentences.

[^t2]: Asset: paper_assets/tables/T2.csv. Underlying file: bangla-rag/results/phase3_dense_metrics.csv.

[^f3]: Asset: paper_assets/figures/F3.png. Source: paper_assets/tables/T2.csv, rows 2-7.

[^f4]: Asset: paper_draft/figures/F4.png (corrected legend). Source: bangla-rag/results/phase4_results_all.csv, rows 2-33, columns mean_o200k_tokens,gold_passage_retention.

[^t3]: Asset: paper_assets/tables/T3.csv. Underlying source: results/final_analysis/per_arm_metrics.csv, rows 2-29.

[^f5]: Asset: paper_assets/figures/F5.png. Source: paper_assets/tables/T3.csv, rows 2 and 11.

[^t4]: Asset: paper_assets/tables/T4.csv. Underlying source: results/final_analysis/followup3/holm_paired_tests.csv.

[^f8]: Asset: paper_assets/figures/F8.png. Source: paper_assets/tables/T4.csv, rows 2-7.

[^t8]: Asset: paper_assets/tables/T8.csv. Underlying source: results/final_analysis/followup2/cost_table.csv.

[^f6]: Asset: paper_assets/figures/F6.png. Source: results/final_analysis/per_arm_metrics.csv, rows 2-29; outcome decomposition over 224 answerable test items.

[^f7]: Asset: paper_assets/figures/F7.png. Source: results/final_analysis/per_arm_metrics.csv, rows 26-29; hand-written unanswerable n=15 and removal-based n=36.

[^t6]: Asset: paper_assets/tables/T6.csv. Underlying source: results/final_analysis/followup2/removal_gold_analysis.csv.

[^t7]: Asset: paper_assets/tables/T7.csv. Underlying source: results/final_analysis/followup/error_rules_counts.csv.

[^t5]: Asset: paper_assets/tables/T5.csv. Underlying sources: results/final_analysis/followup4/supported_agreement.csv; results/final_analysis/followup4/unsupported_summary.csv; results/final_analysis/followup2/judge_validation_denominators.csv.

[^f9]: Asset: paper_draft/figures/F9.png (corrected tick labels). Source: paper_assets/tables/T5.csv and results/judge_validation/model_judge_v1/confusion_v3_report.json.
