# Draft replacement text for "manuscripts 15.pdf" (not applied)
Second-judge p-values use this manuscript's own primary family (M1 − dense, M1 − M2, and dense, M1 and M2 − C0) and its four-contrast sensitivity family.

## Abstract
REPLACE "On our Bangla benchmark, the cut was enough: at 512 tokens it matched full top-5 context with half the prompt tokens, and neither sentence selection nor LLMLingua-2 beat it."
WITH "On our Bangla test split, the cut was enough: at 512 tokens it matched the accuracy of full top-5 context with half the prompt tokens, and neither sentence selection nor LLMLingua-2 beat it. On 1,390 held-out questions, however, it kept the answer evidence less often than full context (76.6% vs. 87.2%)."

## Section 3.4, held-out setup
ADD after "each arm is applied unchanged at each budget": "dense top-5 is included as the uncompressed reference, and M3 and M4 are applied at B = 512 only"

## Section 3.4, run dates and access (reproducibility)
REPLACE "and Qwen3.8-27B and gpt-oss-120b through the Groq API; all generation and judging runs took place between 24 November and 11 December 2026."
WITH "and Qwen3.8-27B through the Groq API. The gpt-oss-120b judge was accessed through the Groq API for the 200-answer sample and, for the full re-judging (Section 3.5), through OpenRouter with Groq as the only permitted provider. Generation and the original judging runs took place between 24 November and 11 December 2026, and the full re-judging on 20 December 2026 (UTC). The re-judging used temperature 0, a fixed seed (20261110) and low reasoning effort, but the provider does not guarantee identical outputs. In 199 judgments repeated across the two access routes, the correctness label changed in 3 (1.5%, 95% CI [0.5, 4.3])."

## Section 3.5, second judge
ADD after the description of the 200-answer sample: "The same judge then labelled all 1,874 Gemini answers at the main comparison setting: seven conditions on the 224 answerable items and six on the 51 unanswerable items, because RawTrunc was not run on the latter. It used the frozen judge prompt with the same inputs, which do not name the arm. The primary and sensitivity families were recomputed with these labels, with Holm adjustment applied separately for each judge. Intervals for agreement on the full set resample items, because each item contributes up to seven answers."

## Section 4.3, held-out paragraph
REPLACE from "The M1–M2 gap on the test split should not be read" to the end of the paragraph
WITH "The held-out questions qualify the test-split result in two ways (Table 7). First, full context kept the gold string more often than truncation. Answer-evidence recall was 87.2% for dense top-5 and 76.6% for M1 at 512 tokens, a paired difference of −10.6 pp for M1 (CI [−12.2, −9.0]), compared with −2.2 pp on the test split (86.2% vs. 88.4%). Reranking kept most of this evidence (M3 85.6%; M1 − M3 −9.0 pp, CI [−10.7, −7.3]), whereas LLMLingua-2 kept less (M4 64.5%; M1 − M4 +12.1 pp, CI [9.6, 14.5]). Second, M1 and M2 were nearly identical at every budget (Figure 6b; −0.3 pp at 512 tokens, CI [−2.7, 2.0]), so the M1–M2 accuracy gap may be specific to the 224 test items; Section 4.4 shows where M2 lost evidence on them. No answers were generated for the held-out questions, so these figures measure evidence retention, not accuracy."

## Table 7, held-out recall at B = 512 (Wilson 95% CI, n = 1,390)
Dense top-5 (no budget) 87.2 [85.3, 88.8]; M1 76.6 [74.3, 78.8]; M2 76.9 [74.6, 79.0]; M3 85.6 [83.7, 87.4]; M4 64.5 [62.0, 67.0]

## Section 4.4, position paragraph
REPLACE "Corpora in which answers lie deeper in the ranked list were not tested; reranking or selection may compare more favourably there."
WITH "In the held-out questions answers lie deeper: the median offset was 89.5 tokens, and 11.9% of the gold strings found in the dense top-5 context (144 of 1,212) began at or after token 512, against 2.0% (4 of 198) on the test split (offsets counted as in Figure 9a). M3 kept more evidence than M1 there (Section 4.3), but accuracy was not measured."

## Section 4.6, second judge on all answers
ADD after the first paragraph: "On all 1,874 Gemini answers, the two judges gave the same four-way label to 1,755 (93.6%, CI [91.9, 95.3]; κ = 0.883 [0.852, 0.912]). On the answerable items they agreed on the strict decision for 1,488 of 1,568 answers (94.9%, CI [93.0, 96.6]; κ = 0.875 [0.830, 0.916]). The independent judge was stricter in every arm, most clearly for C0 (39.3% vs. 47.3%), while the context arms fell by 0.9 to 2.2 pp. The primary contrasts led to the same conclusions: M1 − dense top-5 was −0.4 pp ([−4.0, 3.1], Holm-adjusted p = 0.90), M1 − M2 was +5.8 pp ([0.9, 10.7], p = 0.043), and dense top-5, M1 and M2 exceeded C0 by 40.6, 40.2 and 34.4 pp (all p ≤ 0.001). In the sensitivity family, M1 − M2 again fell just short of significance (p = 0.065; 0.052 under the frozen judge). M3 − M1 was +1.3 pp ([−2.7, 5.4]) and M1 − M4 was +20.5 pp ([14.7, 26.3])."

## Section 5.1
REPLACE "On this benchmark, truncation was enough at 512 tokens."
WITH "On the test split, truncation was enough at 512 tokens."
ADD at the end of the first paragraph: "The result depends on where answers occur. On the held-out questions, where they lie deeper in the ranked list, the same cut kept the gold string 10.6 pp less often than full context, while reranking (M3) kept it 1.6 pp less often than full context (85.6% vs. 87.2%). Truncation is therefore the control a compressor must beat, not a guarantee that full context can be dropped without loss."

## Section 5.3
REPLACE "and with an independent judge in 190 of 200" WITH "and with an independent judge in 1,488 of 1,568 cases on the full set of answerable items"
REPLACE "answers tend to occur early (median offset 40.5 tokens)" WITH "answers in the test split occur early (median offset 40.5 tokens, against 89.5 in the held-out questions)"

## Section 6
REPLACE "Truncation matched full top-5 context within about 3 percentage points at half the prompt tokens,"
WITH "On the test split, truncation matched the accuracy of full top-5 context within about 3 percentage points at half the prompt tokens, although on held-out questions it kept the answer evidence less often (76.6% vs. 87.2%);"
REPLACE "Testing corpora in which answers lie deeper in the ranked list would show" WITH "Measuring accuracy where answers lie deeper in the ranked list would show"
