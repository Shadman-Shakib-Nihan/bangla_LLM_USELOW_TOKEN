# Patch list for Token-Constrained_BanglaRAG_v5_submission.docx

SUPERSEDED BASE: the target is now the Information-format manuscript (manuscripts_15). Locations below refer to the old docx and still need re-mapping. Tests are reported only for the five-contrast strict-accuracy family; all other contrasts carry intervals only.

Nothing in the manuscript was edited. Second-judge numbers come from phase_d.md (all 1,874 pairs judged). No numbers are pending; the locations need re-mapping.

## Abstract
1. OLD: "M1_B512 75.4% vs. dense_top5 77.6% paired strict accuracy (paired n=223; ITT 77.2% at n=224) with higher abstention (76.5% vs. 72.5%)"
   NEW: "M1_B512 75.0% vs. dense_top5 76.7% strict accuracy (dense_top5 n=223; ITT 76.3% at n=224) with abstention of 78.4% vs. 74.5%"
2. OLD: "improving unanswerable abstention from 66.7% to 76.5% (lowering unanswerable hallucination from 33.3% to 23.5%)"
   NEW: same, then add "(+9.80 pp, 95% CI [+1.96, +19.61])"
3. ADD: "On 1,390 held-out questions, M1_B512 retained the answer evidence less often than dense_top5 (76.6% vs. 87.2%)."

## Section 3.2
4. OLD: "Frozen judge: gemini-2.5-flash-lite with frozen prompt results/final_run/judge_prompt_FROZEN.md (SHA ...), seed=20261110"
   NEW: "Frozen judge: gemini-3.5-flash-lite with frozen prompt results/judge_validation/model_judge_v1/judge_prompt_FROZEN.md (SHA ...), API seed 20261112, temperature 0"
   SOURCE: frozen_prompt.json (model), judge_config.json and final_run_config.json (model and api_seed), and the saved judgment records. Seed 20261110 is the bootstrap seed and the generation seed in the revision runs.
5. OLD: "Family 2 (m=5)"   NEW: "Family 2 (m=4; RawTrunc_B512 has no unanswerable generations)"
6. OLD: "(n=1,390; per-item paired vectors not fully materialized in cache for all arms, so family reported with aggregate rates and available paired tests only)"   NEW: "(n=1,390)"

## Section 4.1
7. OLD: "M1−M4 +19.64 pp [14.29,25.45]"   NEW: "M1−M4 +19.64 pp [13.84,25.45]" (Holm p=0.0005 unchanged)
8. ADD: "RawTrunc_B512 and M1_B512 have identical contexts and answers on 200 of the 224 answerable items, so their small difference is largely built in."

## Figure 3
9. Replace with corrected/fig3_corrected.png. Panel A, M1−dense: OLD -3.66 pp [-8.54, 0.00], Holm p=0.263 (82 items); NEW 0.00 pp [-3.12, +3.12], Holm p=1.00 (224 items). Row labels fixed: the old figure had five points and four labels, shifted by one.
10. Panel B: OLD "per-item unavailable"; NEW M1−dense -10.58 [-12.23, -8.99], M1−M2 -0.29 [-2.66, +2.01], M1−M3 -8.99 [-10.72, -7.27], M1−M4 +12.09 [+9.57, +14.53].
11. Caption: delete "; per-item paired vectors not fully materialized for all arms".

## Section 4.2
12. ADD: "Paired differences in abstention for M1_B512 were +9.80 pp vs. dense_top5 [+1.96, +19.61], +11.76 pp vs. M2 [+1.96, +21.57], +13.73 pp vs. M3 [+3.92, +25.49] and +5.88 pp vs. M4 [-3.92, +15.69]. An item counts as an abstention if the judge labels the answer 'abstained' or labels abstaining as appropriate."

## Section 4.3
13. OLD: "M1_B512 reaches 75.4% strict / 80.4% lenient answerable accuracy with 76.5% unanswerable abstention. dense_top5 reaches 77.6% strict / 81.2% lenient ... with 72.5% abstention."
    NEW: "M1_B512 reaches 75.0% strict / 79.0% lenient ... with 78.4% ... dense_top5 reaches 76.7% strict / 80.3% lenient ... with 74.5% abstention."
14. OLD: "M1−dense_top5 strict delta is −2.24 pp (95% CI [−7.17, +2.69], Holm p=0.315)"   NEW: "−1.79 pp [−4.93, +1.35], Holm p=0.316"
15. OLD: "M1−M2 is +6.25 pp [1.79,11.16], Holm p=0.0164"   NEW: "+7.59 pp [2.23,12.95], Holm p=0.012"
16. OLD: "M1−C0 is +47.77 pp [40.63,54.46], Holm p=0.0003"   NEW: "+60.71 pp [53.57,67.41], Holm p=0.0003"
17. OLD: "Under ITT, dense_top5 strict accuracy is 77.2% (173/224)"   NEW: "76.3% (171/224)"

## Qwen table (captioned Table 3, Part B)
18. Replace every Qwen strict, lenient, abstention and hallucination cell with corrected/qwen_table_corrected.md. Token columns do not change. Largest change, C0: strict 27.7% -> 14.3%, lenient 32.6% -> 18.3%, abstention 35.3% -> 58.8%.

## Figure 7
19. Replace with corrected/fig7_corrected.png. All Qwen points move; the Gemini points do not.

## Section 5.1
20. OLD: "M1 preserves the same answerable strict accuracy at roughly half the prompt tokens and improves abstention on unanswerable questions."
    NEW: same, then add "On held-out questions, however, it retains the answer evidence less often than dense top-5 (−10.58 pp) and the M3 reranker (−8.99 pp)."

## Section 5.2 (limitations)
21. ADD: "Gold answers appear earlier in the dense top-5 context for the test items than for the held-out items (median offset 40.5 vs. 89.5 o200k tokens, among items whose context contains the gold string; offset rule as in Figure 9a)."

## Section 5.3 (reproducibility)
22. ADD: "The second judge (openai/gpt-oss-120b) was served by Groq through OpenRouter, with provider fallbacks disabled, temperature 0, a fixed seed (20261110) and low reasoning effort. The provider accepts the seed but does not guarantee identical outputs. Across 199 judgments repeated on a direct Groq connection and through OpenRouter, the correctness label changed on 3 (1.5%, 95% CI [0.5, 4.3]), the support label on 3 (1.5% [0.5, 4.3]) and the abstention-appropriateness label on 2 (1.0% [0.3, 3.6]). The provider's quantization is listed as unknown."
    BREAKDOWN: 129 earlier pairs: correct 3/129 (2.3% [0.8, 6.6]), supported 3/129 (2.3% [0.8, 6.6]), abstain_appropriate 0/129 (0.0% [0.0, 2.9]). 70 dry-run pairs: 0, 0 and 2. Of the 199 repeated pairs, 38 are abstaining answers, 17 of them on unanswerable items. Both abstain_appropriate changes fall in those 17, so the rate is 2/38 (5.3% [1.5, 17.3]) among all abstaining answers and 2/17 (11.8% [3.3, 34.3]) among abstaining answers to unanswerable items.
23. Point the reader to the corrected numbers file once it is adopted in place of manuscript_numbers_master.json.

## Second judge (new text)
24. Section 3.2, ADD: "As a robustness check, all 1,874 answers at B=512 (seven arms) were re-judged by openai/gpt-oss-120b with the same frozen prompt."
25. Section 4.1, ADD: "The second judge agreed with the frozen judge on strict correctness for 94.9% of answers to answerable questions (1,488/1,568, seven arms x 224; Cohen's kappa 0.875) and on whether the answer was an abstention for 99.6% of all answers (1,867/1,874, seven arms x 224 plus six arms x 51; kappa 0.989). It was stricter overall, most visibly for C0 (39.3% vs. 47.3%). No primary contrast changed in significance: M1−dense_top5 −0.45 pp [−4.02, +3.12], Holm p=1.00; M1−M2 +5.80 [+0.89, +10.71], p=0.086; M1−M3 −1.34 [−5.36, +2.68], p=1.00; M1−M4 +20.54 [+14.73, +26.34], p<0.001; M1−RawTrunc +0.45 [0.00, +1.34], p=1.00."
26. Section 4.1, ADD (separate C0 family, frozen / second judge): dense_top5−C0 +33.48 [+25.45, +41.52] / +40.62 [+32.59, +48.66] pp; M1−C0 +33.48 [+25.89, +41.07] / +40.18 [+32.59, +47.77] pp; M2−C0 +27.23 [+19.20, +35.27] / +34.38 [+26.34, +42.41] pp. Intervals only.
27. Section 4.2, ADD: "Under the second judge the abstention differences were the same: +9.80 pp vs. dense_top5 [+1.96, +17.65], +11.76 pp vs. M2 [+1.96, +21.57], +13.73 pp vs. M3 [+3.92, +25.49] and +5.88 pp vs. M4 [-3.92, +15.69]."
28. Section 5.2, ADD: "Two automatic judges agreeing does not replace human validation, and with 51 unanswerable items the abstention differences are imprecisely estimated."
