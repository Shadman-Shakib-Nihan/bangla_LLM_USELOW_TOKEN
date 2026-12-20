# Phase D: both judges

Frozen = gemini-3.5-flash-lite; second = openai/gpt-oss-120b (Groq via OpenRouter). 95% item-level bootstrap, seed 20261110, 10,000 resamples.

## Arms
| Arm | Strict, frozen | Strict, second | Abstention (paper), frozen | Abstention (paper), second |
|---|---|---|---|---|
| C0 | 47.3% (106/224) [41.1, 54.0] | 39.3% (88/224) [33.0, 45.5] | 3.9% (2/51) [0.0, 9.8] | 3.9% (2/51) [0.0, 9.8] |
| dense_top5_C1 | 80.8% (181/224) [75.4, 85.7] | 79.9% (179/224) [74.6, 84.8] | 66.7% (34/51) [52.9, 78.4] | 66.7% (34/51) [52.9, 78.4] |
| M1_B512 | 80.8% (181/224) [75.4, 85.7] | 79.5% (178/224) [74.1, 84.4] | 76.5% (39/51) [64.7, 88.2] | 76.5% (39/51) [64.7, 88.2] |
| RawTrunc_B512 | 80.4% (180/224) [75.0, 85.3] | 79.0% (177/224) [73.7, 84.4] | n/a | n/a |
| M2_B512 | 74.6% (167/224) [68.8, 79.9] | 73.7% (165/224) [67.9, 79.0] | 64.7% (33/51) [51.0, 78.4] | 64.7% (33/51) [51.0, 78.4] |
| M3_BGERerank_B512 | 82.1% (184/224) [76.8, 87.1] | 80.8% (181/224) [75.4, 85.7] | 62.7% (32/51) [49.0, 76.5] | 62.7% (32/51) [49.0, 76.5] |
| M4_LLMLingua2_B512 | 61.2% (137/224) [54.9, 67.4] | 58.9% (132/224) [52.7, 65.2] | 70.6% (36/51) [56.9, 82.4] | 70.6% (36/51) [56.9, 82.4] |

## family1_strict
| Contrast (pp) | Frozen | Holm p | Second | Holm p |
|---|---|---|---|---|
| M1_B512 - dense_top5_C1 | +0.00 [-3.12, +3.12] | 1.000 | -0.45 [-4.02, +3.12] | 1.000 |
| M1_B512 - M2_B512 | +6.25 [+1.34, +11.16] | 0.069 | +5.80 [+0.89, +10.71] | 0.086 |
| M1_B512 - M3_BGERerank_B512 | -1.34 [-5.36, +2.68] | 1.000 | -1.34 [-5.36, +2.68] | 1.000 |
| M1_B512 - M4_LLMLingua2_B512 | +19.64 [+13.84, +25.45] | <0.001 | +20.54 [+14.73, +26.34] | <0.001 |
| M1_B512 - RawTrunc_B512 | +0.45 [+0.00, +1.34] | 1.000 | +0.45 [+0.00, +1.34] | 1.000 |

## C0_family_strict
| Contrast (pp) | Frozen | Holm p | Second | Holm p |
|---|---|---|---|---|
| dense_top5_C1 - C0 | +33.48 [+25.45, +41.52] | <0.001 | +40.62 [+32.59, +48.66] | <0.001 |
| M1_B512 - C0 | +33.48 [+25.89, +41.07] | <0.001 | +40.18 [+32.59, +47.77] | <0.001 |
| M2_B512 - C0 | +27.23 [+19.20, +35.27] | <0.001 | +34.38 [+26.34, +42.41] | <0.001 |

## family2_abstention_paper
| Contrast (pp) | Frozen | Holm p | Second | Holm p |
|---|---|---|---|---|
| M1_B512 - dense_top5_C1 | +9.80 [+1.96, +19.61] | 0.039 | +9.80 [+1.96, +17.65] | 0.042 |
| M1_B512 - M2_B512 | +11.76 [+1.96, +21.57] | 0.065 | +11.76 [+1.96, +21.57] | 0.065 |
| M1_B512 - M3_BGERerank_B512 | +13.73 [+3.92, +25.49] | 0.039 | +13.73 [+3.92, +25.49] | 0.042 |
| M1_B512 - M4_LLMLingua2_B512 | +5.88 [-3.92, +15.69] | 0.327 | +5.88 [-3.92, +15.69] | 0.327 |

## family2_any_abstention
| Contrast (pp) | Frozen | Holm p | Second | Holm p |
|---|---|---|---|---|
| M1_B512 - dense_top5_C1 | +9.80 [+1.96, +19.61] | 0.039 | +11.76 [+3.92, +21.57] | 0.013 |
| M1_B512 - M2_B512 | +11.76 [+1.96, +21.57] | 0.065 | +13.73 [+3.92, +25.49] | 0.037 |
| M1_B512 - M3_BGERerank_B512 | +13.73 [+3.92, +25.49] | 0.039 | +13.73 [+3.92, +25.49] | 0.037 |
| M1_B512 - M4_LLMLingua2_B512 | +5.88 [-3.92, +15.69] | 0.327 | +5.88 [-3.92, +15.69] | 0.327 |

## family2_abstain_appropriate_only
| Contrast (pp) | Frozen | Holm p | Second | Holm p |
|---|---|---|---|---|
| M1_B512 - dense_top5_C1 | +11.76 [+3.92, +21.57] | 0.008 | +13.73 [+3.92, +25.49] | 0.044 |
| M1_B512 - M2_B512 | +11.76 [+0.00, +23.53] | 0.130 | +13.73 [+1.96, +25.49] | 0.069 |
| M1_B512 - M3_BGERerank_B512 | +17.65 [+5.88, +29.41] | 0.010 | +17.65 [+5.88, +31.37] | 0.035 |
| M1_B512 - M4_LLMLingua2_B512 | +5.88 [-3.92, +15.69] | 0.331 | +11.76 [+0.00, +23.53] | 0.069 |

## Agreement between judges (agree/n, kappa)
| Arm | strict | abstained_all_items | abstention_paper_unanswerable | abstain_appropriate_unanswerable | correct_4way |
|---|---|---|---|---|---|
| C0 | 202/224 (90.2%), 0.801 | 274/275 (99.6%), 0.855 | 51/51 (100.0%), 1.000 | 51/51 (100.0%), 1.000 | 242/275 (88.0%), 0.794 |
| dense_top5_C1 | 216/224 (96.4%), 0.887 | 272/275 (98.9%), 0.970 | 49/51 (96.1%), 0.912 | 46/51 (90.2%), 0.816 | 259/275 (94.2%), 0.873 |
| M1_B512 | 215/224 (96.0%), 0.874 | 275/275 (100.0%), 1.000 | 51/51 (100.0%), 1.000 | 49/51 (96.1%), 0.906 | 265/275 (96.4%), 0.923 |
| RawTrunc_B512 | 215/224 (96.0%), 0.876 | 224/224 (100.0%), 1.000 | n/a | n/a | 214/224 (95.5%), 0.869 |
| M2_B512 | 216/224 (96.4%), 0.907 | 273/275 (99.3%), 0.982 | 51/51 (100.0%), 1.000 | 48/51 (94.1%), 0.886 | 259/275 (94.2%), 0.886 |
| M3_BGERerank_B512 | 211/224 (94.2%), 0.808 | 274/275 (99.6%), 0.989 | 51/51 (100.0%), 1.000 | 49/51 (96.1%), 0.929 | 256/275 (93.1%), 0.847 |
| M4_LLMLingua2_B512 | 213/224 (95.1%), 0.898 | 275/275 (100.0%), 1.000 | 51/51 (100.0%), 1.000 | 48/51 (94.1%), 0.883 | 260/275 (94.5%), 0.908 |
| all | 1488/1568 (94.9%), 0.875 | 1867/1874 (99.6%), 0.989 | 304/306 (99.3%), 0.987 | 291/306 (95.1%), 0.910 | 1755/1874 (93.6%), 0.883 |

## repeat_129: direct Groq vs OpenRouter
| Label, subset | Flips | Rate [Wilson 95%] | Kappa |
|---|---|---|---|
| correct|all | 3/129 | 2.3% [0.8, 6.6] | 0.965 |
| correct|abstaining | 0/22 | 0.0% [0.0, 14.9] | undefined |
| correct|abstaining_unanswerable | 0/7 | 0.0% [0.0, 35.4] | undefined |
| supported|all | 3/129 | 2.3% [0.8, 6.6] | 0.954 |
| supported|abstaining | 0/22 | 0.0% [0.0, 14.9] | undefined |
| supported|abstaining_unanswerable | 0/7 | 0.0% [0.0, 35.4] | undefined |
| abstain_appropriate|all | 0/129 | 0.0% [0.0, 2.9] | 1.000 |
| abstain_appropriate|abstaining | 0/22 | 0.0% [0.0, 14.9] | undefined |
| abstain_appropriate|abstaining_unanswerable | 0/7 | 0.0% [0.0, 35.4] | undefined |
| metric:strict | 1/105 |  | |
| metric:abstention_paper | 0/24 |  | |

## repeat_199_incl_dry_run: direct Groq vs OpenRouter
| Label, subset | Flips | Rate [Wilson 95%] | Kappa |
|---|---|---|---|
| correct|all | 3/199 | 1.5% [0.5, 4.3] | 0.976 |
| correct|abstaining | 0/38 | 0.0% [0.0, 9.2] | undefined |
| correct|abstaining_unanswerable | 0/17 | 0.0% [0.0, 18.4] | undefined |
| supported|all | 3/199 | 1.5% [0.5, 4.3] | 0.970 |
| supported|abstaining | 0/38 | 0.0% [0.0, 9.2] | undefined |
| supported|abstaining_unanswerable | 0/17 | 0.0% [0.0, 18.4] | undefined |
| abstain_appropriate|all | 2/199 | 1.0% [0.3, 3.6] | 0.968 |
| abstain_appropriate|abstaining | 2/38 | 5.3% [1.5, 17.3] | 0.771 |
| abstain_appropriate|abstaining_unanswerable | 2/17 | 11.8% [3.3, 34.3] | 0.605 |
| metric:strict | 1/160 |  | |
| metric:abstention_paper | 0/39 |  | |

## Other
- RawTrunc vs M1: {'n': 224, 'identical_prompt_to_M1': 200, 'identical_context': 200, 'identical_answer': 222}
- Significance changes (frozen, second): [('family2_any_abstention', 'M1_B512 - M2_B512', 'ns', 'sig+')]
- Cost: {'calls': 1608, 'tokens': 2279664, 'usd': 0.8520031, 'first': '2026-12-20T18:30:16.767966+00:00', 'last': '2026-12-20T19:09:25.965532+00:00', 'failures': 0}
- 129 pairs, strict yes: {'C0': {'groq': 6, 'openrouter': 6, 'n': 26}, 'dense_top5_C1': {'groq': 18, 'openrouter': 18, 'n': 28}, 'M1_B512': {'groq': 18, 'openrouter': 18, 'n': 26}, 'M2_B512': {'groq': 15, 'openrouter': 14, 'n': 25}}
