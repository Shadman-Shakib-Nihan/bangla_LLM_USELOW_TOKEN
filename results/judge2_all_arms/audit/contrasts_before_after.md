| Family | Contrast | Status | n before | Before (pp) | Holm p | n after | Counts | After (pp) | Raw p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 strict accuracy | M1_B512 − dense_top5_C1 | CHANGED (sample) | 82 | -3.66 [-8.54, +0.00] | 0.263 | 224 | 181 vs 181 | +0.00 [-3.12, +3.12] | 1.000 | 1.000 |
| 1 strict accuracy | M1_B512 − M2_B512 | same estimate; resampling noise only | 224 | +6.25 [+1.34, +11.61] | 0.067 | 224 | 181 vs 167 | +6.25 [+1.34, +11.16] | 0.017 | 0.069 |
| 1 strict accuracy | M1_B512 − M3_BGERerank_B512 | same estimate; resampling noise only | 224 | -1.34 [-5.36, +2.68] | 1.000 | 224 | 181 vs 184 | -1.34 [-5.36, +2.68] | 0.574 | 1.000 |
| 1 strict accuracy | M1_B512 − M4_LLMLingua2_B512 | unchanged | 224 | +19.64 [+13.84, +25.45] | <0.001 | 224 | 181 vs 137 | +19.64 [+13.84, +25.45] | <0.001 | <0.001 |
| 1 strict accuracy | M1_B512 − RawTrunc_B512 | same estimate; resampling noise only | 224 | +0.45 [+0.00, +1.34] | 1.000 | 224 | 181 vs 180 | +0.45 [+0.00, +1.34] | 0.733 | 1.000 |
| 2 abstention | M1_B512 − dense_top5_C1 | CHANGED (sample) | 18 | +11.11 [+0.00, +27.78] | 0.965 | 51 | 39 vs 34 | +9.80 [+1.96, +19.61] | 0.010 | 0.039 |
| 2 abstention | M1_B512 − M2_B512 | CHANGED (sample) | 18 | +5.56 [+0.00, +16.67] | 1.000 | 51 | 39 vs 33 | +11.76 [+1.96, +21.57] | 0.033 | 0.065 |
| 2 abstention | M1_B512 − M3_BGERerank_B512 | CHANGED (sample) | 18 | +0.00 [-16.67, +16.67] | 1.000 | 51 | 39 vs 32 | +13.73 [+3.92, +25.49] | 0.012 | 0.039 |
| 2 abstention | M1_B512 − M4_LLMLingua2_B512 | CHANGED (sample) | 18 | +0.00 [-16.67, +16.67] | 1.000 | 51 | 39 vs 36 | +5.88 [-3.92, +15.69] | 0.327 | 0.327 |
| 2 abstention | M1_B512 − RawTrunc_B512 | cannot compute (no generations) |  | n/a |  | 0 | None vs None | n/a |  |  |
| 3 held-out recall | M1_B512 − dense_top5 | ADDED (was missing) |  | n/a |  | 1390 | 1065 vs 1212 | -10.58 [-12.23, -8.99] | <0.001 | <0.001 |
| 3 held-out recall | M1_B512 − M2_B512 | ADDED (was missing) |  | n/a |  | 1390 | 1065 vs 1069 | -0.29 [-2.66, +2.01] | 0.841 | 0.841 |
| 3 held-out recall | M1_B512 − M3_BGERerank_B512 | ADDED (was missing) |  | n/a |  | 1390 | 1065 vs 1190 | -8.99 [-10.72, -7.27] | <0.001 | <0.001 |
| 3 held-out recall | M1_B512 − M4_LLMLingua2_B512 | ADDED (was missing) |  | n/a |  | 1390 | 1065 vs 897 | +12.09 [+9.57, +14.53] | <0.001 | <0.001 |
| 4 Qwen strict (paired) | M1_B512 − C0 | CHANGED (sign) | 224 | -60.71 [-67.41, -53.57] | <0.001 | 224 | 168 vs 32 | +60.71 [+53.57, +67.41] | <0.001 | <0.001 |
| 4 Qwen strict (paired) | M1_B512 − dense_top5_C1 | CHANGED (sign) | 223 | +1.79 [-1.35, +4.93] | 0.315 | 223 | 167 vs 171 | -1.79 [-4.93, +1.35] | 0.316 | 0.316 |
| 4 Qwen strict (paired) | M1_B512 − M2_B512 | CHANGED (sign) | 224 | -7.59 [-12.95, -2.23] | 0.016 | 224 | 168 vs 151 | +7.59 [+2.23, +12.95] | 0.006 | 0.012 |
| 4b Qwen strict (ITT) | M1_B512 − dense_top5_C1 | CHANGED (sign) | 224 | +1.34 [-1.79, +4.46] |  | 224 | 168 vs 171 | -1.34 [-4.46, +1.79] | 0.492 |  |
| C0 family (new, separate) | dense_top5_C1 − C0 | ADDED (was missing) |  | n/a |  | 224 | 181 vs 106 | +33.48 [+25.45, +41.52] | <0.001 | <0.001 |
| C0 family (new, separate) | M1_B512 − C0 | ADDED (was missing) |  | n/a |  | 224 | 181 vs 106 | +33.48 [+25.89, +41.07] | <0.001 | <0.001 |
| C0 family (new, separate) | M2_B512 − C0 | ADDED (was missing) |  | n/a |  | 224 | 167 vs 106 | +27.23 [+19.20, +35.27] | <0.001 | <0.001 |
| Telugu strict | M1 − dense_top5 | same estimate; resampling noise only | 85 | -2.35 [-8.24, +3.53] |  | 85 | 64 vs 66 | -2.35 [-8.24, +3.53] | 0.536 |  |
| Telugu abstention | M1 − dense_top5 | unchanged | 15 | +0.00 [+0.00, +0.00] |  | 15 | 14 vs 14 | +0.00 [+0.00, +0.00] | 1.000 |  |
