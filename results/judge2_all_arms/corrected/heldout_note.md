# Held-out note (report only)
Evidence recall on 1,390 held-out questions: dense top-5 1,212 (87.2%); M1 1,065 (76.6%); M2 1,069 (76.9%); M3 1,190 (85.6%); M4 897 (64.5%).

| M1 minus | pp [95% CI] | Holm p |
|---|---|---|
| dense top-5 | -10.58 [-12.23, -8.99] | <0.001 |
| M2 | -0.29 [-2.66, +2.01] | 0.841 |
| M3 | -8.99 [-10.72, -7.27] | <0.001 |
| M4 | +12.09 [+9.57, +14.53] | <0.001 |

Offset = o200k tokens before the first normalized match of the gold string in the dense top-5 context. Items without a match are excluded.

| Set | Items | Gold found | Median offset | Quartiles | Match starts at token 512 or later |
|---|---|---|---|---|---|
| Held-out | 1,390 | 1,212 | 91.5 | 26.0, 256.75 | 148 |
| Test (answerable) | 224 | 198 | 41.0 | 17.0, 88.75 | 5 |

SUPERSEDED offsets: the manuscript (Fig. 9a) counts tokens of the normalized text before the match. Under that rule: held-out median 89.5, 144 at token 512 or later (n=1,212); test median 40.5, 4 at 512 or later (n=198). See results/position_test/phase_b/dense_top5_offsets.json. The Holm p-values above are not for the paper (intervals only).
