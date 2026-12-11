# Table 3 — Cross-Lingual (Telugu N=100) & Full-Split Qwen (observed qwen3.8-27b, N=275)

## Telugu (Gemini 3.1 Flash-Lite, N=100; 85 answerable / 15 unanswerable)

| Arm | Strict ans. (95% CI) | Lenient ans. (95% CI) | Appropriate abstention (95% CI) | Unans. hallucination | Mean prompt tok | Mean context tok | Note |
|---|---:|---:|---:|---:|---:|---:|---|
| C0 (no context) | 20.0% (17/85) [12.9,29.7] | 20.0% (17/85) [12.9,29.7] | 26.7% (4/15) [10.9,52.0] | 73.3% (11/15) | 51.08 | 0.0 |  |
| dense_top5 | 77.6% (66/85) [67.7,85.2] | 77.6% (66/85) [67.7,85.2] | 93.3% (14/15) [70.2,98.8] | 6.7% (1/15) | 1353.1 | 1293.0 |  |
| M1 (Recursive rank-order) | 75.3% (64/85) [65.2,83.2] | 76.5% (65/85) [66.4,84.2] | 93.3% (14/15) [70.2,98.8] | 6.7% (1/15) | 572.92 | 511.95 |  |

## Full-split Qwen (observed slug qwen/qwen3.8-27b, N=275; 224 answerable / 51 unanswerable)

| Arm | Strict ans. (95% CI) | Lenient ans. (95% CI) | Appropriate abstention (95% CI) | Unans. hallucination | Mean prompt tok | Mean context tok | Note |
|---|---:|---:|---:|---:|---:|---:|---|
| C0 (no context) (Qwen) | 27.7% (62/224) [22.2,33.9] | 32.6% (73/224) [26.8,39.0] | 35.3% (18/51) [23.6,49.0] | 64.7% (33/51) | 74.76 | 0.0 |  |
| dense_top5 (Qwen) | 77.6% (173/223) [71.7,82.6] | 81.2% (181/223) [75.5,85.8] | 72.5% (37/51) [59.1,82.9] | 27.5% (14/51) | 1557.71 | 1094.51 | Paired/completed denominator (n=223 ans; excludes cd_0095). |
| M1 (Recursive rank-order) (Qwen) | 75.4% (169/224) [69.4,80.6] | 80.4% (180/224) [74.7,85.0] | 76.5% (39/51) [63.2,86.0] | 23.5% (12/51) | 775.7 | 510.29 |  |
| M2 (Semantic/sentence) (Qwen) | 69.2% (155/224) [62.9,74.9] | 73.2% (164/224) [67.1,78.6] | 66.7% (34/51) [53.0,78.0] | 33.3% (17/51) | 776.64 | 504.66 |  |
| dense_top5 (Qwen, ITT full denominator) | 77.2% (173/224) [71.3,82.2] | 80.8% (181/224) [75.1,85.4] | 72.5% (37/51) [59.1,82.9] | 27.5% (14/51) | 1557.71 | 1094.51 | ITT/full denominator (n=224 ans; cd_0095 counted as context-overflow failure, strict=0). |

*Notes.* Telugu judge validity: Telugu (te) judge scores were produced with the same frozen judge prompt (SHA 8b1457fc…) human-validated on Bangla (n=80 double-coded audit); no separate Telugu human audit was conducted. Treat as cross-lingual transfer evidence, not human-validated Telugu accuracy.
Qwen model slug observed in checkpoints: `qwen/qwen3.8-27b` (full split). cd_0095 dense_top5 excluded from paired denominator due to Groq server-side ITPM 413 (requested 8641 > cap 7000); ITT row counts it as failure.
Telugu M1 vs dense_top5: strict Δ = -2.35 pp (paired bootstrap 95% CI [-8.24, 3.53], n=85); abstention Δ = 0.00 pp (n=15). Label: comparable (not parity).
