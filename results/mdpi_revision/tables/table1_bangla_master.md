# Table 1 — Master Bangla Results (N=275)

| Arm | Strict ans. (95% CI) | Lenient ans. (95% CI) | Appropriate abstention (95% CI) | Unans. hallucination (1-abstain) | Mean prompt tok | Mean context tok | Mean output tok | Latency/overhead | Est. cost / 1k queries (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| C0 (no context) | 47.3% (106/224) [40.9,53.8] | 53.6% (120/224) [47.0,60.0] | 3.9% (2/51) [1.1,13.2] | 96.1% (49/51) | 51.6 | None | 16.93 | 0 ms | 0.011932 |
| dense_top5 | 80.8% (181/224) [75.1,85.4] | 83.9% (188/224) [78.6,88.2] | 66.7% (34/51) [53.0,78.0] | 33.3% (17/51) | 852.93 | 1105.04 | 7.6 | 0 ms | 0.088333 |
| M1 (Recursive rank-order) | 80.8% (181/224) [75.1,85.4] | 83.9% (188/224) [78.6,88.2] | 76.5% (39/51) [63.2,86.0] | 23.5% (12/51) | 428.16 | 509.9 | 8.16 | ~0 ms (tokenizer-only) | 0.046079 |
| RawTrunc_B512 | 80.4% (180/224) [74.7,85.0] | 83.5% (187/224) [78.1,87.8] | n/a (0/0) | n/a | 418.42 | 496.5 | 8.38 | ~0 ms (string truncation) | 0.045192 |
| M2 (Semantic/sentence) | 74.6% (167/224) [68.5,79.8] | 77.7% (174/224) [71.8,82.6] | 64.7% (33/51) [51.0,76.4] | 35.3% (18/51) | 426.73 | 503.88 | 7.81 | sentence-selection (not ms-logged) | 0.045795 |
| M3 (BGE-Reranker-v2-m3) | 82.1% (184/224) [76.6,86.6] | 85.7% (192/224) [80.5,89.7] | 62.7% (32/51) [49.0,74.7] | 37.3% (19/51) | 427.4 | 510.28 | 8.17 | cross-encoder rerank (model overhead > M1) | 0.046007 |
| M4 (LLMLingua-2) | 61.2% (137/224) [54.6,67.3] | 66.5% (149/224) [60.1,72.4] | 70.6% (36/51) [57.0,81.3] | 29.4% (15/51) | 410.77 | 498.99 | 7.42 | LLMLingua-2 compression (model overhead >> M1) | 0.044044 |

*Notes.* Bangla N=275 (224 answerable, 51 unanswerable). Wilson 95% CIs for rates. Costs are list-price estimates (input $0.10/1M, output $0.40/1M tokens; Gemini 2.5 Flash-Lite class) for relative comparison only. Qwen dense_top5 has a server-side ITPM overflow exclusion for cd_0095 (see Table 3/Fix 2). Judge: frozen prompt SHA 8b1457fc… (human-validated on Bangla n=80).
