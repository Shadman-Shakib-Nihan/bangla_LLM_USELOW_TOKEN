# Audit: root causes and manuscript numbers affected

Document checked: `Token-Constrained_BanglaRAG_v5_submission.docx`. P/T numbers are body paragraph and table indexes (from 0). The manuscript was not edited.

## Root causes
1. **82 and 18 items.** `build_master_manuscript_numbers.py::get_judgement` reads only `results/mdpi_revision/checkpoints/`. The full 275-item Gemini runs of C0, dense top-5, M1 and M2 are in `results/final_run/`. In the checkpoints, dense top-5 exists only for the 100-item subset (82 answerable, 18 unanswerable), and so do M1's unanswerable items. Missing pairs were skipped without a check on n.
2. **Family 4 signs.** `paired_for` returns `paired_bootstrap(b, a)`, which is other − M1, under keys named `M1_B512_minus_*`.
3. **Qwen Table 3B.** `qwen_full_metrics.py::load_qwen` joins judgments by (item, arm) without filtering on generator. For the 100-item subset, labels on Gemini's answers overwrote labels on Qwen's. Substituting them reproduces all 12 published counts exactly.
4. **Figure 3A labels.** Five points are drawn with four tick labels. The point at -3.66 (dense) has no label, and the rows labelled "M1 − dense_top5", "M1 − M2", "M1 − M4" and "M1 − M3" show RawTrunc, M2, M4 and M3.
5. **Family 3.** Per-item held-out recall does exist: `phase4_per_query_metrics.jsonl` (dense, M1, M2) and `baseline_contexts.jsonl` (M3, M4).

## Numbers to change
| Where | Published | Correct |
|---|---|---|
| Figure 3A, dense contrast | -3.66 [-8.54, 0.00], Holm p = 0.263 | 0.00 [-3.12, +3.12], Holm p = 1.00; also fix row labels |
| Figure 3B | "per-item unavailable" | vs dense -10.58 [-12.23, -8.99]; M2 -0.29 [-2.66, +2.01]; M3 -8.99 [-10.72, -7.27]; M4 +12.09 [+9.57, +14.53] |
| P42 and P54 (Family 3, Figure 3 caption) | vectors "not fully materialized" | available for all arms, n = 1,390 |
| P42 (Family 2) | m = 5, n = 51 | m = 4 (RawTrunc has no unanswerable generations), n = 51 |
| P5 abstract, P60, T2: Qwen M1 strict | 75.4% (169/224) | 75.0% (168/224) |
| P5, P60, T2: Qwen dense strict (paired) | 77.6% (173/223) | 76.7% (171/223) |
| P5, P61, T2: Qwen dense strict (ITT) | 77.2% (173/224) | 76.3% (171/224) |
| P60, T2: Qwen M1 lenient | 80.4% (180/224) | 79.0% (177/224) |
| P60, T2: Qwen dense lenient | 81.2% (181/223); ITT 80.8% | 80.3% (179/223); ITT 79.9% |
| P5, P60, T2: Qwen M1 abstention | 76.5% (39/51) | 78.4% (40/51) |
| P5, P60, T2: Qwen dense abstention | 72.5% (37/51) | 74.5% (38/51) |
| T2: Qwen C0 strict / lenient / abstention | 27.7% / 32.6% / 35.3% | 14.3% (32/224) / 18.3% (41/224) / 58.8% (30/51) |
| T2: Qwen M2 strict / lenient / abstention | 69.2% / 73.2% / 66.7% | 67.4% (151/224) / 70.5% (158/224) / 68.6% (35/51) |
| T2: Wilson intervals and hallucination rates for these cells | from the wrong counts | recompute |
| P60: Qwen M1 − dense | -2.24 [-7.17, +2.69], Holm p = 0.315 | -1.79 [-4.93, +1.35], Holm p = 0.316 |
| P60: Qwen M1 − M2 | +6.25 [1.79, 11.16], Holm p = 0.0164 | +7.59 [+2.23, +12.95], Holm p = 0.012 |
| P60: Qwen M1 − C0 | +47.77 [40.63, 54.46], Holm p = 0.0003 | +60.71 [+53.57, +67.41], Holm p < 0.001 |
| Figure 7, all Qwen points | plots the wrong values (e.g. C0 at 27.7% strict, 35.3% abstention) | redraw from the corrected counts |
| P41: frozen judge | gemini-2.5-flash-lite, seed 20261110, `results/final_run/judge_prompt_FROZEN.md` | gemini-3.5-flash-lite, seed 20261112, `results/judge_validation/model_judge_v1/judge_prompt_FROZEN.md` |
| P48: M1 − M4 interval | [14.29, 25.45] | [13.84, 25.45] (the master file already says 13.84) |

## Not affected
Table 1 (T1), the M3 and M4 point estimates in P48, all Telugu results, and the human audit.

## Text claims to revisit
- P5, P18, P47, P56: M1's better abstention was stated without a test. On all 51 items it is +9.80 pp vs dense and +13.73 pp vs M3 (both Holm p = 0.039), +11.76 vs M2 (p = 0.065) and +5.88 vs M4 (p = 0.327).
- P85 ("preserves the same accuracy"): supported for judged accuracy. But M1 keeps the answer evidence less often than dense top-5 and M3 on held-out contexts, which the paper does not currently show.
- M1 vs M2 strict accuracy is Holm p = 0.069 here. The earlier clustered analysis gave 0.036, so do not call it significant without saying which analysis is used.

## Qwen agreement: 95% or 60%?
The submission quotes neither, and does not report second-judge agreement at all. The older drafts (v4_final, v5_final, v6_final) quote the correct matched values: 91.0% Gemini and 99.0% Qwen. 95.0% is the pooled figure. The wrong 60.0% is only in `second_judge_summary.json`.
