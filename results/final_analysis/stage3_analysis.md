# Stage 3 final analysis

## Integrity

- Protected hashes before analysis: `20` verified.
- Protected hashes after analysis: `20` verified.
- Rows per arm: `C0`=275, `dense_top5_C1`=275, `M1_B512`=275, `M2_B512`=275
- Duplicate generation rows: `0`.
- Duplicate judge rows: `0`.
- Unparseable judge outputs: `0`.
- Missing generation items: `0`.
- Missing judge items: `0`.
- Connected passage groups among test items: `275`; size counts `{1: 275}`.
- `fix` rows in test: `[]`; no test rows were excluded or corrected.
- `gold_typo` item in test: `False`; no test rows were corrected.

## Definitions

- Judge-validated strict: answerable rows with `judge_correct=yes`; lenient: `judge_correct=yes` or `partly`.
- Exact-containment: normalized gold answer is an exact substring of the normalized model answer; deterministic, not a judge output.
- Evidence recall: normalized gold answer is an exact substring of the frozen context; answerable rows only.
- Faithfulness: `judge_supported=yes` among answerable rows where the model did not abstain.
- Wrong abstention: arm-specific abstention sentinel on an answerable row.
- Correct abstention: arm-specific abstention sentinel on an unanswerable row; hand-written and removal-based rows are reported separately.
- Hallucination: answered row on an unanswerable item.
- Cost per correct answer: total frozen generation cost divided by strict judge-validated successes across all items in the subset.
- Bootstrap: 10,000 passage-group cluster resamples, seed 20261124, percentile 95% CIs; paired comparisons resample the same clusters across arms.
- No judge output was corrected; audit agreement is reported alongside judge-based numbers.
- No best arm was selected.

### Per-arm metrics: all_275

| metric | n | C0 | dense_top5_C1 | M1_B512 | M2_B512 | audit60 agreement/CI |
|---|---:|---:|---:|---:|---:|---|
| Judge-validated accuracy: correct=yes (answerable) | 224 | 0.4732 [0.4107, 0.5402] | 0.8080 [0.7545, 0.8571] | 0.8080 [0.7545, 0.8571] | 0.7455 [0.6875, 0.7991] | 91.7% [81.9, 96.4] |
| Judge-validated accuracy: yes+partly (answerable) | 224 | 0.5357 [0.4732, 0.5982] | 0.8393 [0.7902, 0.8884] | 0.8393 [0.7902, 0.8839] | 0.7768 [0.7232, 0.8304] | 93.3% [84.1, 97.4] |
| Exact-containment accuracy (answerable) | 224 | 0.2232 [0.1696, 0.2768] | 0.7098 [0.6518, 0.7679] | 0.7098 [0.6518, 0.7679] | 0.6384 [0.5759, 0.7009] | n/a (not judge-based) |
| Answer-evidence recall (answerable) | 224 | 0.0000 [0.0000, 0.0000] | 0.8839 [0.8393, 0.9241] | 0.8616 [0.8170, 0.9062] | 0.8125 [0.7589, 0.8616] | n/a (not judge-based) |
| Faithfulness: supported=yes among answered answerable | C0=223, dense_top5_C1=192, M1_B512=191, M2_B512=180 | 0.0000 [0.0000, 0.0000] | 0.9948 [0.9844, 1.0000] | 0.9895 [0.9738, 1.0000] | 0.9944 [0.9833, 1.0000] | 93.3% [84.1, 97.4] |
| Wrong abstention (answerable) | 224 | 0.0045 [0.0000, 0.0134] | 0.1429 [0.0982, 0.1920] | 0.1473 [0.1027, 0.1964] | 0.1964 [0.1473, 0.2500] | n/a (not judge-based) |
| Correct abstention: hand-written unanswerable | 15 | 0.1333 [0.0000, 0.3333] | 0.9333 [0.8000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | n/a (not judge-based) |
| Correct abstention: removal-based unanswerable | 36 | 0.0000 [0.0000, 0.0000] | 0.5556 [0.3889, 0.7222] | 0.6667 [0.5000, 0.8056] | 0.5000 [0.3333, 0.6667] | n/a (not judge-based) |
| Judge abstain-appropriate: hand-written unanswerable | 15 | 0.1333 [0.0000, 0.3333] | 0.9333 [0.8000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.9333 [0.8000, 1.0000] | 100.0% [94.0, 100.0] |
| Judge abstain-appropriate: removal-based unanswerable | 36 | 0.0000 [0.0000, 0.0000] | 0.4722 [0.3056, 0.6389] | 0.6111 [0.4444, 0.7500] | 0.4722 [0.3056, 0.6389] | 100.0% [94.0, 100.0] |
| Hallucination: answered unanswerable item | 51 | 0.9608 [0.9020, 1.0000] | 0.3333 [0.2157, 0.4706] | 0.2353 [0.1176, 0.3529] | 0.3529 [0.2157, 0.4902] | n/a (not judge-based) |
| Mean prompt tokens | 275 | 51.09 [50.54, 51.65] | 855.80 [807.96, 908.20] | 427.48 [424.72, 430.09] | 426.76 [423.76, 429.65] | n/a (not judge-based) |
| Mean output tokens | 275 | 17.37 [15.94, 18.90] | 8.61 [7.76, 9.57] | 8.13 [7.36, 9.03] | 7.91 [7.23, 8.69] | n/a (not judge-based) |
| Cost per correct answer (all items) | C0=108, dense_top5_C1=215, M1_B512=220, M2_B512=200 | 0.000099 [0.000085, 0.000117] | 0.000290 [0.000267, 0.000316] | 0.000149 [0.000141, 0.000158] | 0.000161 [0.000150, 0.000175] | 91.7% [81.9, 96.4] |

### Per-arm metrics: human_reviewed

| metric | n | C0 | dense_top5_C1 | M1_B512 | M2_B512 | audit60 agreement/CI |
|---|---:|---:|---:|---:|---:|---|
| Judge-validated accuracy: correct=yes (answerable) | 99 | 0.4646 [0.3636, 0.5657] | 0.8586 [0.7879, 0.9192] | 0.8485 [0.7778, 0.9091] | 0.7677 [0.6869, 0.8485] | 91.7% [81.9, 96.4] |
| Judge-validated accuracy: yes+partly (answerable) | 99 | 0.5556 [0.4545, 0.6566] | 0.8889 [0.8283, 0.9495] | 0.8889 [0.8283, 0.9495] | 0.7980 [0.7172, 0.8687] | 93.3% [84.1, 97.4] |
| Exact-containment accuracy (answerable) | 99 | 0.2424 [0.1616, 0.3333] | 0.7778 [0.6869, 0.8586] | 0.7475 [0.6566, 0.8283] | 0.6566 [0.5556, 0.7475] | n/a (not judge-based) |
| Answer-evidence recall (answerable) | 99 | 0.0000 [0.0000, 0.0000] | 0.8990 [0.8384, 0.9495] | 0.8990 [0.8384, 0.9495] | 0.8081 [0.7273, 0.8788] | n/a (not judge-based) |
| Faithfulness: supported=yes among answered answerable | C0=98, dense_top5_C1=89, M1_B512=89, M2_B512=80 | 0.0000 [0.0000, 0.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.9875 [0.9625, 1.0000] | 93.3% [84.1, 97.4] |
| Wrong abstention (answerable) | 99 | 0.0101 [0.0000, 0.0303] | 0.1010 [0.0505, 0.1616] | 0.1010 [0.0505, 0.1616] | 0.1919 [0.1212, 0.2727] | n/a (not judge-based) |
| Correct abstention: hand-written unanswerable | 15 | 0.1333 [0.0000, 0.3333] | 0.9333 [0.8000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | n/a (not judge-based) |
| Correct abstention: removal-based unanswerable | 36 | 0.0000 [0.0000, 0.0000] | 0.5556 [0.3889, 0.7222] | 0.6667 [0.5000, 0.8056] | 0.5000 [0.3333, 0.6667] | n/a (not judge-based) |
| Judge abstain-appropriate: hand-written unanswerable | 15 | 0.1333 [0.0000, 0.3333] | 0.9333 [0.8000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.9333 [0.8000, 1.0000] | 100.0% [94.0, 100.0] |
| Judge abstain-appropriate: removal-based unanswerable | 36 | 0.0000 [0.0000, 0.0000] | 0.4722 [0.3056, 0.6389] | 0.6111 [0.4444, 0.7500] | 0.4722 [0.3056, 0.6389] | 100.0% [94.0, 100.0] |
| Hallucination: answered unanswerable item | 51 | 0.9608 [0.9020, 1.0000] | 0.3333 [0.2157, 0.4706] | 0.2353 [0.1176, 0.3529] | 0.3529 [0.2157, 0.4902] | n/a (not judge-based) |
| Mean prompt tokens | 150 | 51.01 [50.23, 51.84] | 838.97 [793.47, 887.64] | 426.47 [423.33, 429.71] | 426.77 [423.57, 430.05] | n/a (not judge-based) |
| Mean output tokens | 150 | 16.55 [14.71, 18.44] | 8.41 [7.37, 9.64] | 7.93 [6.98, 9.07] | 7.94 [7.01, 9.05] | n/a (not judge-based) |
| Cost per correct answer (all items) | C0=48, dense_top5_C1=119, M1_B512=123, M2_B512=109 | 0.000117 [0.000093, 0.000155] | 0.000280 [0.000254, 0.000313] | 0.000145 [0.000135, 0.000157] | 0.000163 [0.000149, 0.000182] | 91.7% [81.9, 96.4] |

## Paired passage-group bootstrap differences

Primary outcome: judge-validated correct=yes on answerable items. The lenient correct=yes+partly outcome is also shown.

| subset | outcome | comparison | delta | bootstrap 95% CI | significant | audit60 agreement/CI |
|---|---|---|---:|---|---|---|
| all_275 | judge_correct_yes_answerable | dense_top5_C1 - M1_B512 | 0.0000 | [-0.0312, 0.0312] | NO | 91.7% [81.9, 96.4] |
| all_275 | judge_correct_yes_answerable | dense_top5_C1 - M2_B512 | 0.0625 | [0.0134, 0.1116] | YES | 91.7% [81.9, 96.4] |
| all_275 | judge_correct_yes_answerable | M1_B512 - M2_B512 | 0.0625 | [0.0134, 0.1161] | YES | 91.7% [81.9, 96.4] |
| all_275 | judge_correct_yes_answerable | dense_top5_C1 - C0 | 0.3348 | [0.2545, 0.4152] | YES | 91.7% [81.9, 96.4] |
| all_275 | judge_correct_yes_answerable | M1_B512 - C0 | 0.3348 | [0.2545, 0.4152] | YES | 91.7% [81.9, 96.4] |
| all_275 | judge_correct_yes_answerable | M2_B512 - C0 | 0.2723 | [0.1920, 0.3527] | YES | 91.7% [81.9, 96.4] |
| all_275 | judge_correct_yes_or_partly_answerable | dense_top5_C1 - M1_B512 | 0.0000 | [-0.0268, 0.0268] | NO | 93.3% [84.1, 97.4] |
| all_275 | judge_correct_yes_or_partly_answerable | dense_top5_C1 - M2_B512 | 0.0625 | [0.0179, 0.1116] | YES | 93.3% [84.1, 97.4] |
| all_275 | judge_correct_yes_or_partly_answerable | M1_B512 - M2_B512 | 0.0625 | [0.0134, 0.1116] | YES | 93.3% [84.1, 97.4] |
| all_275 | judge_correct_yes_or_partly_answerable | dense_top5_C1 - C0 | 0.3036 | [0.2232, 0.3839] | YES | 93.3% [84.1, 97.4] |
| all_275 | judge_correct_yes_or_partly_answerable | M1_B512 - C0 | 0.3036 | [0.2277, 0.3795] | YES | 93.3% [84.1, 97.4] |
| all_275 | judge_correct_yes_or_partly_answerable | M2_B512 - C0 | 0.2411 | [0.1562, 0.3214] | YES | 93.3% [84.1, 97.4] |
| human_reviewed | judge_correct_yes_answerable | dense_top5_C1 - M1_B512 | 0.0101 | [-0.0202, 0.0404] | NO | 91.7% [81.9, 96.4] |
| human_reviewed | judge_correct_yes_answerable | dense_top5_C1 - M2_B512 | 0.0909 | [0.0202, 0.1616] | YES | 91.7% [81.9, 96.4] |
| human_reviewed | judge_correct_yes_answerable | M1_B512 - M2_B512 | 0.0808 | [0.0202, 0.1515] | YES | 91.7% [81.9, 96.4] |
| human_reviewed | judge_correct_yes_answerable | dense_top5_C1 - C0 | 0.3939 | [0.2727, 0.5152] | YES | 91.7% [81.9, 96.4] |
| human_reviewed | judge_correct_yes_answerable | M1_B512 - C0 | 0.3838 | [0.2626, 0.4949] | YES | 91.7% [81.9, 96.4] |
| human_reviewed | judge_correct_yes_answerable | M2_B512 - C0 | 0.3030 | [0.1717, 0.4242] | YES | 91.7% [81.9, 96.4] |
| human_reviewed | judge_correct_yes_or_partly_answerable | dense_top5_C1 - M1_B512 | 0.0000 | [0.0000, 0.0000] | NO | 93.3% [84.1, 97.4] |
| human_reviewed | judge_correct_yes_or_partly_answerable | dense_top5_C1 - M2_B512 | 0.0909 | [0.0303, 0.1515] | YES | 93.3% [84.1, 97.4] |
| human_reviewed | judge_correct_yes_or_partly_answerable | M1_B512 - M2_B512 | 0.0909 | [0.0303, 0.1515] | YES | 93.3% [84.1, 97.4] |
| human_reviewed | judge_correct_yes_or_partly_answerable | dense_top5_C1 - C0 | 0.3333 | [0.2121, 0.4545] | YES | 93.3% [84.1, 97.4] |
| human_reviewed | judge_correct_yes_or_partly_answerable | M1_B512 - C0 | 0.3333 | [0.2121, 0.4545] | YES | 93.3% [84.1, 97.4] |
| human_reviewed | judge_correct_yes_or_partly_answerable | M2_B512 - C0 | 0.2424 | [0.1111, 0.3737] | YES | 93.3% [84.1, 97.4] |

### Strict correct=yes differences that are not significant

- all_275: dense_top5_C1 - M1_B512 (CI [-0.0312, 0.0312])
- human_reviewed: dense_top5_C1 - M1_B512 (CI [-0.0202, 0.0404])

## Prompt-token savings

| subset | comparison | dense mean tokens | arm mean tokens | reduction % | bootstrap 95% CI |
|---|---|---:|---:|---:|---|
| all_275 | M1_B512 vs dense_top5_C1 | 855.80 | 427.48 | 50.05 | [47.09, 52.88] |
| all_275 | M2_B512 vs dense_top5_C1 | 855.80 | 426.76 | 50.13 | [47.18, 52.98] |
| human_reviewed | M1_B512 vs dense_top5_C1 | 838.97 | 426.47 | 49.17 | [46.21, 51.95] |
| human_reviewed | M2_B512 vs dense_top5_C1 | 838.97 | 426.77 | 49.13 | [46.19, 51.91] |

## Figures

- `accuracy_vs_prompt_tokens.png` and `accuracy_vs_prompt_tokens.pdf`: Stage 3 accuracy vs mean prompt tokens.
- `phase4_retrieval_recall_curve.png` and `phase4_retrieval_recall_curve.pdf`: Phase 4 retrieval-only recall curve for M1/M2 at 256/512/1024 tokens.

## 60-row judge audit agreement

These values are shown next to every judge-based number in the metric and paired tables.

| judge mapping | successes | total | agreement | Wilson 95% CI | kappa |
|---|---:|---:|---:|---|---:|
| correct_exact | 55 | 60 | 91.7% | [81.9, 96.4] | 0.8649 |
| correct_lenient_yes_partly | 56 | 60 | 93.3% | [84.1, 97.4] | 0.8841 |
| supported_exact | 56 | 60 | 93.3% | [84.1, 97.4] | 0.8782 |
| abstain_exact | 60 | 60 | 100.0% | [94.0, 100.0] | 1.0000 |

## Sensitivity tables

### (a) Excluding stronger-rule leakage-flagged test items (18 excluded, 257 retained)

### Per-arm metrics: all_275

| metric | n | C0 | dense_top5_C1 | M1_B512 | M2_B512 | audit60 agreement/CI |
|---|---:|---:|---:|---:|---:|---|
| Judge-validated accuracy: correct=yes (answerable) | 224 | 0.4732 [0.4107, 0.5402] | 0.8080 [0.7545, 0.8571] | 0.8080 [0.7545, 0.8571] | 0.7455 [0.6875, 0.7991] | 91.7% [81.9, 96.4] |
| Judge-validated accuracy: yes+partly (answerable) | 224 | 0.5357 [0.4732, 0.5982] | 0.8393 [0.7902, 0.8884] | 0.8393 [0.7902, 0.8839] | 0.7768 [0.7232, 0.8304] | 93.3% [84.1, 97.4] |
| Exact-containment accuracy (answerable) | 224 | 0.2232 [0.1696, 0.2768] | 0.7098 [0.6518, 0.7679] | 0.7098 [0.6518, 0.7679] | 0.6384 [0.5759, 0.7009] | n/a (not judge-based) |
| Answer-evidence recall (answerable) | 224 | 0.0000 [0.0000, 0.0000] | 0.8839 [0.8393, 0.9241] | 0.8616 [0.8170, 0.9062] | 0.8125 [0.7589, 0.8616] | n/a (not judge-based) |
| Faithfulness: supported=yes among answered answerable | C0=223, dense_top5_C1=192, M1_B512=191, M2_B512=180 | 0.0000 [0.0000, 0.0000] | 0.9948 [0.9844, 1.0000] | 0.9895 [0.9738, 1.0000] | 0.9944 [0.9833, 1.0000] | 93.3% [84.1, 97.4] |
| Wrong abstention (answerable) | 224 | 0.0045 [0.0000, 0.0134] | 0.1429 [0.0982, 0.1920] | 0.1473 [0.1027, 0.1964] | 0.1964 [0.1473, 0.2500] | n/a (not judge-based) |
| Correct abstention: hand-written unanswerable | 15 | 0.1333 [0.0000, 0.3333] | 0.9333 [0.8000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | n/a (not judge-based) |
| Correct abstention: removal-based unanswerable | 18 | 0.0000 [0.0000, 0.0000] | 0.6111 [0.3889, 0.8333] | 0.7222 [0.5000, 0.8889] | 0.5556 [0.3333, 0.7778] | n/a (not judge-based) |
| Judge abstain-appropriate: hand-written unanswerable | 15 | 0.1333 [0.0000, 0.3333] | 0.9333 [0.8000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.9333 [0.8000, 1.0000] | 100.0% [94.0, 100.0] |
| Judge abstain-appropriate: removal-based unanswerable | 18 | 0.0000 [0.0000, 0.0000] | 0.5000 [0.2778, 0.7222] | 0.6111 [0.3889, 0.8333] | 0.5000 [0.2778, 0.7222] | 100.0% [94.0, 100.0] |
| Hallucination: answered unanswerable item | 33 | 0.9394 [0.8485, 1.0000] | 0.2424 [0.0909, 0.3939] | 0.1515 [0.0303, 0.2727] | 0.2424 [0.0909, 0.3939] | n/a (not judge-based) |
| Mean prompt tokens | 257 | 51.11 [50.56, 51.66] | 849.15 [797.86, 905.03] | 427.76 [424.97, 430.47] | 426.68 [423.67, 429.67] | n/a (not judge-based) |
| Mean output tokens | 257 | 17.55 [16.01, 19.17] | 8.67 [7.74, 9.69] | 8.15 [7.33, 9.08] | 7.92 [7.20, 8.73] | n/a (not judge-based) |
| Cost per correct answer (all items) | C0=108, dense_top5_C1=206, M1_B512=209, M2_B512=192 | 0.000093 [0.000080, 0.000110] | 0.000281 [0.000259, 0.000306] | 0.000147 [0.000139, 0.000156] | 0.000157 [0.000146, 0.000169] | 91.7% [81.9, 96.4] |

### Per-arm metrics: human_reviewed

| metric | n | C0 | dense_top5_C1 | M1_B512 | M2_B512 | audit60 agreement/CI |
|---|---:|---:|---:|---:|---:|---|
| Judge-validated accuracy: correct=yes (answerable) | 99 | 0.4646 [0.3636, 0.5657] | 0.8586 [0.7879, 0.9192] | 0.8485 [0.7778, 0.9091] | 0.7677 [0.6869, 0.8485] | 91.7% [81.9, 96.4] |
| Judge-validated accuracy: yes+partly (answerable) | 99 | 0.5556 [0.4545, 0.6566] | 0.8889 [0.8283, 0.9495] | 0.8889 [0.8283, 0.9495] | 0.7980 [0.7172, 0.8687] | 93.3% [84.1, 97.4] |
| Exact-containment accuracy (answerable) | 99 | 0.2424 [0.1616, 0.3333] | 0.7778 [0.6869, 0.8586] | 0.7475 [0.6566, 0.8283] | 0.6566 [0.5556, 0.7475] | n/a (not judge-based) |
| Answer-evidence recall (answerable) | 99 | 0.0000 [0.0000, 0.0000] | 0.8990 [0.8384, 0.9495] | 0.8990 [0.8384, 0.9495] | 0.8081 [0.7273, 0.8788] | n/a (not judge-based) |
| Faithfulness: supported=yes among answered answerable | C0=98, dense_top5_C1=89, M1_B512=89, M2_B512=80 | 0.0000 [0.0000, 0.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.9875 [0.9625, 1.0000] | 93.3% [84.1, 97.4] |
| Wrong abstention (answerable) | 99 | 0.0101 [0.0000, 0.0303] | 0.1010 [0.0505, 0.1616] | 0.1010 [0.0505, 0.1616] | 0.1919 [0.1212, 0.2727] | n/a (not judge-based) |
| Correct abstention: hand-written unanswerable | 15 | 0.1333 [0.0000, 0.3333] | 0.9333 [0.8000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | n/a (not judge-based) |
| Correct abstention: removal-based unanswerable | 18 | 0.0000 [0.0000, 0.0000] | 0.6111 [0.3889, 0.8333] | 0.7222 [0.5000, 0.8889] | 0.5556 [0.3333, 0.7778] | n/a (not judge-based) |
| Judge abstain-appropriate: hand-written unanswerable | 15 | 0.1333 [0.0000, 0.3333] | 0.9333 [0.8000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.9333 [0.8000, 1.0000] | 100.0% [94.0, 100.0] |
| Judge abstain-appropriate: removal-based unanswerable | 18 | 0.0000 [0.0000, 0.0000] | 0.5000 [0.2778, 0.7222] | 0.6111 [0.3889, 0.8333] | 0.5000 [0.2778, 0.7222] | 100.0% [94.0, 100.0] |
| Hallucination: answered unanswerable item | 33 | 0.9394 [0.8485, 1.0000] | 0.2424 [0.0909, 0.3939] | 0.1515 [0.0303, 0.2727] | 0.2424 [0.0909, 0.3939] | n/a (not judge-based) |
| Mean prompt tokens | 132 | 51.05 [50.26, 51.86] | 823.71 [773.98, 875.99] | 426.88 [423.58, 430.13] | 426.64 [423.11, 430.10] | n/a (not judge-based) |
| Mean output tokens | 132 | 16.77 [14.74, 18.89] | 8.48 [7.31, 9.89] | 7.94 [6.88, 9.23] | 7.97 [6.95, 9.27] | n/a (not judge-based) |
| Cost per correct answer (all items) | C0=48, dense_top5_C1=110, M1_B512=112, M2_B512=101 | 0.000104 [0.000083, 0.000136] | 0.000262 [0.000238, 0.000291] | 0.000140 [0.000130, 0.000151] | 0.000155 [0.000142, 0.000171] | 91.7% [81.9, 96.4] |

### (b) Corrected gold for gold_typo items

No `gold_typo` item is in the frozen test split, so corrected gold affects 0 rows. The table is identical to the main table and no judge output was changed.

### Per-arm metrics: all_275

| metric | n | C0 | dense_top5_C1 | M1_B512 | M2_B512 | audit60 agreement/CI |
|---|---:|---:|---:|---:|---:|---|
| Judge-validated accuracy: correct=yes (answerable) | 224 | 0.4732 [0.4107, 0.5402] | 0.8080 [0.7545, 0.8571] | 0.8080 [0.7545, 0.8571] | 0.7455 [0.6875, 0.7991] | 91.7% [81.9, 96.4] |
| Judge-validated accuracy: yes+partly (answerable) | 224 | 0.5357 [0.4732, 0.5982] | 0.8393 [0.7902, 0.8884] | 0.8393 [0.7902, 0.8839] | 0.7768 [0.7232, 0.8304] | 93.3% [84.1, 97.4] |
| Exact-containment accuracy (answerable) | 224 | 0.2232 [0.1696, 0.2768] | 0.7098 [0.6518, 0.7679] | 0.7098 [0.6518, 0.7679] | 0.6384 [0.5759, 0.7009] | n/a (not judge-based) |
| Answer-evidence recall (answerable) | 224 | 0.0000 [0.0000, 0.0000] | 0.8839 [0.8393, 0.9241] | 0.8616 [0.8170, 0.9062] | 0.8125 [0.7589, 0.8616] | n/a (not judge-based) |
| Faithfulness: supported=yes among answered answerable | C0=223, dense_top5_C1=192, M1_B512=191, M2_B512=180 | 0.0000 [0.0000, 0.0000] | 0.9948 [0.9844, 1.0000] | 0.9895 [0.9738, 1.0000] | 0.9944 [0.9833, 1.0000] | 93.3% [84.1, 97.4] |
| Wrong abstention (answerable) | 224 | 0.0045 [0.0000, 0.0134] | 0.1429 [0.0982, 0.1920] | 0.1473 [0.1027, 0.1964] | 0.1964 [0.1473, 0.2500] | n/a (not judge-based) |
| Correct abstention: hand-written unanswerable | 15 | 0.1333 [0.0000, 0.3333] | 0.9333 [0.8000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | n/a (not judge-based) |
| Correct abstention: removal-based unanswerable | 36 | 0.0000 [0.0000, 0.0000] | 0.5556 [0.3889, 0.7222] | 0.6667 [0.5000, 0.8056] | 0.5000 [0.3333, 0.6667] | n/a (not judge-based) |
| Judge abstain-appropriate: hand-written unanswerable | 15 | 0.1333 [0.0000, 0.3333] | 0.9333 [0.8000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.9333 [0.8000, 1.0000] | 100.0% [94.0, 100.0] |
| Judge abstain-appropriate: removal-based unanswerable | 36 | 0.0000 [0.0000, 0.0000] | 0.4722 [0.3056, 0.6389] | 0.6111 [0.4444, 0.7500] | 0.4722 [0.3056, 0.6389] | 100.0% [94.0, 100.0] |
| Hallucination: answered unanswerable item | 51 | 0.9608 [0.9020, 1.0000] | 0.3333 [0.2157, 0.4706] | 0.2353 [0.1176, 0.3529] | 0.3529 [0.2157, 0.4902] | n/a (not judge-based) |
| Mean prompt tokens | 275 | 51.09 [50.54, 51.65] | 855.80 [807.96, 908.20] | 427.48 [424.72, 430.09] | 426.76 [423.76, 429.65] | n/a (not judge-based) |
| Mean output tokens | 275 | 17.37 [15.94, 18.90] | 8.61 [7.76, 9.57] | 8.13 [7.36, 9.03] | 7.91 [7.23, 8.69] | n/a (not judge-based) |
| Cost per correct answer (all items) | C0=108, dense_top5_C1=215, M1_B512=220, M2_B512=200 | 0.000099 [0.000085, 0.000117] | 0.000290 [0.000267, 0.000316] | 0.000149 [0.000141, 0.000158] | 0.000161 [0.000150, 0.000175] | 91.7% [81.9, 96.4] |

### Per-arm metrics: human_reviewed

| metric | n | C0 | dense_top5_C1 | M1_B512 | M2_B512 | audit60 agreement/CI |
|---|---:|---:|---:|---:|---:|---|
| Judge-validated accuracy: correct=yes (answerable) | 99 | 0.4646 [0.3636, 0.5657] | 0.8586 [0.7879, 0.9192] | 0.8485 [0.7778, 0.9091] | 0.7677 [0.6869, 0.8485] | 91.7% [81.9, 96.4] |
| Judge-validated accuracy: yes+partly (answerable) | 99 | 0.5556 [0.4545, 0.6566] | 0.8889 [0.8283, 0.9495] | 0.8889 [0.8283, 0.9495] | 0.7980 [0.7172, 0.8687] | 93.3% [84.1, 97.4] |
| Exact-containment accuracy (answerable) | 99 | 0.2424 [0.1616, 0.3333] | 0.7778 [0.6869, 0.8586] | 0.7475 [0.6566, 0.8283] | 0.6566 [0.5556, 0.7475] | n/a (not judge-based) |
| Answer-evidence recall (answerable) | 99 | 0.0000 [0.0000, 0.0000] | 0.8990 [0.8384, 0.9495] | 0.8990 [0.8384, 0.9495] | 0.8081 [0.7273, 0.8788] | n/a (not judge-based) |
| Faithfulness: supported=yes among answered answerable | C0=98, dense_top5_C1=89, M1_B512=89, M2_B512=80 | 0.0000 [0.0000, 0.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.9875 [0.9625, 1.0000] | 93.3% [84.1, 97.4] |
| Wrong abstention (answerable) | 99 | 0.0101 [0.0000, 0.0303] | 0.1010 [0.0505, 0.1616] | 0.1010 [0.0505, 0.1616] | 0.1919 [0.1212, 0.2727] | n/a (not judge-based) |
| Correct abstention: hand-written unanswerable | 15 | 0.1333 [0.0000, 0.3333] | 0.9333 [0.8000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | n/a (not judge-based) |
| Correct abstention: removal-based unanswerable | 36 | 0.0000 [0.0000, 0.0000] | 0.5556 [0.3889, 0.7222] | 0.6667 [0.5000, 0.8056] | 0.5000 [0.3333, 0.6667] | n/a (not judge-based) |
| Judge abstain-appropriate: hand-written unanswerable | 15 | 0.1333 [0.0000, 0.3333] | 0.9333 [0.8000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.9333 [0.8000, 1.0000] | 100.0% [94.0, 100.0] |
| Judge abstain-appropriate: removal-based unanswerable | 36 | 0.0000 [0.0000, 0.0000] | 0.4722 [0.3056, 0.6389] | 0.6111 [0.4444, 0.7500] | 0.4722 [0.3056, 0.6389] | 100.0% [94.0, 100.0] |
| Hallucination: answered unanswerable item | 51 | 0.9608 [0.9020, 1.0000] | 0.3333 [0.2157, 0.4706] | 0.2353 [0.1176, 0.3529] | 0.3529 [0.2157, 0.4902] | n/a (not judge-based) |
| Mean prompt tokens | 150 | 51.01 [50.23, 51.84] | 838.97 [793.47, 887.64] | 426.47 [423.33, 429.71] | 426.77 [423.57, 430.05] | n/a (not judge-based) |
| Mean output tokens | 150 | 16.55 [14.71, 18.44] | 8.41 [7.37, 9.64] | 7.93 [6.98, 9.07] | 7.94 [7.01, 9.05] | n/a (not judge-based) |
| Cost per correct answer (all items) | C0=48, dense_top5_C1=119, M1_B512=123, M2_B512=109 | 0.000117 [0.000093, 0.000155] | 0.000280 [0.000254, 0.000313] | 0.000145 [0.000135, 0.000157] | 0.000163 [0.000149, 0.000182] | 91.7% [81.9, 96.4] |

### (c) Judge audit agreement

See the 60-row judge audit agreement table above and the `audit60 agreement/CI` column in every judge-based metric row.

## Error analysis

Counts and 10 verbatim examples per category are in `error_analysis.md`; full fields are in `error_examples.json`.
