# Table 4 — Double-Coded Human Audit (n=80)

## Inter-annotator agreement (same-scale Cohen's kappa, 10,000 bootstrap resamples; seed 20261110)

| Subset | N | Correctness raw agree | Correctness κ (95% CI) | Supported raw agree | Supported κ (95% CI) |
|---|---:|---:|---:|---:|---:|
| Cross-judge disagreements | 9 | 9/9 (100.0%) | 1.000 [1.000, 1.000] | 7/9 (77.8%) | 0.400 [0.000, 1.000] |
| Borderline/unsupported | 51 | 51/51 (100.0%) | 1.000 [1.000, 1.000] | 50/51 (98.0%) | 0.793 [0.000, 1.000] |
| Calibration | 20 | 20/20 (100.0%) | 1.000 [1.000, 1.000] | 20/20 (100.0%) | 1.000 [1.000, 1.000] |
| **All (overall)** | 80 | 80/80 (100.0%) | 1.000 [1.000, 1.000] | 77/80 (96.2%) | 0.651 [-0.013, 1.000] |

## Judge vs. adjudicated consensus

| Metric | N | Agreement / accuracy | 95% bound |
|---|---:|---:|---|
| Correctness exact (4-label) | 80 | 66/80 (82.5%) | Wilson [72.7, 89.3] |
| Correctness strict binary (yes vs not-yes) | 80 | 74/80 (92.5%) | Wilson [84.6, 96.5] |
| Correctness lenient binary (yes/partly vs no/abstained) | 80 | 71/80 (88.8%) | Wilson [80.0, 94.0] |
| Supported exact (3-label: yes/partly/no) | 76 | 73/76 (96.1%) | Wilson [89.0, 98.6] |
| Supported binary (yes vs partly/no) | 76 | 74/76 (97.4%) | Wilson [90.9, 99.3] |

## Unsupported-answer detection (consensus supported=no/partly as positive class)

| Scale | Sensitivity (95% CP) | Specificity (95% CP) | PPV (95% CP) | NPV (95% CP) | Human unsupported / eligible |
|---|---:|---:|---:|---:|---:|
| Lenient (primary; no/partly) | 0.0% (0/2) [0.0, 84.2] | 98.6% (73/74) [92.7, 100.0] | 0.0% (0/1) [0.0, 97.5] | 97.3% (73/75) [90.7, 99.7] | 2/76 |
| Strict (no only) | 0.0% (0/2) [0.0, 84.2] | 100.0% (52/52) [93.2, 100.0] | n/a (0/0) | 96.3% (52/54) [87.3, 99.5] | 2/54 |

## Adjudication / protocol

- Rows: 80 total; complete=80; pending=0 ([]); adjudicated=3.
- Adjudication rule: agreed coder labels used as consensus; the 3 disagreement rows were adjudicated (resolved by manual review) into consensus labels (see scored JSON).
- Blind protocol: coders were blind to arm, generator model, and LLM judge outputs.
- Note: supported_annotator_1 for E069 was blank in CSV (pending); E069 excluded from supported-denominator counts where needed; correctness was complete. Unsupported-detection denominators are small (human_unsupported_n=2), so sensitivity/PPV CIs are wide (Clopper–Pearson).
- Subsets: 9 cross-judge disagreements, 51 borderline/unsupported, 20 calibration (total 80).
