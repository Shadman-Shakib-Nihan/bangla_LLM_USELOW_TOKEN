# Judge analysis: v3 / report

n = **89**

| column | agreement | kappa | agreement 95% CI | kappa 95% CI |
|---|---:|---:|---:|---:|
| correct | 0.9101 | 0.8666 | [0.8539, 0.9663] | [0.7758, 0.9482] |
| supported | 0.8876 | 0.7863 | [0.8202, 0.9551] | [0.6722, 0.8946] |
| abstain_appropriate | 0.9663 | 0.9296 | [0.9213, 1.0000] | [0.8500, 1.0000] |

## Confusion matrices

### correct (rows=human, cols=judge)

| | abstained | no | partly | yes |
|---|---:|---:|---:|---:|
| abstained | 33 | 0 | 0 | 0 |
| no | 0 | 16 | 1 | 0 |
| partly | 0 | 1 | 1 | 3 |
| yes | 0 | 2 | 1 | 31 |

### supported (rows=human, cols=judge)

| | n/a | no | partly | yes |
|---|---:|---:|---:|---:|
| n/a | 50 | 0 | 0 | 0 |
| no | 4 | 0 | 0 | 1 |
| partly | 2 | 0 | 0 | 3 |
| yes | 0 | 0 | 0 | 29 |

### abstain_appropriate (rows=human, cols=judge)

| | n/a | no | yes |
|---|---:|---:|---:|
| n/a | 56 | 0 | 1 |
| no | 0 | 1 | 1 |
| yes | 0 | 1 | 29 |

## Deterministic scorer comparison

- vs human: agreement 0.8427, kappa 0.7708
- vs judge: agreement 0.8764, kappa 0.8179

Disagreements: **15** (see `disagreements_v3_report.csv`).

Hidden-gold matching: Human sheets have no matches_hidden_gold labels; hidden-gold matching is reported as not applicable.
