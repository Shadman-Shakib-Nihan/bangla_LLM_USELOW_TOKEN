# Judge analysis: v2 / tune

n = **51**

| column | agreement | kappa | agreement 95% CI | kappa 95% CI |
|---|---:|---:|---:|---:|
| correct | 0.9020 | 0.8510 | [0.8039, 0.9804] | [0.7111, 0.9684] |
| supported | 0.9216 | 0.8437 | [0.8431, 0.9804] | [0.6923, 0.9607] |
| abstain_appropriate | 0.9412 | 0.8806 | [0.8627, 1.0000] | [0.7361, 1.0000] |

## Confusion matrices

### correct (rows=human, cols=judge)

| | abstained | no | partly | yes |
|---|---:|---:|---:|---:|
| abstained | 17 | 1 | 0 | 0 |
| no | 0 | 8 | 0 | 1 |
| partly | 0 | 0 | 1 | 0 |
| yes | 0 | 2 | 1 | 20 |

### supported (rows=human, cols=judge)

| | n/a | no | partly | yes |
|---|---:|---:|---:|---:|
| n/a | 30 | 0 | 0 | 0 |
| no | 3 | 0 | 0 | 0 |
| partly | 0 | 0 | 0 | 1 |
| yes | 0 | 0 | 0 | 17 |

### abstain_appropriate (rows=human, cols=judge)

| | n/a | no | yes |
|---|---:|---:|---:|
| n/a | 33 | 0 | 1 |
| no | 0 | 3 | 1 |
| yes | 0 | 1 | 12 |

## Deterministic scorer comparison

- vs human: agreement 0.7451, kappa 0.6313
- vs judge: agreement 0.7843, kappa 0.6887

Disagreements: **8** (see `disagreements_v2_tune.csv`).

Hidden-gold matching: Human sheets have no matches_hidden_gold labels; hidden-gold matching is reported as not applicable.
