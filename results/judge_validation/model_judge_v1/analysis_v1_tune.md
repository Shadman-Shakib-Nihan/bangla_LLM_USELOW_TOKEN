# Judge analysis: v1 / tune

n = **51**

| column | agreement | kappa | agreement 95% CI | kappa 95% CI |
|---|---:|---:|---:|---:|
| correct | 0.9216 | 0.8770 | [0.8431, 0.9804] | [0.7431, 0.9694] |
| supported | 0.9216 | 0.8437 | [0.8431, 0.9804] | [0.6971, 0.9605] |
| abstain_appropriate | 0.9412 | 0.8789 | [0.8627, 1.0000] | [0.7336, 1.0000] |

## Confusion matrices

### correct (rows=human, cols=judge)

| | abstained | no | partly | yes |
|---|---:|---:|---:|---:|
| abstained | 18 | 0 | 0 | 0 |
| no | 0 | 8 | 0 | 1 |
| partly | 0 | 0 | 0 | 1 |
| yes | 0 | 2 | 0 | 21 |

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
| no | 0 | 2 | 2 |
| yes | 0 | 0 | 13 |

## Deterministic scorer comparison

- vs human: agreement 0.7451, kappa 0.6313
- vs judge: agreement 0.8039, kappa 0.7132

Disagreements: **8** (see `disagreements_v1_tune.csv`).

Hidden-gold matching: Human sheets have no matches_hidden_gold labels; hidden-gold matching is reported as not applicable.
