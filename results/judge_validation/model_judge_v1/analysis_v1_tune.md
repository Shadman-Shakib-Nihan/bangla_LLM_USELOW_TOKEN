# Judge analysis: v1 / tune

n = **1**

| column | agreement | kappa | agreement 95% CI | kappa 95% CI |
|---|---:|---:|---:|---:|
| correct | 1.0000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] |
| supported | 1.0000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] |
| abstain_appropriate | 1.0000 | 1.0000 | [1.0000, 1.0000] | [1.0000, 1.0000] |

## Confusion matrices

### correct (rows=human, cols=judge)

| | yes |
|---|---:|
| yes | 1 |

### supported (rows=human, cols=judge)

| | yes |
|---|---:|
| yes | 1 |

### abstain_appropriate (rows=human, cols=judge)

| | n/a |
|---|---:|
| n/a | 1 |

## Deterministic scorer comparison

- vs human: agreement 1.0000, kappa 1.0000
- vs judge: agreement 1.0000, kappa 1.0000

Disagreements: **0** (see `disagreements_v1_tune.csv`).

Hidden-gold matching: Human sheets have no matches_hidden_gold labels; hidden-gold matching is reported as not applicable.
