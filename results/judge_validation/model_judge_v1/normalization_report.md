# Scorer normalization

Fit on **tune only**; report split used strictly for before/after evaluation.

Selected: `{'variant': 'baseline', 'rule': 'near_match', 'threshold': 0.6}`

| split / setting | correct agreement | correct kappa | abstain agreement | abstain kappa |
|---|---:|---:|---:|---:|
| tune (selected) | 0.8431 | 0.7560 | 1.0000 | 1.0000 |
| report (before, baseline) | 0.8427 | 0.7708 | 0.9888 | 0.9758 |
| report (after, selected) | 0.8539 | 0.7810 | 0.9888 | 0.9758 |

Delta correct agreement on report: **+0.0112**.

Agreement of human labels with the deterministic scorer, restricted to report rows judged by the frozen prompt:

- before: n=89, agreement=0.9101, kappa=0.8666
- after: n=89, agreement=0.9101, kappa=0.8666
