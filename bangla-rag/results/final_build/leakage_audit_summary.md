# Leakage audit of frozen removed-evidence items

Seed: 20261112
Audited items: 72
Frozen SHA-256 unchanged: True

## phase5_semantic_audit_v2_strong_hiding

- Audited: 72
- Status counts: {'alternate_leakage': 5, 'ambiguous': 33, 'clean': 34}
- Leaked: 5
- Ambiguous: 33
- Leak rate: 0.069444
- Flag rate (leaked or ambiguous, all false positives vs human): 0.527778

## phase5_1_stronger_hidden_set

- Audited: 72
- Status counts: {'alternate_leakage': 1, 'ambiguous': 34, 'clean': 37}
- Leaked: 1
- Ambiguous: 34
- Leak rate: 0.013889
- Flag rate (leaked or ambiguous, all false positives vs human): 0.486111

All audited items were marked `keep` by human review, so any audit flag is counted as an audit false positive.
No frozen data was changed; only an exclusion proposal was written.
