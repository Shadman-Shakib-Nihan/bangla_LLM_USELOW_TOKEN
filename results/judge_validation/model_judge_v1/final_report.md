# LLM-as-a-Judge validation: final report

## API verification

- New key loaded from `bangla-rag/.env`; value never printed or modified.
- `gemini-3.1-flash`: HTTP 404, not available. User approved keeping `gemini-3.6-flash`.
- Minimal and structured-output calls on `gemini-3.6-flash` succeeded; no 429 or billing error.

## Prompt

- Not frozen yet.

- Tune revisions evaluated: **1**

## Rows evaluated

- Tune: **1**
- Report: **0**

## Agreement

### tune
| column | agreement | kappa |
|---|---:|---:|
| correct | 1.0000 | 1.0000 |
| supported | 1.0000 | 1.0000 |
| abstain_appropriate | 1.0000 | 1.0000 |

## Normalization (fit on tune only)

- Selected: `{'variant': 'baseline', 'rule': 'near_match', 'threshold': 0.6}`
- Report before: agreement 0.8427, kappa 0.7708
- Report after: agreement 0.8539, kappa 0.7810

## Disagreements

- Report disagreement count: **0**
- Details: `disagreements_v1_report.csv`

## Cost

- Ledger: **$0.00000000** across 0 fresh calls

