# LLM-as-a-Judge validation: final report

## API verification

- New key loaded from `bangla-rag/.env`; value never printed or modified.
- `gemini-3.1-flash`: HTTP 404, not available. `gemini-3.6-flash` hit 503/429 during probes.
- Final judge model: `gemini-3.5-flash-lite` (free tier); one 429 RPM limit was fixed with 4.3s pacing. No billing or paid route was enabled.

## Prompt

- Frozen version: **v3**
- SHA-256: `8b1457fc6f396e158274aa69716a3b28357e35706dd51158c3f58da45b2f2607`
- File: `judge_prompt_FROZEN.md`

- Tune revisions evaluated: **3**

## Rows evaluated

- Tune: **51**
- Report: **89**

## Agreement

### tune
| column | agreement | kappa |
|---|---:|---:|
| correct | 0.9216 | 0.8770 |
| supported | 0.9216 | 0.8437 |
| abstain_appropriate | 0.9608 | 0.9198 |

### report
| column | agreement | kappa |
|---|---:|---:|
| correct | 0.9101 | 0.8666 |
| supported | 0.8876 | 0.7863 |
| abstain_appropriate | 0.9663 | 0.9296 |

## Normalization (fit on tune only)

- Selected: `{'variant': 'baseline', 'rule': 'near_match', 'threshold': 0.6}`
- Report before: agreement 0.8427, kappa 0.7708
- Report after: agreement 0.8539, kappa 0.7810

## Disagreements

- Report disagreement count: **15**
- Details: `disagreements_v3_report.csv`

## Cost

- Ledger: **$0.10107640** across 242 fresh calls

## API calls and errors

- Logged status counts by UTC date: `{'2026-11-23': {'200': 148, '503': 31, '429': 1}, '2026-11-24': {'200': 89, '503': 17}}`
- Last logged requests_today: **106**
- 429s stopped immediately; 503s used max 2 attempts with backoff; 4.3s pacing after the RPM limit.

## Verification

- Tests: **261 passed, 1 skipped (262 collected)**
- Protected hashes: **all match**
- `gold_typo` tagged items: `['cd_0058']`
- Normalization remains a separate tune-only candidate and was not adopted.
- Outstanding requested deliverables: **0**

