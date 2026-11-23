# Judge model verification and cost estimate

Requested: `gemini-3.5-flash` (routed by Google to `gemini-3.6-flash`); accepted: `gemini-3.6-flash`; returned: `None`
Temperature: `0.0`; thinking budget: `0`; seed: `20261112`; max output tokens: `256`.

| item | value |
|---|---:|
| mean input tokens / row (10 tune rows, o200k) | 950.70 |
| assumed output tokens / row | 120 |
| estimated cost for 10 rows | $0.01163025 |
| projected cost, one call per 140 rows | $0.16282350 |
| projected cost, worst case 4 tune versions + report | $0.34076632 |
| verification call cost | $0.00000975 |

Pricing: https://aistudio.google.com/docs/pricing#gemini-3.6-flash (consulted 2026-11-23); $0.75/1M input, $3.75/1M output including thinking, Paid Standard, prompts <=200k tokens.

Only the one-token model verification call has been made. WAITING FOR GO-AHEAD.
