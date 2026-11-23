# Judge validation checkpoint

Model: `gemini-3.1-flash-lite` (returned `gemini-3.1-flash-lite`)
Temperature: `0.0`; thinking setting: `{"thinking_budget": 0}`
Compression budget: **512 o200k tokens**
Spending cap: **$0.50**
Pricing: https://aistudio.google.com/docs/pricing#gemini-3.1-flash-lite, consulted 2026-11-22; $0.25/1M input, $1.5/1M output including thinking.

| config | mean prompt tokens | mean output tokens | mean thinking tokens | mean cost USD | n |
|---|---:|---:|---:|---:|---:|
| C0 | 53.667 | 11.333 | 0 | 0.00003042 | 3 |
| C1 | 1020.667 | 9.667 | 0 | 0.00026967 | 3 |
| C2 | 438.667 | 10.333 | 0 | 0.00012517 | 3 |
| C3 | 446 | 8.667 | 0 | 0.00012450 | 3 |

Projected 160 results (40 items x 4 configs): **$0.021990** (upper $0.062400); under cap: **True**.
Rerun of one item made 0 new calls (cache count 93 -> 93).

C0 uses a different instruction and is a memory baseline. C1-C3 use INSUFFICIENT_EVIDENCE.
n=3 items is too small for any comparison; this is a cost checkpoint only.

WAITING FOR GO-AHEAD.
