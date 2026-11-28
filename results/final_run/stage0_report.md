# Stage 0 report

status: **complete**
billing: **FREE**

## Calls and cost

- planned calls: 200 (100 generation + 100 judge)
- completed: 100 generation, 100 judge
- fresh calls: 267; cache hits: 0
- conservative paid actual: $0.065942
- 25-item estimate: $0.056180

## HTTP and requests/day

- HTTP status counts: `{"200": 267, "503": 177, "None": 3}`
- requests/day: `{"2026-11-24": {"cached": 0, "fresh": 89, "status_counts": {"200": 54, "503": 35}, "total": 89}, "2026-11-25": {"cached": 0, "fresh": 358, "status_counts": {"200": 213, "503": 142, "None": 3}, "total": 358}}`
- PT day 2026-11-25: 358/400 fresh, 42 remaining
- archived out-of-scope aborted rows: 67

## Parse failures

- generation empty text: 0
- judge invalid schema: 0

## Abstention rates by arm

| arm | sentinel | all | answerable | unanswerable | removed | natural |
|---|---|---:|---:|---:|---:|---:|
| C0 | DONT_KNOW | 0.000 (0/25) | 0.000 (0/18) | 0.000 (0/7) | 0.000 (0/3) | 0.000 (0/4) |
| dense_top5_C1 | INSUFFICIENT_EVIDENCE | 0.280 (7/25) | 0.056 (1/18) | 0.857 (6/7) | 0.667 (2/3) | 1.000 (4/4) |
| M1_B512 | INSUFFICIENT_EVIDENCE | 0.280 (7/25) | 0.056 (1/18) | 0.857 (6/7) | 0.667 (2/3) | 1.000 (4/4) |
| M2_B512 | INSUFFICIENT_EVIDENCE | 0.280 (7/25) | 0.056 (1/18) | 0.857 (6/7) | 0.667 (2/3) | 1.000 (4/4) |

## Judge input confirmation

- rows checked: 100
- rows ok: 100
- config names found: []
- score/label fields found: []
- fields: question, gold_answer, context, model_answer only

## Remaining

- generation: 0
- judge: 0
- deferred rows: 0
- resume: `bangla-rag/.venv/bin/python results/final_run/run_final.py stage0`
