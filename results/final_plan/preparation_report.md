# Final-run preparation report

Status: `prepared_waiting_for_approval_do_not_run`.

Preparation was performed only under `results/final_plan/`. No final-run API calls were made, no test-split generation/evaluation was performed, no billing settings were changed, and no API key was printed. Existing judge-validation outputs were treated as protected and verified before and after preparation.

## User decisions applied

- Added `M1_B256` and `M2_B256` as final arms.
- Kept the prior finalists and marked `hybrid_M2_B1024` as a secondary arm.
- Free tier only: no billing changes and no paid route.
- Conservative hard cap: `$2.00`; this is a stop condition, not permission to spend.
- Stop immediately on HTTP `429`.
- Allow at most 2 retries on HTTP `503`.
- Preparation only; stop and wait before any final run.

## Budget

- Test split: 275 items (224 answerable, 51 unanswerable).
- Eight arms: 2200 generation calls + 2200 judge calls = 4400 total calls.
- Conservative paid estimate: `$1.286644`, below the `$2.00` hard cap.
- Free-tier actual estimate: `$0` within quota.
- Calendar estimate: 50 free-tier days at 89 successful requests/day; 30 days at 148/day.

## Artifacts

Updated:

- `results/final_plan/final_plan.md`
- `results/final_plan/final_run_config.json`
- `results/final_plan/freeze_manifest.json`

Preserved stale prior planning package:

- `results/final_plan/archive/preparation_v1_20261124/final_plan.md`
- `results/final_plan/archive/preparation_v1_20261124/final_run_config.json`
- `results/final_plan/archive/preparation_v1_20261124/freeze_manifest.json`

New preparation artifacts:

- `results/final_plan/test_freeze_hashes.py`
- `results/final_plan/build_spot_check.py`
- `results/final_plan/spot_check_design.json`
- `results/final_plan/spot_check_labeling_sheet.csv`
- `results/final_plan/spot_check_key.csv`
- `results/final_plan/smoke_pilot.py`
- `results/final_plan/smoke_pilot_report.json`
- `results/final_plan/protected_before.json`
- `results/final_plan/protected_after.json`
- `results/final_plan/smoke/generation_resume.jsonl`
- `results/final_plan/smoke/judge_records.jsonl`

## Human spot-check

`results/final_plan/spot_check_labeling_sheet.csv` is a 60-row pilot-only dry run, not final evidence. The final-run sheet must be regenerated after the approved run with:

`bangla-rag/.venv/bin/python results/final_plan/build_spot_check.py --judge-jsonl <final_judge_output.jsonl> --status final_run_pending_human_labels`

Design:

- Seed `20261124`.
- 10 C0 rows.
- 20 non-C0 judge-supported answered rows.
- 20 non-C0 abstentions.
- 10 non-C0 answered rows not judged supported.
- Blind sheet has no config or judge-label columns.
- Hidden key is written separately to `spot_check_key.csv`.
- Pilot dry-run selected counts: C0 10, supported answered 20, abstentions 20, unsupported answered 10.
- Pilot dry-run substitutions: 9 rows filled into the unsupported-answered stratum because only 1 such row existed in the frozen REPORT judge outputs.

## Smoke test

`results/final_plan/smoke_pilot_report.json` reports:

- Generation pilot rows: 80; unique recorded answer-cache keys: 80; new calls: 0.
- Generation resume first pass: 80 rows appended, 0 new calls.
- Generation resume second pass: 0 rows appended, resume verified.
- Judge pilot rows: 80; all 80 cache hits; new calls: 0.
- Judge cache rows before/after: 243/243.
- Judge labels matched frozen v3 report/tune outputs: no mismatches.
- Protected hashes equal before/after: true.
- API calls attempted: 0.
- API key printed: false.
- Billing changed: false.

## Verification

Commands run successfully:

- `bangla-rag/.venv/bin/python -m pytest results/final_plan/test_freeze_hashes.py -q` → 3 passed.
- `PYTHONPATH="bangla-rag/results/phase5_v3/analysis:bangla-rag:$PYTHONPATH" bangla-rag/.venv/bin/python -m pytest -p pytest_skip_stale_blank_labels bangla-rag/tests bangla-rag/results/final_build/tests bangla-rag/results/phase5_v3/tests results/final_plan/test_freeze_hashes.py -q` → 264 passed, 1 skipped.
- `bangla-rag/.venv/bin/python -m pytest results/judge_validation/model_judge_v1/tests -q` → 10 passed.
- `bangla-rag/.venv/bin/python results/final_plan/smoke_pilot.py` → `complete_zero_new_api_calls`.

## Stop condition

Do not start the final run and do not make API calls. Wait for explicit approval after reviewing `final_plan.md`, `final_run_config.json`, the budget, the spot-check design, and the smoke-test report.
