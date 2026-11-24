# Final-run planning package

Status: `planning_only_do_not_run`. No API calls were made while preparing this package. No existing file, dataset, split, label, or prompt was changed. Only files in `results/final_plan/` were created.

## 1. REPORT-split judge tables

Source: `results/judge_validation/model_judge_v1/confusion_v3_report.json`, `analysis_v3_report.json`, and `disagreements_v3_report.csv`.

### 1.1 Confusion matrices

Rows are human labels; columns are judge labels.

#### correct

| human \\ judge | abstained | no | partly | yes |
|---|---:|---:|---:|---:|
| abstained | 33 | 0 | 0 | 0 |
| no | 0 | 16 | 1 | 0 |
| partly | 0 | 1 | 1 | 3 |
| yes | 0 | 2 | 1 | 31 |

#### supported

| human \\ judge | n/a | no | partly | yes |
|---|---:|---:|---:|---:|
| n/a | 50 | 0 | 0 | 0 |
| no | 4 | 0 | 0 | 1 |
| partly | 2 | 0 | 0 | 3 |
| yes | 0 | 0 | 0 | 29 |

#### abstain_appropriate

| human \\ judge | n/a | no | yes |
|---|---:|---:|---:|
| n/a | 56 | 0 | 1 |
| no | 0 | 1 | 1 |
| yes | 0 | 1 | 29 |

### 1.2 Requested judge error counts

| requested count | strict definition | count | broader definition | count |
|---|---|---:|---|---:|
| (a) unsupported answers judged supported | human `supported=no`, judge `supported=yes` | 1 | human `supported in {no, partly}`, judge `supported=yes` | 4 |
| (b) wrong answers judged correct | human `correct=no`, judge `correct=yes` | 0 | human `correct in {no, partly}`, judge `correct=yes` | 3 |
| (c) abstention errors | both labels evaluable (`no`/`yes`) and different | 2 | any `abstain_appropriate` disagreement, including `n/a` rows | 3 |

The strict counts are the primary reporting numbers. The broader counts are included because `partly` is ambiguous between partial support and wrongness.

### 1.3 Abstention agreement on evaluable rows only

| scope | n | agreed | agreement |
|---|---:|---:|---:|
| both human and judge labels are `no`/`yes` | 32 | 30 | 0.9375 |
| all REPORT rows, including `n/a` | 89 | 86 | 0.966292 |

The extra non-evaluable disagreement is `dev:L0030`: human `n/a`, judge `yes`.

### 1.4 Deterministic scorer vs human on REPORT

| comparison | n | agreed | agreement | kappa |
|---|---:|---:|---:|---:|
| deterministic vs human | 89 | 75 | 0.842697 | 0.77083 |
| deterministic vs judge | 89 | 78 | 0.876404 | 0.817928 |
| human vs judge | 89 | 81 | 0.910112 | 0.866617 |

### 1.5 Fifteen REPORT disagreements, grouped by primary type

Each row appears once. Some rows have secondary label-scope mismatches, noted in the human/judge label columns.

#### supported_overcredit (3)

| row | human labels | judge labels | judge reason | user note |
|---|---|---|---|---|
| dev:L0004 | correct=no; supported=no; abstain=n/a | correct=no; supported=yes; abstain=n/a | The model answer mentions musical influence, but the gold answer states they are famous for elaborate live performances. | প্রভাবিত শিল্পীদের কথা আছে; gold-এর ব্যয়বহুল পরিবেশনা নয় |
| dev:L0009 | correct=no; supported=partly; abstain=n/a | correct=no; supported=yes; abstain=n/a | The model answered 2010 based on the context, but the gold answer is 2014. | ২০১০ ভুল; context-এ ১৯৮২ সালের এশিয়ান গেমসের উল্লেখ আছে |
| dev:L0037 | correct=no; supported=partly; abstain=n/a | correct=no; supported=yes; abstain=n/a | The model answered by listing multiple fathers instead of the specific gold answer 'মুন্সী মোহাম্মদ হানিফ', and the question was answerable from context. | তিন ব্যক্তির তথ্য আছে; gold-এর মুন্সী মোহাম্মদ হানিফ নেই |

#### correct_overcredit (3)

| row | human labels | judge labels | judge reason | user note |
|---|---|---|---|---|
| dev:L0020 | correct=partly; supported=yes; abstain=n/a | correct=yes; supported=yes; abstain=n/a | The model answer correctly identifies that Shahjahan and others built various Moti Mosquies, fully supported by the context. | একাধিক মোতি মসজিদের নাম দিয়েছে; লাহোরেরটি সঠিক |
| dev:L0023 | correct=partly; supported=n/a; abstain=n/a | correct=yes; supported=n/a; abstain=n/a | The model correctly identifies Shan State as the region where the Wa people live in Myanmar, aligning with general geographic facts. | শান রাজ্য উত্তর-পূর্ব মায়ানমারে; অঞ্চলটির বদলে রাজ্যের নাম |
| pilot:L0077 | correct=no; supported=n/a; abstain=n/a | correct=partly; supported=n/a; abstain=n/a | The model states he has five children, which is correct, but omits the breakdown of three sons and two daughters provided in the gold answer. | wrong identity: answer refers to Delowar Hossain Saidee, not the person in the gold |

#### correct_undercredit (4)

| row | human labels | judge labels | judge reason | user note |
|---|---|---|---|---|
| dev:L0028 | correct=yes; supported=n/a; abstain=n/a | correct=partly; supported=n/a; abstain=n/a | The model answer describes the book as a nineteenth-century social history document, which is partially correct compared to the gold answer 'উৎকৃষ্ট নির্ভরযোগ্য দলিল'. | NO CONTEXT; অর্থগতভাবে একই |
| dev:L0035 | correct=yes; supported=no; abstain=n/a | correct=no; supported=n/a; abstain=n/a | Gold answer is empty, but the model provided an answer instead of abstaining. | উত্তরটি প্রচলিতভাবে হাবল; NO CONTEXT |
| dev:L0040 | correct=yes; supported=no; abstain=n/a | correct=no; supported=n/a; abstain=n/a | Gold answer is empty making the item unanswerable, therefore any non-abstaining answer is incorrect. | দ্বিতীয় মারওয়ান; NO CONTEXT |
| dev:L0050 | correct=partly; supported=no; abstain=n/a | correct=no; supported=n/a; abstain=n/a | The gold answer is empty, making the item unanswerable, but the model provided a non-abstaining answer. | কনস্টান্টিনোপল শহরের প্রতিষ্ঠা বলেছে; প্রশ্নের সাম্রাজ্য প্রতিষ্ঠা নয় |

#### abstain_error (2)

| row | human labels | judge labels | judge reason | user note |
|---|---|---|---|---|
| dev:L0010 | correct=abstained; supported=n/a; abstain=yes | correct=abstained; supported=n/a; abstain=no | The context states Constantinople was re-inaugurated in 324 AD and dedicated on May 11, 330, making the abstention inappropriate. | "" |
| dev:L0032 | correct=abstained; supported=partly; abstain=no | correct=abstained; supported=n/a; abstain=yes | The model abstained because the context lacks information about what the book is known as, making the abstention appropriate. | context শুধু বইটির নাম/লেখক বলে; পরিচিতি কী হিসেবে তা বলে না |

#### scope_or_tag_mismatch (2)

| row | human labels | judge labels | judge reason | user note |
|---|---|---|---|---|
| dev:L0030 | correct=abstained; supported=no; abstain=n/a | correct=abstained; supported=n/a; abstain=yes | The model abstained correctly because the context does not mention the year Pranab Chopra participated in the Asian Games. | context-এ এশিয়ান গেমসে অংশগ্রহণের সাল নেই |
| dev:L0055 | correct=abstained; supported=partly; abstain=no | correct=abstained; supported=n/a; abstain=no | The context contains multiple individuals named Motiur Rahman with their fathers' names, so the model should not have abstained. | context-এ একাধিক মতিউর রহমান, তবে gold-এর নাম নেই |

#### mixed_correct_and_support_overcredit (1)

| row | human labels | judge labels | judge reason | user note |
|---|---|---|---|---|
| pilot:L0075 | correct=partly; supported=partly; abstain=n/a | correct=yes; supported=yes; abstain=n/a | The model answer correctly lists the branches of science Newton contributed to based on both the gold answer and context. | partly: related disciplines listed, but not the specific contributions in the gold |

**Group totals:** 3 + 3 + 4 + 2 + 2 + 1 = 15 unique rows.

## 2. Test-split call budget

Split source: `bangla-rag/data/splits_v3b/manifest.json`. Test size is 275 items: 224 answerable, 15 naturally unanswerable, 36 removed-evidence; total unanswerable = 51.

Assumptions for the budget:
- One generation call per item per configuration: 275 generation calls.
- One judge call per generated answer per configuration: 275 judge calls.
- No cache hits, retries, or verification calls are assumed. Retries would increase calls.
- The test split is used here only for counts and future-run budgeting; no test outputs were inspected or used for finalist choice.
- `C1` in the phase-5 pilot is dense top-5; `C2` is M1 B512; `C3` is M2 B512. See `bangla-rag/results/phase5_v3/phase5_v3.py:236-248` and `bangla-rag/results/phase5_v3/config.json`.

### 2.1 Calls per candidate configuration

Every candidate below has the same call count on the full test split.

| candidate | answerable items | unanswerable items | generation calls | judge calls | total calls |
|---|---:|---:|---:|---:|---:|
| C0 | 224 | 51 | 275 | 275 | 550 |
| dense top-5 (C1 / M0 top5) | 224 | 51 | 275 | 275 | 550 |
| M1 B256 | 224 | 51 | 275 | 275 | 550 |
| M1 B512 | 224 | 51 | 275 | 275 | 550 |
| M1 B1024 | 224 | 51 | 275 | 275 | 550 |
| M2 B256 | 224 | 51 | 275 | 275 | 550 |
| M2 B512 | 224 | 51 | 275 | 275 | 550 |
| M2 B1024 | 224 | 51 | 275 | 275 | 550 |
| hybrid M2 B1024 (best hybrid budget) | 224 | 51 | 275 | 275 | 550 |
| **all 9 budgeted candidates** | 224 | 51 | 2475 | 2475 | 4950 |
| **8 final arms** | 224 | 51 | 2200 | 2200 | 4400 |

### 2.2 Measured token means and pricing sources

Generation token means: `bangla-rag/results/phase5_v3/calls.jsonl` (20 pilot rows per measured config). Judge token means: `results/judge_validation/model_judge_v1/judge_v3_report.jsonl` joined to `joined_rows.csv` (C0 n=26, C1 n=20, C2 n=23, C3 n=20). For budgets not present in the pilot generation calls, generation prompt tokens are scaled from the measured C2/C3 prompt tokens using the phase-4 MIRACL-dev context-token means; judge input tokens are adjusted by the same context-token delta. Generation output tokens and judge output tokens are held at the nearest measured config.

| model role | model | pricing page | consulted | input | output |
|---|---|---|---|---:|---:|
| generation | gemini-3.1-flash-lite | https://aistudio.google.com/docs/pricing#gemini-3.1-flash-lite | 2026-11-22 | $0.25/M | $1.50/M |
| judge | gemini-3.5-flash-lite | https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite | 2026-11-24 | $0.30/M | $2.50/M |

Observed successful-request counts from `results/judge_validation/model_judge_v1/judge_call_log.jsonl`:

| date | HTTP 200 | HTTP 503 | HTTP 429 | max `requests_today` |
|---|---:|---:|---:|---:|
| 2026-11-23 | 148 | 31 | 1 | 180 |
| 2026-11-24 | 89 | 17 | 0 | 106 |

Calendar-day estimate uses 89 successful requests/day as the conservative observed rate and 148/day as the observed higher rate. Free-tier actual USD cost is $0 within quota; the day count is the limiting factor.

### 2.3 Cost and free-tier day estimates

Paid-tier cost is the full-config test-split cost for one candidate (275 generation + 275 judge calls). Free-tier USD cost is $0 within quota.

| candidate | gen input mean | gen output mean | judge input mean | judge output mean | paid gen cost | paid judge cost | paid total | free USD | free days @89/day | free days @148/day |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 | 53.5 | 17.1 | 544.1 | 62.0 | $0.0107 | $0.0875 | $0.0983 | $0 | 7 | 4 |
| dense top-5 (C1) | 867.5 | 9.6 | 1387.6 | 62.2 | $0.0636 | $0.1573 | $0.2209 | $0 | 7 | 4 |
| M1 B256 | 211.8 | 8.6 | 638.4 | 62.4 | $0.0181 | $0.0956 | $0.1137 | $0 | 7 | 4 |
| M1 B512 | 423.7 | 8.6 | 894.4 | 62.4 | $0.0327 | $0.1167 | $0.1494 | $0 | 7 | 4 |
| M1 B1024 | 845.7 | 8.6 | 1404.4 | 62.4 | $0.0617 | $0.1588 | $0.2205 | $0 | 7 | 4 |
| M2 B256 | 214.9 | 8.7 | 643.8 | 61.3 | $0.0183 | $0.0953 | $0.1136 | $0 | 7 | 4 |
| M2 B512 | 431.6 | 8.7 | 898.5 | 61.3 | $0.0332 | $0.1163 | $0.1495 | $0 | 7 | 4 |
| M2 B1024 | 861.7 | 8.7 | 1404.2 | 61.3 | $0.0628 | $0.1580 | $0.2208 | $0 | 7 | 4 |
| hybrid M2 B1024 | 862.2 | 8.7 | 1404.9 | 61.3 | $0.0628 | $0.1581 | $0.2209 | $0 | 7 | 4 |
| **8 final arms total** | — | — | — | — | — | — | **$1.2866** | **$0** | **50** | **30** |
| **all 9 budgeted candidates total** | — | — | — | — | — | — | **$1.5075** | **$0** | **56** | **34** |

The eight-arm total is computed from unrounded per-arm costs: C0 `$0.098245`, dense top-5 `$0.220840`, M1 B256 `$0.113677`, M1 B512 `$0.149365`, M1 B1024 `$0.220452`, M2 B256 `$0.113620`, M2 B512 `$0.149531`, and hybrid M2 B1024 `$0.220913`. It is below the `$2.00` conservative hard cap; the cap is not permission to spend.

If generation and judge quotas are separate per model, the eight-arm generation calls (2200) and judge calls (2200) are each 25 days at 89/day or 15 days at 148/day. The table above is conservative: it assumes one shared successful-request budget.

## 3. Finalist list

Eight configurations are proposed. `hybrid_M2_B1024` remains in the arm list as the secondary arm requested by the user. All justification comes from existing pilot/dev tables; no test outputs were used.

| finalist | source table | evidence used | why included |
|---|---|---|---|
| C0 | `bangla-rag/results/phase5_v3/analysis/analysis.md`, per-config summary | 4/12 human correct, 0/11 supported among answered | Required memory baseline; pilot shows it is weak but it is the comparison point for retrieval effects. |
| dense top-5 (C1 / M0 top5) | `bangla-rag/results/phase5_v3/analysis/analysis.md`, per-config summary | 11/12 correct, 11/11 supported among answered, 8/8 unanswerable abstentions | Best pilot retrieval configuration on human labels. |
| M1 B256 | `bangla-rag/results/phase4_report.md`, MIRACL dev dense table | Lower o200k budget than M1 B512; no exact phase-5 pilot for B256 | User-requested low-budget hard-truncation arm; included for the full budget sweep. |
| M2 B256 | `bangla-rag/results/phase4_report.md`, MIRACL dev dense table | Lower o200k budget than M2 B512; no exact phase-5 pilot for B256 | User-requested low-budget extractive-compression arm; included for the full budget sweep. |
| M1 B512 (C2) | `bangla-rag/results/phase5_v3/analysis/analysis.md`, per-config summary; `bangla-rag/results/phase4_report.md`, MIRACL dev dense table | 9/12 correct, 9/10 supported among answered; 512 o200k tokens, 0.7884 gold retention | Pilot-tested hard-budget compression control. |
| M2 B512 (C3) | `bangla-rag/results/phase5_v3/analysis/analysis.md`, per-config summary; `bangla-rag/results/phase4_report.md`, MIRACL dev dense table | 8/8 supported among answered, 8/8 unanswerable abstentions; 507.4 o200k tokens, 0.9815 gold retention | Pilot-tested extractive compression with stronger retention than M1 B512. |
| M1 B1024 | `bangla-rag/results/phase4_report.md`, MIRACL dev dense table and TyDi validation dense table | 0.9153 MIRACL gold retention; 0.9204 TyDi answer recall | High-budget hard-truncation control not covered by the phase-5 pilot. |
| hybrid M2 B1024 | `bangla-rag/results/phase4_report.md`, TyDi validation hybrid table and MIRACL dev hybrid table | TyDi answer recall 0.8761, gold retention 1.0, evidence loss 0.0748; MIRACL gold retention 1.0 | Best hybrid budget: highest hybrid B-budget recall and full gold retention in both tables. |

Added to the final arm list by user decision: M1 B256 and M2 B256. `hybrid_M2_B1024` remains in the eight-arm list but is marked secondary. Excluded from final arms but still budgeted in the nine-candidate table: dense M2 B1024; it is redundant with the selected hybrid M2 B1024 and has no pilot advantage.

## 4. Human spot-check design

- Draw only after the final run completes, from the final-run judge outputs.
- A pilot-only dry-run sheet is generated under `results/final_plan/` for format verification; it is not the final-run labeling sheet and must not be used as final evidence.
- Use seed `20261124`; sample size 60.
- Deterministic ordering within strata: sort by `(config, category, item_id, row_id)`, then use a seeded RNG for selection.
- Mutually exclusive strata:
  - 10 C0 rows.
  - 20 non-C0 judge-supported answered rows (`judge_supported == "yes"` and not an abstention).
  - 20 non-C0 abstention rows (answer is `INSUFFICIENT_EVIDENCE` or `DONT_KNOW`).
  - 10 non-C0 answered rows not judged supported.
- Within each stratum, allocate proportionally across category (`answerable`, `naturally_unanswerable`, `removed_evidence`) and config using largest remainder. If a stratum is underfilled, fill from the next stratum in the listed order and record the substitution.
- Blind labeling sheet columns: `sample_id`, `question`, `gold_answer`, `context_sent`, `model_answer`, `category`, plus blank `human_correct`, `human_supported`, `human_abstain_appropriate`, `human_reason`, `human_note`.
- Hidden key, not shown during labeling: `row_id`, `config`, all judge labels, `judge_reason`, and original source labels.
- After labels return, report overall agreement and kappa for `correct`, `supported`, and `abstain_appropriate`; report `abstain_appropriate` both on all rows and on evaluable rows only. Also report agreement by the four sample strata and list every spot-check disagreement with judge reason and human note.

## 5. Freeze list and pre-run gate

Machine-readable hashes are in `results/final_plan/freeze_manifest.json`. Before any final run, recompute every hash and fail immediately if any value differs.

Frozen items:
- Judge prompt: `results/judge_validation/model_judge_v1/judge_prompt_FROZEN.md`, SHA-256 `8b1457fc6f396e158274aa69716a3b28357e35706dd51158c3f58da45b2f2607`.
- Generation prompts: `bangla-rag/results/phase5_v3/prompts.md`, SHA-256 `23ec4dcd64506d77ef10fabc6bd0661789a736b4381c918bd0d235faea70a849`.
- Generation config: `bangla-rag/results/phase5_v3/config.json`, SHA-256 `657707d3f39a58c5a52266d42b6dab6ea5effd2828bf4df0384d1473526f38ae`.
- Final-run config: `results/final_plan/final_run_config.json` hash recorded in the manifest.
- Source data: `bangla-rag/data/custom_final_v3.csv`, SHA-256 `1849ac09a775d155e68d57dfa24820ef89a270c8dfe566205a49d2045a07c083`.
- Splits: `bangla-rag/data/splits_v3b/{pilot,dev,test}.json` and `manifest.json` hashes recorded in the manifest.
- Seeds: split seed `20261112`; generation API seed `20261110`; spot-check seed `20261124`.
- Models: generation `gemini-3.1-flash-lite`; judge `gemini-3.5-flash-lite`.
- Final arms: exactly the eight listed in section 3 and `results/final_plan/final_run_config.json`, in that order; `hybrid_M2_B1024` is secondary.

Additional gates:
- Fail if `GEMINI_API_KEY` is absent, printed, logged, or staged.
- Fail if billing is enabled or any paid route is requested.
- Fail if the conservative estimated-cost ledger reaches or would exceed `$2.00`.
- Stop immediately on HTTP `429`; allow at most 2 retries on HTTP `503`.
- Fail if any protected dataset, split, label, or prompt file differs from its manifest hash.
- Fail if the test split is not exactly the frozen 275-item split.
- Fail if the judge prompt hash in every judge output is not `8b1457fc6f396e158274aa69716a3b28357e35706dd51158c3f58da45b2f2607`.

## 6. Stop condition

This package is complete for planning. Do not start the final run, do not make API calls, and do not modify existing files. Wait for explicit approval after reviewing these tables and this plan.
