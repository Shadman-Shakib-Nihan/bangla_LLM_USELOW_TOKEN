# Stage 3 follow-up 5 descriptive counts

## Integrity

| item | value |
|---|---|
| protected_hashes_before | 20 |
| protected_hashes_after | 20 |
| api_calls_made | 0 |
| sheet_rows | 64 |
| key_rows | 64 |

## 1. Schema validation

Values were stripped of leading/trailing whitespace and lowercased before validation.

| field | allowed_values | blank_count | invalid_count | blank_or_invalid_row_numbers |
|---|---|---|---|---|
| human_correct | abstained, no, partly, yes | 0 | 0 | none |
| human_supported | n/a, no, partly, yes | 0 | 0 | none |

No blanks or invalid entries were found.

## 2. Table A: raw human_supported x judge_supported

Model abstention is counted when `model_answer` is exactly `INSUFFICIENT_EVIDENCE` or `DONT_KNOW`.

### A0. Row and context/abstention counts

| split | rows | context_empty | context_NO_CONTEXT | context_empty_or_NO_CONTEXT | model_abstained | context_or_abstained |
|---|---|---|---|---|---|---|
| tune | 51 | 0 | 17 | 17 | 18 | 33 |
| report | 89 | 0 | 26 | 26 | 32 | 55 |
| audit | 60 | 10 | 0 | 10 | 20 | 30 |

### A-tune. raw human_supported x judge_supported

| human_supported | n/a | no | partly | yes | row_total |
|---|---|---|---|---|---|
| n/a | 30 | 0 | 0 | 0 | 30 |
| no | 3 | 0 | 0 | 0 | 3 |
| partly | 0 | 0 | 0 | 1 | 1 |
| yes | 0 | 0 | 0 | 17 | 17 |
| total | 33 | 0 | 0 | 18 | 51 |

### A-report. raw human_supported x judge_supported

| human_supported | n/a | no | partly | yes | row_total |
|---|---|---|---|---|---|
| n/a | 50 | 0 | 0 | 0 | 50 |
| no | 4 | 0 | 0 | 1 | 5 |
| partly | 2 | 0 | 0 | 3 | 5 |
| yes | 0 | 0 | 0 | 29 | 29 |
| total | 56 | 0 | 0 | 33 | 89 |

### A-audit. raw human_supported x judge_supported

| human_supported | n/a | no | partly | yes | row_total |
|---|---|---|---|---|---|
| n/a | 30 | 0 | 0 | 0 | 30 |
| no | 0 | 0 | 0 | 0 | 0 |
| partly | 0 | 0 | 1 | 1 | 2 |
| yes | 0 | 3 | 0 | 25 | 28 |
| total | 30 | 3 | 1 | 26 | 60 |

## 3. Table B: 64-row sheet raw contingency counts

Cells are raw counts from joined `labeling_sheet.csv` rows and `labeling_sheet_key.csv` fields.

### failed / dense_top5_C1 (n=11)

**human_correct x judge_correct**

| human_correct | yes | partly | no | abstained | row_total |
|---|---|---|---|---|---|
| yes | 0 | 1 | 1 | 0 | 2 |
| partly | 0 | 5 | 1 | 0 | 6 |
| no | 0 | 1 | 2 | 0 | 3 |
| abstained | 0 | 0 | 0 | 0 | 0 |
| total | 0 | 7 | 4 | 0 | 11 |

**human_supported x judge_supported**

| human_supported | n/a | no | partly | yes | row_total |
|---|---|---|---|---|---|
| n/a | 0 | 0 | 0 | 0 | 0 |
| no | 0 | 0 | 0 | 1 | 1 |
| partly | 0 | 0 | 0 | 1 | 1 |
| yes | 0 | 1 | 0 | 8 | 9 |
| total | 0 | 1 | 0 | 10 | 11 |

### failed / M1_B512 (n=10)

**human_correct x judge_correct**

| human_correct | yes | partly | no | abstained | row_total |
|---|---|---|---|---|---|
| yes | 0 | 0 | 1 | 0 | 1 |
| partly | 0 | 6 | 0 | 0 | 6 |
| no | 0 | 1 | 2 | 0 | 3 |
| abstained | 0 | 0 | 0 | 0 | 0 |
| total | 0 | 7 | 3 | 0 | 10 |

**human_supported x judge_supported**

| human_supported | n/a | no | partly | yes | row_total |
|---|---|---|---|---|---|
| n/a | 0 | 0 | 0 | 0 | 0 |
| no | 0 | 0 | 0 | 0 | 0 |
| partly | 0 | 0 | 0 | 1 | 1 |
| yes | 0 | 1 | 0 | 8 | 9 |
| total | 0 | 1 | 0 | 9 | 10 |

### failed / M2_B512 (n=13)

**human_correct x judge_correct**

| human_correct | yes | partly | no | abstained | row_total |
|---|---|---|---|---|---|
| yes | 0 | 0 | 0 | 0 | 0 |
| partly | 0 | 6 | 1 | 0 | 7 |
| no | 0 | 1 | 5 | 0 | 6 |
| abstained | 0 | 0 | 0 | 0 | 0 |
| total | 0 | 7 | 6 | 0 | 13 |

**human_supported x judge_supported**

| human_supported | n/a | no | partly | yes | row_total |
|---|---|---|---|---|---|
| n/a | 0 | 0 | 0 | 0 | 0 |
| no | 0 | 0 | 0 | 1 | 1 |
| partly | 0 | 0 | 0 | 0 | 0 |
| yes | 0 | 0 | 1 | 11 | 12 |
| total | 0 | 0 | 1 | 12 | 13 |

### positive_sample / dense_top5_C1 (n=12)

**human_correct x judge_correct**

| human_correct | yes | partly | no | abstained | row_total |
|---|---|---|---|---|---|
| yes | 12 | 0 | 0 | 0 | 12 |
| partly | 0 | 0 | 0 | 0 | 0 |
| no | 0 | 0 | 0 | 0 | 0 |
| abstained | 0 | 0 | 0 | 0 | 0 |
| total | 12 | 0 | 0 | 0 | 12 |

**human_supported x judge_supported**

| human_supported | n/a | no | partly | yes | row_total |
|---|---|---|---|---|---|
| n/a | 0 | 0 | 0 | 0 | 0 |
| no | 0 | 0 | 0 | 0 | 0 |
| partly | 0 | 0 | 0 | 0 | 0 |
| yes | 0 | 0 | 0 | 12 | 12 |
| total | 0 | 0 | 0 | 12 | 12 |

### positive_sample / M1_B512 (n=11)

**human_correct x judge_correct**

| human_correct | yes | partly | no | abstained | row_total |
|---|---|---|---|---|---|
| yes | 10 | 0 | 0 | 0 | 10 |
| partly | 1 | 0 | 0 | 0 | 1 |
| no | 0 | 0 | 0 | 0 | 0 |
| abstained | 0 | 0 | 0 | 0 | 0 |
| total | 11 | 0 | 0 | 0 | 11 |

**human_supported x judge_supported**

| human_supported | n/a | no | partly | yes | row_total |
|---|---|---|---|---|---|
| n/a | 0 | 0 | 0 | 0 | 0 |
| no | 0 | 0 | 0 | 0 | 0 |
| partly | 0 | 0 | 0 | 0 | 0 |
| yes | 0 | 0 | 0 | 11 | 11 |
| total | 0 | 0 | 0 | 11 | 11 |

### positive_sample / M2_B512 (n=7)

**human_correct x judge_correct**

| human_correct | yes | partly | no | abstained | row_total |
|---|---|---|---|---|---|
| yes | 7 | 0 | 0 | 0 | 7 |
| partly | 0 | 0 | 0 | 0 | 0 |
| no | 0 | 0 | 0 | 0 | 0 |
| abstained | 0 | 0 | 0 | 0 | 0 |
| total | 7 | 0 | 0 | 0 | 7 |

**human_supported x judge_supported**

| human_supported | n/a | no | partly | yes | row_total |
|---|---|---|---|---|---|
| n/a | 0 | 0 | 0 | 0 | 0 |
| no | 0 | 0 | 0 | 0 | 0 |
| partly | 0 | 0 | 0 | 0 | 0 |
| yes | 0 | 0 | 0 | 7 | 7 |
| total | 0 | 0 | 0 | 7 | 7 |

## 4. Table C: per-arm answerable item counts

Rows are the 224 answerable test items for each arm. `sheet_human_correct` marks whether the item is one of the 64 joined sheet rows and, if so, the raw human label. The raw records use `judge_correct=abstained` for abstained answers; that raw label is shown separately.

### dense_top5_C1 (answerable n=224)

| answer_status | judge_correct | not_in_sheet | sheet_human_correct=yes | sheet_human_correct=partly | sheet_human_correct=no | row_total |
|---|---|---|---|---|---|---|
| abstained | yes | 0 | 0 | 0 | 0 | 0 |
| abstained | partly | 0 | 0 | 0 | 0 | 0 |
| abstained | no | 0 | 0 | 0 | 0 | 0 |
| abstained | abstained | 32 | 0 | 0 | 0 | 32 |
| answered | yes | 169 | 12 | 0 | 0 | 181 |
| answered | partly | 0 | 1 | 5 | 1 | 7 |
| answered | no | 0 | 1 | 1 | 2 | 4 |
| answered | abstained | 0 | 0 | 0 | 0 | 0 |
| total |  | 201 | 14 | 6 | 3 | 224 |

### M1_B512 (answerable n=224)

| answer_status | judge_correct | not_in_sheet | sheet_human_correct=yes | sheet_human_correct=partly | sheet_human_correct=no | row_total |
|---|---|---|---|---|---|---|
| abstained | yes | 0 | 0 | 0 | 0 | 0 |
| abstained | partly | 0 | 0 | 0 | 0 | 0 |
| abstained | no | 0 | 0 | 0 | 0 | 0 |
| abstained | abstained | 33 | 0 | 0 | 0 | 33 |
| answered | yes | 170 | 10 | 1 | 0 | 181 |
| answered | partly | 0 | 0 | 6 | 1 | 7 |
| answered | no | 0 | 1 | 0 | 2 | 3 |
| answered | abstained | 0 | 0 | 0 | 0 | 0 |
| total |  | 203 | 11 | 7 | 3 | 224 |

### M2_B512 (answerable n=224)

| answer_status | judge_correct | not_in_sheet | sheet_human_correct=yes | sheet_human_correct=partly | sheet_human_correct=no | row_total |
|---|---|---|---|---|---|---|
| abstained | yes | 0 | 0 | 0 | 0 | 0 |
| abstained | partly | 0 | 0 | 0 | 0 | 0 |
| abstained | no | 0 | 0 | 0 | 0 | 0 |
| abstained | abstained | 44 | 0 | 0 | 0 | 44 |
| answered | yes | 160 | 7 | 0 | 0 | 167 |
| answered | partly | 0 | 0 | 6 | 1 | 7 |
| answered | no | 0 | 0 | 1 | 5 | 6 |
| answered | abstained | 0 | 0 | 0 | 0 | 0 |
| total |  | 204 | 7 | 7 | 6 | 224 |
