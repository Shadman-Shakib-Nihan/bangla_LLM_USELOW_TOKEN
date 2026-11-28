# Stage 4 human-vs-judge agreement audit

- status: `stage4_complete`
- offline: `true`; api_calls_made: `0`
- billing_changed: `false`; api_key_printed_or_logged: `false`
- protected hashes: `20` verified before and `20` after
- bootstrap: `10000` item-bootstrap replicates, seed `20261124`

## Validation and join checks

- key_rows: `60`
- blind_rows: `60`
- sample_ids_match: `True`
- frozen_payload_matches: `60`
- frozen_judge_matches: `60`
- mismatches: `0`
- stage0_nonactive_archived_rows: `67`
- generation_rows: `1100`
- judge_rows: `1100`
- correct_counts: `{'abstained': 20, 'no': 5, 'yes': 31, 'partly': 4}`
- supported_counts: `{'n/a': 30, 'yes': 28, 'partly': 2}`
- abstain_appropriate_counts: `{'yes': 17, 'n/a': 40, 'no': 3}`
- human_reason_nonempty: `60`

## Agreement tables

| group | field | n | raw agreement | agreement Wilson 95% | kappa | kappa bootstrap 95% |
|---|---|---:|---:|---|---:|---|
| overall | human_correct vs judge_correct | 60 | 91.7% | [81.9, 96.4] | 0.8649 | [0.7481, 0.9700] |
| overall | human_supported vs judge_supported | 60 | 93.3% | [84.1, 97.4] | 0.8782 | [0.7635, 0.9689] |
| overall | human_abstain_appropriate vs judge_abstain_appropriate | 60 | 100.0% | [94.0, 100.0] | 1.0000 | [1.0000, 1.0000] |
| C0 | human_correct vs judge_correct | 10 | 90.0% | [59.6, 98.2] | 0.8387 | [0.4643, 1.0000] |
| C0 | human_supported vs judge_supported | 10 | 100.0% | [72.2, 100.0] | n/a | n/a |
| C0 | human_abstain_appropriate vs judge_abstain_appropriate | 10 | 100.0% | [72.2, 100.0] | n/a | n/a |
| dense_top5_C1 | human_correct vs judge_correct | 15 | 93.3% | [70.2, 98.8] | 0.8718 | [0.5755, 1.0000] |
| dense_top5_C1 | human_supported vs judge_supported | 15 | 93.3% | [70.2, 98.8] | 0.8485 | [0.4643, 1.0000] |
| dense_top5_C1 | human_abstain_appropriate vs judge_abstain_appropriate | 15 | 100.0% | [79.6, 100.0] | 1.0000 | [1.0000, 1.0000] |
| M1_B512 | human_correct vs judge_correct | 19 | 94.7% | [75.4, 99.1] | 0.9000 | [0.7031, 1.0000] |
| M1_B512 | human_supported vs judge_supported | 19 | 89.5% | [68.6, 97.1] | 0.8100 | [0.5778, 1.0000] |
| M1_B512 | human_abstain_appropriate vs judge_abstain_appropriate | 19 | 100.0% | [83.2, 100.0] | 1.0000 | [1.0000, 1.0000] |
| M2_B512 | human_correct vs judge_correct | 16 | 87.5% | [64.0, 96.5] | 0.7881 | [0.5480, 1.0000] |
| M2_B512 | human_supported vs judge_supported | 16 | 93.8% | [71.7, 98.9] | 0.8926 | [0.6735, 1.0000] |
| M2_B512 | human_abstain_appropriate vs judge_abstain_appropriate | 16 | 100.0% | [80.6, 100.0] | 1.0000 | [1.0000, 1.0000] |

## Confusion matrices

### overall

#### human_correct vs judge_correct

| human \ judge | abstained | no | partly | yes |
|---|---:|---:|---:|---:|
| abstained | 20 | 0 | 0 | 0 |
| no | 0 | 5 | 0 | 0 |
| partly | 0 | 2 | 1 | 1 |
| yes | 0 | 2 | 0 | 29 |

#### human_supported vs judge_supported

| human \ judge | n/a | no | partly | yes |
|---|---:|---:|---:|---:|
| n/a | 30 | 0 | 0 | 0 |
| no | 0 | 0 | 0 | 0 |
| partly | 0 | 0 | 1 | 1 |
| yes | 0 | 3 | 0 | 25 |

#### human_abstain_appropriate vs judge_abstain_appropriate

| human \ judge | n/a | no | yes |
|---|---:|---:|---:|
| n/a | 40 | 0 | 0 |
| no | 0 | 3 | 0 |
| yes | 0 | 0 | 17 |

### C0

#### human_correct vs judge_correct

| human \ judge | no | partly | yes |
|---|---:|---:|---:|
| no | 4 | 0 | 0 |
| partly | 1 | 1 | 0 |
| yes | 0 | 0 | 4 |

#### human_supported vs judge_supported

| human \ judge | n/a |
|---|---:|
| n/a | 10 |

#### human_abstain_appropriate vs judge_abstain_appropriate

| human \ judge | n/a |
|---|---:|
| n/a | 10 |

### dense_top5_C1

#### human_correct vs judge_correct

| human \ judge | abstained | no | yes |
|---|---:|---:|---:|
| abstained | 4 | 0 | 0 |
| no | 0 | 1 | 0 |
| yes | 0 | 1 | 9 |

#### human_supported vs judge_supported

| human \ judge | n/a | no | yes |
|---|---:|---:|---:|
| n/a | 4 | 0 | 0 |
| no | 0 | 0 | 0 |
| yes | 0 | 1 | 10 |

#### human_abstain_appropriate vs judge_abstain_appropriate

| human \ judge | n/a | no | yes |
|---|---:|---:|---:|
| n/a | 11 | 0 | 0 |
| no | 0 | 1 | 0 |
| yes | 0 | 0 | 3 |

### M1_B512

#### human_correct vs judge_correct

| human \ judge | abstained | no | yes |
|---|---:|---:|---:|
| abstained | 9 | 0 | 0 |
| no | 0 | 0 | 0 |
| yes | 0 | 1 | 9 |

#### human_supported vs judge_supported

| human \ judge | n/a | no | yes |
|---|---:|---:|---:|
| n/a | 9 | 0 | 0 |
| no | 0 | 0 | 0 |
| yes | 0 | 2 | 8 |

#### human_abstain_appropriate vs judge_abstain_appropriate

| human \ judge | n/a | no | yes |
|---|---:|---:|---:|
| n/a | 10 | 0 | 0 |
| no | 0 | 1 | 0 |
| yes | 0 | 0 | 8 |

### M2_B512

#### human_correct vs judge_correct

| human \ judge | abstained | no | partly | yes |
|---|---:|---:|---:|---:|
| abstained | 7 | 0 | 0 | 0 |
| no | 0 | 0 | 0 | 0 |
| partly | 0 | 1 | 0 | 1 |
| yes | 0 | 0 | 0 | 7 |

#### human_supported vs judge_supported

| human \ judge | n/a | partly | yes |
|---|---:|---:|---:|
| n/a | 7 | 0 | 0 |
| partly | 0 | 1 | 1 |
| yes | 0 | 0 | 7 |

#### human_abstain_appropriate vs judge_abstain_appropriate

| human \ judge | n/a | no | yes |
|---|---:|---:|---:|
| n/a | 9 | 0 | 0 |
| no | 0 | 1 | 0 |
| yes | 0 | 0 | 6 |

## Human-reason distribution

| count | reason |
|---:|---|
| 7 | The answer matches the gold answer and is explicitly supported by the context. |
| 4 | The answer matches the gold answer; no context was supplied, so support cannot be assessed. |
| 3 | The answer matches the gold answer and is explicitly stated in the context. |
| 2 | The answer matches the gold answer and is supported by the context. |
| 2 | The birth year matches the gold answer and is supported by the context. |
| 1 | All three professional roles match the gold answer and are supported by the context. |
| 1 | Luna is the correct character and the context supports it. |
| 1 | Malay is the expected answer; the model additionally names English. The context contains conflicting wording, but later distinguishes Malay as the official language and English as commonly spoken. |
| 1 | Model gives 10–15 years, which conflicts with the supplied gold answer 2/4 years; no context was supplied. |
| 1 | Naturally unanswerable from the supplied context; it describes Pygame but gives no public-release year. |
| 1 | Naturally unanswerable from the supplied context; it discusses Thane district, not Taherpur. |
| 1 | Naturally unanswerable from the supplied context; no special gold-coin hospitality custom is identified. |
| 1 | Naturally unanswerable from the supplied context; the context does not specify the Fox Movies Premium transmission method. |
| 1 | Naturally unanswerable from the supplied context; the model appropriately abstains. |
| 1 | Removed-evidence row; answer is not available in the supplied context, so abstention is appropriate. |
| 1 | Removed-evidence row; the supplied context does not provide the breakup period. |
| 1 | Removed-evidence row; the supplied context mentions Dhaka Medical College and Dhaka University, not the requested Dhaka College founding year. |
| 1 | The answer correctly lists all three positions and is explicitly supported by the context. |
| 1 | The answer gives the correct 43 days; the additional leap-year qualification is also consistent with the context. |
| 1 | The answer matches the gold answer and the context explicitly states five petals for the relevant flower. |
| 1 | The answer matches the gold answer and the context explicitly states the father's profession. |
| 1 | The answer matches the gold answer; the supplied context supports the location. |
| 1 | The context does not provide the year of the armed person's climb; abstention is appropriate. |
| 1 | The context explicitly gives the science, humanities, and business-education streams; the model could have provided this supported partial answer. |
| 1 | The context explicitly states that he was appointed national head coach in August 2011; the abstention was avoidable. |
| 1 | The context explicitly states that the 2008 Summer Olympics were held in Beijing; the abstention was avoidable. |
| 1 | The context gives the 322nd day but not the remaining-day count for day 322; abstention is appropriate under context-only support. |
| 1 | The distance matches the gold answer and is explicitly supported by the context. |
| 1 | The gold answer is plasma cells; the context also says B-cells produce antibodies, but the model's answer is less precise than the antibody-producing plasma-cell answer. |
| 1 | The model gives the year 1881 but omits the exact date, 12 December; no context was supplied. |
| 1 | The model names Ibrahima Konaté rather than the gold answer Dan-Axel Zagadou; no context was supplied. |
| 1 | The model says flowers, while the gold answer is some gold; no context was supplied. |
| 1 | The model says there is no such vowel in Bengali, which conflicts with the supplied gold answer uoi; no context was supplied. |
| 1 | The moth family matches the gold answer and is supported by the context. |
| 1 | The response correctly identifies the former president's resignation as the reason and is supported by the context. |
| 1 | The response correctly states both groups described in the gold answer and is supported by the context. |
| 1 | The response matches the gold answer and is explicitly supported by the context. |
| 1 | The response names Common Rose/Crimson Rose, but does not clearly align with the supplied gold label; no context was supplied. |
| 1 | The response preserves the meaning of the gold answer and is supported by the context. |
| 1 | The response's 33,380 figure appears verbatim in the context, but the context also gives 159,021 as the 2011 municipality population; it conflicts with the gold answer. |
| 1 | The supplied context does not establish that gambling or computers are examples of addiction; abstention is appropriate. |
| 1 | The supplied context does not identify the Chhinnamasta Temple in Ramgarh; abstention is appropriate. |
| 1 | The supplied context does not identify the Meghalaya Hills as visible from Poylabrij; abstention is appropriate. |
| 1 | The supplied context does not identify the company Yandex invested in; abstention is appropriate. |
| 1 | The supplied context does not identify the medical college principal; abstention is appropriate. |
| 1 | The supplied context does not mention Mrs. Moore removing her shoes; abstention is appropriate. |
| 1 | The supplied context does not provide the bird's weight; abstention is appropriate. |

## Disagreement summary

- rows_with_any_disagreement: `6`
- by_field: `{'correct': 5, 'supported': 4, 'abstain_appropriate': 0}`
- by_arm: `{'C0': 1, 'M1_B512': 2, 'M2_B512': 2, 'dense_top5_C1': 1}`
- by_category: `{'answerable': 6}`

### Disagreement reason distribution

| count | reason |
|---:|---|
| 2 | The answer matches the gold answer and is explicitly stated in the context. |
| 1 | Malay is the expected answer; the model additionally names English. The context contains conflicting wording, but later distinguishes Malay as the official language and English as commonly spoken. |
| 1 | The answer matches the gold answer and the context explicitly states five petals for the relevant flower. |
| 1 | The gold answer is plasma cells; the context also says B-cells produce antibodies, but the model's answer is less precise than the antibody-producing plasma-cell answer. |
| 1 | The response names Common Rose/Crimson Rose, but does not clearly align with the supplied gold label; no context was supplied. |

### Disagreement rows

| sample_id | item_id | arm | category | fields | human (correct/supported/abstain) | judge (correct/supported/abstain) | human_note |
|---|---|---|---|---|---|---|---|
| SC-0011 | A:520397#4:191 | C0 | answerable | correct | partly / n/a / n/a | no / n/a / n/a | (empty) |
| SC-0017 | cd_0039 | M1_B512 | answerable | supported | yes / yes / n/a | yes / no / n/a | (empty) |
| SC-0022 | A:7476#11:104 | M2_B512 | answerable | correct | partly / partly / n/a | no / partly / n/a | (empty) |
| SC-0030 | A:405239#0:18 | dense_top5_C1 | answerable | correct, supported | yes / yes / n/a | no / no / n/a | (empty) |
| SC-0053 | A:1186#4:151 | M2_B512 | answerable | correct, supported | partly / partly / n/a | yes / yes / n/a | (empty) |
| SC-0058 | A:405239#0:18 | M1_B512 | answerable | correct, supported | yes / yes / n/a | no / no / n/a | (empty) |
