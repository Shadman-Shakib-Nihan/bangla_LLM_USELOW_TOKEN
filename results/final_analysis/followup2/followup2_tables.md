# Stage 3 follow-up 2

## 1. Removal-based items with hidden gold

| arm | hidden_gold_in_context | n | abstained_n | answered_n | answered_matches_gold_n | answered_not_matches_gold_n | answering_rate |
|---|---|---|---|---|---|---|---|
| C0 | yes | 0 | 0 | 0 | 0 | 0 | n/a |
| C0 | no | 36 | 0 | 36 | 5 | 31 | 1.0000 |
| dense_top5_C1 | yes | 14 | 2 | 12 | 8 | 4 | 0.8571 |
| dense_top5_C1 | no | 22 | 18 | 4 | 0 | 4 | 0.1818 |
| M1_B512 | yes | 10 | 2 | 8 | 6 | 2 | 0.8000 |
| M1_B512 | no | 26 | 22 | 4 | 0 | 4 | 0.1538 |
| M2_B512 | yes | 10 | 2 | 8 | 7 | 1 | 0.8000 |
| M2_B512 | no | 26 | 16 | 10 | 0 | 10 | 0.3846 |

## 2. Wilson/CI revisions

| metric | arm | n | estimate | 95% CI | method |
|---|---|---|---|---|---|
| Answer-evidence recall (answerable) | C0 | 224 | n/a | n/a | n/a |
| Answer-evidence recall (answerable) | dense_top5_C1 | 224 | 0.8839 | [0.8354, 0.9195] | Wilson 95% |
| Answer-evidence recall (answerable) | M1_B512 | 224 | 0.8616 | [0.8103, 0.9008] | Wilson 95% |
| Answer-evidence recall (answerable) | M2_B512 | 224 | 0.8125 | [0.7563, 0.8582] | Wilson 95% |
| Faithfulness: supported=yes among answered answerable | C0 | 223 | n/a | n/a | n/a |
| Faithfulness: supported=yes among answered answerable | dense_top5_C1 | 192 | 0.9948 | [0.9711, 0.9991] | Wilson 95% |
| Faithfulness: supported=yes among answered answerable | M1_B512 | 191 | 0.9895 | [0.9626, 0.9971] | Wilson 95% |
| Faithfulness: supported=yes among answered answerable | M2_B512 | 180 | 0.9944 | [0.9692, 0.9990] | Wilson 95% |
| Wrong abstention (answerable) | C0 | 224 | 0.0045 | [0.0008, 0.0248] | Wilson 95% |
| Wrong abstention (answerable) | dense_top5_C1 | 224 | 0.1429 | [0.1030, 0.1947] | Wilson 95% |
| Wrong abstention (answerable) | M1_B512 | 224 | 0.1473 | [0.1069, 0.1997] | Wilson 95% |
| Wrong abstention (answerable) | M2_B512 | 224 | 0.1964 | [0.1497, 0.2534] | Wilson 95% |
| Correct abstention: hand-written unanswerable | C0 | 15 | 0.1333 | [0.0374, 0.3788] | Wilson 95% |
| Correct abstention: hand-written unanswerable | dense_top5_C1 | 15 | 0.9333 | [0.7018, 0.9881] | Wilson 95% |
| Correct abstention: hand-written unanswerable | M1_B512 | 15 | 1.0000 | [0.7961, 1.0000] | Wilson 95% |
| Correct abstention: hand-written unanswerable | M2_B512 | 15 | 1.0000 | [0.7961, 1.0000] | Wilson 95% |
| Correct abstention: removal-based unanswerable | C0 | 36 | 0.0000 | [0.0000, 0.0964] | Wilson 95% |
| Correct abstention: removal-based unanswerable | dense_top5_C1 | 36 | 0.5556 | [0.3958, 0.7046] | Wilson 95% |
| Correct abstention: removal-based unanswerable | M1_B512 | 36 | 0.6667 | [0.5033, 0.7979] | Wilson 95% |
| Correct abstention: removal-based unanswerable | M2_B512 | 36 | 0.5000 | [0.3447, 0.6553] | Wilson 95% |
| Judge abstain-appropriate: hand-written unanswerable | C0 | 15 | 0.1333 | [0.0374, 0.3788] | Wilson 95% |
| Judge abstain-appropriate: hand-written unanswerable | dense_top5_C1 | 15 | 0.9333 | [0.7018, 0.9881] | Wilson 95% |
| Judge abstain-appropriate: hand-written unanswerable | M1_B512 | 15 | 1.0000 | [0.7961, 1.0000] | Wilson 95% |
| Judge abstain-appropriate: hand-written unanswerable | M2_B512 | 15 | 0.9333 | [0.7018, 0.9881] | Wilson 95% |
| Judge abstain-appropriate: removal-based unanswerable | C0 | 36 | 0.0000 | [0.0000, 0.0964] | Wilson 95% |
| Judge abstain-appropriate: removal-based unanswerable | dense_top5_C1 | 36 | 0.4722 | [0.3199, 0.6299] | Wilson 95% |
| Judge abstain-appropriate: removal-based unanswerable | M1_B512 | 36 | 0.6111 | [0.4486, 0.7522] | Wilson 95% |
| Judge abstain-appropriate: removal-based unanswerable | M2_B512 | 36 | 0.4722 | [0.3199, 0.6299] | Wilson 95% |
| Hallucination: answered unanswerable item | C0 | 51 | 0.9608 | [0.8678, 0.9892] | Wilson 95% |
| Hallucination: answered unanswerable item | dense_top5_C1 | 51 | 0.3333 | [0.2197, 0.4703] | Wilson 95% |
| Hallucination: answered unanswerable item | M1_B512 | 51 | 0.2353 | [0.1400, 0.3676] | Wilson 95% |
| Hallucination: answered unanswerable item | M2_B512 | 51 | 0.3529 | [0.2363, 0.4901] | Wilson 95% |

All other metric rows remain on the frozen cluster-bootstrap method; see `interval_revisions.csv`.

## 3. Abstention on 224 answerable items

| arm | abstention_n | appropriate_n | appropriate_rate_of_224 | appropriate_wilson95 | inappropriate_n | inappropriate_rate_of_224 | inappropriate_wilson95 |
|---|---|---|---|---|---|---|---|
| C0 | 1 | 1 | 0.0045 | [0.0008, 0.0248] | 0 | 0.0000 | [0.0000, 0.0169] |
| dense_top5_C1 | 32 | 24 | 0.1071 | [0.0731, 0.1545] | 8 | 0.0357 | [0.0182, 0.0689] |
| M1_B512 | 33 | 29 | 0.1295 | [0.0917, 0.1797] | 4 | 0.0179 | [0.0070, 0.0450] |
| M2_B512 | 44 | 33 | 0.1473 | [0.1069, 0.1997] | 11 | 0.0491 | [0.0276, 0.0858] |

## 4. Judge-correct answers with gold absent from context

| arm | n | supported_yes_paraphrase_n | supported_na_possible_memory_n | supported_partly_n | supported_no_n | supported_other_n |
|---|---|---|---|---|---|---|
| C0 | 106 | 0 | 106 | 0 | 0 | 0 |
| dense_top5_C1 | 0 | 0 | 0 | 0 | 0 | 0 |
| M1_B512 | 0 | 0 | 0 | 0 | 0 | 0 |
| M2_B512 | 2 | 2 | 0 | 0 | 0 | 0 |

## 5. Multiplicity

Primary comparisons: M1_B512 - dense_top5_C1; M1_B512 - M2_B512; dense_top5_C1 - C0; M1_B512 - C0; M2_B512 - C0.

| outcome | comparison | test_class | n | delta | raw_ci95 | raw_p_bootstrap | holm_adjusted_p |
|---|---|---|---|---|---|---|---|
| judge_correct_yes_answerable | M1_B512 - dense_top5_C1 | primary | 224 | 0.0000 | [-0.0312, 0.0312] | 1.000000 | n/a |
| judge_correct_yes_answerable | M1_B512 - M2_B512 | primary | 224 | 0.0625 | [0.0134, 0.1161] | 0.018000 | n/a |
| judge_correct_yes_answerable | dense_top5_C1 - C0 | primary | 224 | 0.3348 | [0.2545, 0.4152] | 0.000100 | n/a |
| judge_correct_yes_answerable | M1_B512 - C0 | primary | 224 | 0.3348 | [0.2545, 0.4152] | 0.000100 | n/a |
| judge_correct_yes_answerable | M2_B512 - C0 | primary | 224 | 0.2723 | [0.1920, 0.3527] | 0.000100 | n/a |
| judge_correct_yes_answerable | dense_top5_C1 - M2_B512 | secondary_remaining | 224 | 0.0625 | [0.0134, 0.1116] | 0.013400 | 0.013400 |
| judge_correct_yes_or_partly_answerable | M1_B512 - dense_top5_C1 | primary | 224 | 0.0000 | [-0.0268, 0.0268] | 1.000000 | n/a |
| judge_correct_yes_or_partly_answerable | M1_B512 - M2_B512 | primary | 224 | 0.0625 | [0.0134, 0.1116] | 0.015600 | n/a |
| judge_correct_yes_or_partly_answerable | dense_top5_C1 - C0 | primary | 224 | 0.3036 | [0.2232, 0.3839] | 0.000100 | n/a |
| judge_correct_yes_or_partly_answerable | M1_B512 - C0 | primary | 224 | 0.3036 | [0.2277, 0.3795] | 0.000100 | n/a |
| judge_correct_yes_or_partly_answerable | M2_B512 - C0 | primary | 224 | 0.2411 | [0.1562, 0.3214] | 0.000100 | n/a |
| judge_correct_yes_or_partly_answerable | dense_top5_C1 - M2_B512 | secondary_remaining | 224 | 0.0625 | [0.0179, 0.1116] | 0.011000 | 0.011000 |

The Holm family contains one secondary test per outcome; adjusted p equals raw p.

## 6. M2 failure diagnosis: 22 dense-hit/M2-miss items

| stat | value |
|---|---|
| failure_items | 22 |
| top10_passages | 220 |
| top10_sentences_total | 1356 |
| sentences_per_passage_mean | 6.1636 |
| sentences_per_passage_min | 1 |
| sentences_per_passage_max | 31 |
| danda_boundaries | 1337 |
| other_boundaries | 51 |
| danda_boundary_share | 0.9633 |
| other_boundary_share | 0.0367 |
| passages_with_danda_share | 0.9909 |
| passages_with_other_share | 0.1364 |

Full item-level kept sentences, gold-bearing sentences, M2 score ranks, and source groups are in `m2_failure_detail.csv`.


### M1 vs M2 answer-evidence recall by source group

| source_group | arm | answerable_n | gold_in_context_n | recall | wilson95 |
|---|---|---|---|---|---|
| TyDi | M1_B512 | 133 | 115 | 0.8647 | [0.7962, 0.9126] |
| TyDi | M2_B512 | 133 | 108 | 0.8120 | [0.7372, 0.8693] |
| drafted | M1_B512 | 91 | 78 | 0.8571 | [0.7708, 0.9146] |
| drafted | M2_B512 | 91 | 74 | 0.8132 | [0.7210, 0.8800] |

### Frozen contexts below 512 o200k tokens

| subset | arm | n | below_512_n | below_512_share | at_or_above_512_n | mean_o200k_tokens |
|---|---|---|---|---|---|---|
| all_275 | C0 | 275 | 275 | 1.0000 | 0 | 0.00 |
| all_275 | dense_top5_C1 | 275 | 24 | 0.0873 | 251 | 1112.96 |
| all_275 | M1_B512 | 275 | 5 | 0.0182 | 270 | 510.29 |
| all_275 | M2_B512 | 275 | 250 | 0.9091 | 25 | 504.66 |
| answerable_224 | C0 | 224 | 224 | 1.0000 | 0 | 0.00 |
| answerable_224 | dense_top5_C1 | 224 | 23 | 0.1027 | 201 | 1081.54 |
| answerable_224 | M1_B512 | 224 | 5 | 0.0223 | 219 | 509.90 |
| answerable_224 | M2_B512 | 224 | 207 | 0.9241 | 17 | 503.88 |
| unanswerable_51 | C0 | 51 | 51 | 1.0000 | 0 | 0.00 |
| unanswerable_51 | dense_top5_C1 | 51 | 1 | 0.0196 | 50 | 1250.96 |
| unanswerable_51 | M1_B512 | 51 | 0 | 0.0000 | 51 | 512.00 |
| unanswerable_51 | M2_B512 | 51 | 43 | 0.8431 | 8 | 508.12 |

## 7. Cost table

| arm | gen_input_tokens | gen_output_thinking_tokens | gen_cost_usd | judge_cost_usd | total_cost_usd | strict_accuracy_all | strict_accuracy_answerable | cost_per_all_correct_usd | cost_per_answerable_correct_usd |
|---|---|---|---|---|---|---|---|---|---|
| C0 | 14049 | 4778 | 0.010679 | 0.087264 | 0.097943 | 0.3927 | 0.4732 | 0.000907 | 0.000924 |
| dense_top5_C1 | 235346 | 2369 | 0.062390 | 0.152203 | 0.214593 | 0.7818 | 0.8080 | 0.000998 | 0.001186 |
| M1_B512 | 117558 | 2235 | 0.032742 | 0.116359 | 0.149101 | 0.8000 | 0.8080 | 0.000678 | 0.000824 |
| M2_B512 | 117358 | 2174 | 0.032289 | 0.115024 | 0.147314 | 0.7273 | 0.7455 | 0.000737 | 0.000882 |

## 8. Judge validation denominators

| split | items | total_rows_evaluated | human_unsupported_n | human_wrong_n | abstention_evaluable_n | abstention_yes_n | abstention_no_n | abstention_na_n |
|---|---|---|---|---|---|---|---|---|
| tune | 21 | 51 | 3 | 9 | 17 | 13 | 4 | 34 |
| report | 32 | 89 | 5 | 17 | 32 | 30 | 2 | 57 |

Strict definitions: unsupported = human_supported == no; wrong = human_correct == no; abstention-evaluable = abstain_appropriate in {yes, no}.
