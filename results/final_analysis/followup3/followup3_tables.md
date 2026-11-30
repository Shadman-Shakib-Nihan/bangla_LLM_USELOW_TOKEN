# Stage 3 follow-up 3

## Integrity

| item | value |
|---|---|
| protected_hashes_before | 20 |
| protected_hashes_after | 20 |
| api_calls_made | 0 |
| bootstrap_resamples | 10000 |
| bootstrap_p_floor_display | <0.001 |

## 1. Holm correction

Bootstrap p-values use 10,000 resamples; raw p at the floor (0.000100) is displayed as `<0.001`.

### judge_correct_yes_answerable

| comparison | test_class | n | delta | raw_ci95 | raw_p | holm5_p | holm6_p | resamples |
|---|---|---|---|---|---|---|---|---|
| M1_B512 - dense_top5_C1 | primary | 224 | 0.000000 | [-0.031250, 0.031250] | 1.000000 | 1.000000 | 1.000000 | 10000 |
| M1_B512 - M2_B512 | primary | 224 | 0.062500 | [0.013393, 0.116071] | 0.018000 | 0.036000 | 0.040200 | 10000 |
| dense_top5_C1 - C0 | primary | 224 | 0.334821 | [0.254464, 0.415179] | <0.001 | 0.000500 | 0.000600 | 10000 |
| M1_B512 - C0 | primary | 224 | 0.334821 | [0.254464, 0.415179] | <0.001 | 0.000500 | 0.000600 | 10000 |
| M2_B512 - C0 | primary | 224 | 0.272321 | [0.191964, 0.352679] | <0.001 | 0.000500 | 0.000600 | 10000 |
| dense_top5_C1 - M2_B512 | secondary_remaining | 224 | 0.062500 | [0.013393, 0.111607] | 0.013400 | n/a | 0.040200 | 10000 |

### judge_correct_yes_or_partly_answerable

| comparison | test_class | n | delta | raw_ci95 | raw_p | holm5_p | holm6_p | resamples |
|---|---|---|---|---|---|---|---|---|
| M1_B512 - dense_top5_C1 | primary | 224 | 0.000000 | [-0.026786, 0.026786] | 1.000000 | 1.000000 | 1.000000 | 10000 |
| M1_B512 - M2_B512 | primary | 224 | 0.062500 | [0.013393, 0.111607] | 0.015600 | 0.031200 | 0.033000 | 10000 |
| dense_top5_C1 - C0 | primary | 224 | 0.303571 | [0.223214, 0.383929] | <0.001 | 0.000500 | 0.000600 | 10000 |
| M1_B512 - C0 | primary | 224 | 0.303571 | [0.227679, 0.379464] | <0.001 | 0.000500 | 0.000600 | 10000 |
| M2_B512 - C0 | primary | 224 | 0.241071 | [0.156250, 0.321429] | <0.001 | 0.000500 | 0.000600 | 10000 |
| dense_top5_C1 - M2_B512 | secondary_remaining | 224 | 0.062500 | [0.017857, 0.111607] | 0.011000 | n/a | 0.033000 | 10000 |

## 2. M2 parity check

| path | role | sha256 | usage |
|---|---|---|---|
| bangla-rag/experiments/phase4_context_compression.py | Phase 4 O200k/E5Encoder/m1_with_spans; final-run imports the same module | 2f3ea28dfbc3c401d91f1e2c6d3dfdb88a314fd5d82b97ff9f90039df9ad0a1f | same physical file |
| bangla-rag/src/compression.py | m2_e5, split_sentences, build_candidates, contains_answer, m1_hard_budget | 2db457cd73ca134a376259bb17abce550a58dac95693d847e0717c41108065c0 | same physical module |
| bangla-rag/src/batch2_text.py | E5_QUERY_PREFIX | 251de0b341fd101bc400708785aeaf1ed20d3ea93f3cd68bf8be2a419a6f70da | same physical module |
| results/final_run/run_final.py | final-run build_contexts caller | e6221817b4e0e9d7453d5e48a419c9b2d93a1eb2aa454c2c96eacd9630134714 | final-run only |
| results/final_plan/final_run_config.json | frozen budgets and active arms | e8ef0d4251c108e7d40ca3e2adf44d1c786ebd75e39ab93bb6b81047936de0c4 | final-run only |

### Parity checks

| item | phase4 | final_run | evidence | result |
|---|---|---|---|---|
| M2 selection code | src.compression.m2_e5 | src.compression.m2_e5 imported by results/final_run/run_final.py | same compression.py SHA-256; both call m2_e5 with O200k count/truncate | same |
| M1 selection code | phase4_context_compression.m1_with_spans | src.compression.m1_hard_budget | identical contexts on 133/133 items | different function; same context at 512 tokens |
| Sentence splitter | src.compression.split_sentences | src.compression.split_sentences | same compression.py SHA-256 | same |
| Budget tokenizer | phase4_context_compression.O200k | phase4_context_compression.O200k imported by run_final.py | o200k_base; tiktoken 0.14.0 | same |
| Budget | 512 o200k tokens | 512 o200k tokens | frozen final_run_config.json budgets {256,512,1024} | same |
| Passage top-k | first 10 from frozen phase3 top-100 ranking | first 10 from recomputed dense top-100 ranking | dense top-10 hash matched frozen context on 133/133 items | same top-k; different retrieval provenance |
| Sentence scorer | cached Phase 3 query vectors and E5 sentence vectors | E5(QUERY_PREFIX + question) and E5('passage: ' + sentence) computed offline | M2 context matched frozen context on 133/133 items | different query-vector source for A-test items |
| M2 sentence order | restore selected sentences to original passage/sentence order | same m2_e5 ordering | same compression.py SHA-256 | same |
| Answer matcher | src.compression.contains_answer normalization | src.phase5_eval.normalize_answer punctuation stripping | different normalization functions | different metric implementation; Phase 4 matcher used in this check |

### Offline Phase 4 M1/M2 recall on 133 A-prefixed TyDi test items

| method | n_items | answer_string_recall_n | answer_string_recall | wilson95 | matcher | budget_tokenizer | sentence_splitter | top_k |
|---|---|---|---|---|---|---|---|---|
| Phase 4 M1 at 512 o200k | 133 | 115 | 0.8647 | [0.7962, 0.9126] | src.compression.contains_answer | o200k_base | src.compression.split_sentences | 10 |
| Phase 4 M2 at 512 o200k | 133 | 108 | 0.8120 | [0.7372, 0.8693] | src.compression.contains_answer | o200k_base | src.compression.split_sentences | 10 |

### Parity summary

| stat | value |
|---|---|
| ty_di_test_items | 133 |
| dense_top10_hash_matches | 133 |
| m1_phase4_vs_final_function_matches | 133 |
| m1_vs_frozen_context_matches | 133 |
| m2_vs_frozen_context_matches | 133 |
| e5_model | intfloat/multilingual-e5-small |
| e5_query_prefix | query:  |
| e5_sentence_prefix | passage:  |
| e5_max_seq_len | 512 |
| o200k_version | 0.14.0 |
| api_calls_made | 0 |

Full item-level parity evidence is in `phase4_tydi_parity_detail.csv`.


## 3. Judge sensitivity

- unsupported / strict: Human says the answer is not supported (supported=no); the judge agrees only if it also says no.
- unsupported / broader: A row counts if either human or judge flags less-than-full support (no or partly); the judge agrees when both labels are in that set.
- wrong / strict: Human says the answer is wrong (correct=no); the judge agrees only if it also says no.
- wrong / broader: A row counts if either human or judge flags the answer as not fully correct (no or partly); the judge agrees when both labels are in that set.
- abstention_evaluable / strict: Human marks abstention applicable (yes or no); the judge agrees only if its yes/no label equals the human label.
- abstention_evaluable / broader: A row counts if either human or judge marks abstention applicable (yes or no); the judge agrees only if its label equals the human label, so judge-only applicability is a disagreement.

### Agreement with Wilson 95% CIs

| split | metric | definition | n_rows | judge_agrees_n | judge_disagrees_n | agreement | wilson95 | human_rule | judge_agree_rule |
|---|---|---|---|---|---|---|---|---|---|
| tune | unsupported | strict | 3 | 0 | 3 | 0.0000 | [0.0000, 0.5615] | {no} | {no} |
| tune | unsupported | broader | 4 | 0 | 4 | 0.0000 | [0.0000, 0.4899] | {no, partly} | {no, partly} |
| tune | wrong | strict | 9 | 8 | 1 | 0.8889 | [0.5650, 0.9801] | {no} | {no} |
| tune | wrong | broader | 12 | 8 | 4 | 0.6667 | [0.3906, 0.8619] | {no, partly} | {no, partly} |
| tune | abstention_evaluable | strict | 17 | 16 | 1 | 0.9412 | [0.7302, 0.9895] | {no, yes} | {no, yes} |
| tune | abstention_evaluable | broader | 18 | 16 | 2 | 0.8889 | [0.6720, 0.9690] | {no, yes} | {no, yes} |
| report | unsupported | strict | 5 | 0 | 5 | 0.0000 | [0.0000, 0.4345] | {no} | {no} |
| report | unsupported | broader | 10 | 0 | 10 | 0.0000 | [0.0000, 0.2775] | {no, partly} | {no, partly} |
| report | wrong | strict | 17 | 16 | 1 | 0.9412 | [0.7302, 0.9895] | {no} | {no} |
| report | wrong | broader | 25 | 17 | 8 | 0.6800 | [0.4841, 0.8279] | {no, partly} | {no, partly} |
| report | abstention_evaluable | strict | 32 | 30 | 2 | 0.9375 | [0.7985, 0.9827] | {no, yes} | {no, yes} |
| report | abstention_evaluable | broader | 33 | 30 | 3 | 0.9091 | [0.7643, 0.9686] | {no, yes} | {no, yes} |

### Confusion counts

| split | metric | definition | human_label | judge_label | n |
|---|---|---|---|---|---|
| tune | unsupported | strict | no | n/a | 3 |
| tune | unsupported | strict | no | no | 0 |
| tune | unsupported | strict | no | partly | 0 |
| tune | unsupported | strict | no | yes | 0 |
| tune | unsupported | broader | n/a | n/a | 0 |
| tune | unsupported | broader | n/a | no | 0 |
| tune | unsupported | broader | n/a | partly | 0 |
| tune | unsupported | broader | n/a | yes | 0 |
| tune | unsupported | broader | no | n/a | 3 |
| tune | unsupported | broader | no | no | 0 |
| tune | unsupported | broader | no | partly | 0 |
| tune | unsupported | broader | no | yes | 0 |
| tune | unsupported | broader | partly | n/a | 0 |
| tune | unsupported | broader | partly | no | 0 |
| tune | unsupported | broader | partly | partly | 0 |
| tune | unsupported | broader | partly | yes | 1 |
| tune | unsupported | broader | yes | n/a | 0 |
| tune | unsupported | broader | yes | no | 0 |
| tune | unsupported | broader | yes | partly | 0 |
| tune | unsupported | broader | yes | yes | 0 |
| tune | wrong | strict | no | abstained | 0 |
| tune | wrong | strict | no | no | 8 |
| tune | wrong | strict | no | partly | 0 |
| tune | wrong | strict | no | yes | 1 |
| tune | wrong | broader | abstained | abstained | 0 |
| tune | wrong | broader | abstained | no | 0 |
| tune | wrong | broader | abstained | partly | 0 |
| tune | wrong | broader | abstained | yes | 0 |
| tune | wrong | broader | no | abstained | 0 |
| tune | wrong | broader | no | no | 8 |
| tune | wrong | broader | no | partly | 0 |
| tune | wrong | broader | no | yes | 1 |
| tune | wrong | broader | partly | abstained | 0 |
| tune | wrong | broader | partly | no | 0 |
| tune | wrong | broader | partly | partly | 0 |
| tune | wrong | broader | partly | yes | 1 |
| tune | wrong | broader | yes | abstained | 0 |
| tune | wrong | broader | yes | no | 2 |
| tune | wrong | broader | yes | partly | 0 |
| tune | wrong | broader | yes | yes | 0 |
| tune | abstention_evaluable | strict | no | n/a | 0 |
| tune | abstention_evaluable | strict | no | no | 3 |
| tune | abstention_evaluable | strict | no | yes | 1 |
| tune | abstention_evaluable | strict | yes | n/a | 0 |
| tune | abstention_evaluable | strict | yes | no | 0 |
| tune | abstention_evaluable | strict | yes | yes | 13 |
| tune | abstention_evaluable | broader | n/a | n/a | 0 |
| tune | abstention_evaluable | broader | n/a | no | 0 |
| tune | abstention_evaluable | broader | n/a | yes | 1 |
| tune | abstention_evaluable | broader | no | n/a | 0 |
| tune | abstention_evaluable | broader | no | no | 3 |
| tune | abstention_evaluable | broader | no | yes | 1 |
| tune | abstention_evaluable | broader | yes | n/a | 0 |
| tune | abstention_evaluable | broader | yes | no | 0 |
| tune | abstention_evaluable | broader | yes | yes | 13 |
| report | unsupported | strict | no | n/a | 4 |
| report | unsupported | strict | no | no | 0 |
| report | unsupported | strict | no | partly | 0 |
| report | unsupported | strict | no | yes | 1 |
| report | unsupported | broader | n/a | n/a | 0 |
| report | unsupported | broader | n/a | no | 0 |
| report | unsupported | broader | n/a | partly | 0 |
| report | unsupported | broader | n/a | yes | 0 |
| report | unsupported | broader | no | n/a | 4 |
| report | unsupported | broader | no | no | 0 |
| report | unsupported | broader | no | partly | 0 |
| report | unsupported | broader | no | yes | 1 |
| report | unsupported | broader | partly | n/a | 2 |
| report | unsupported | broader | partly | no | 0 |
| report | unsupported | broader | partly | partly | 0 |
| report | unsupported | broader | partly | yes | 3 |
| report | unsupported | broader | yes | n/a | 0 |
| report | unsupported | broader | yes | no | 0 |
| report | unsupported | broader | yes | partly | 0 |
| report | unsupported | broader | yes | yes | 0 |
| report | wrong | strict | no | abstained | 0 |
| report | wrong | strict | no | no | 16 |
| report | wrong | strict | no | partly | 1 |
| report | wrong | strict | no | yes | 0 |
| report | wrong | broader | abstained | abstained | 0 |
| report | wrong | broader | abstained | no | 0 |
| report | wrong | broader | abstained | partly | 0 |
| report | wrong | broader | abstained | yes | 0 |
| report | wrong | broader | no | abstained | 0 |
| report | wrong | broader | no | no | 16 |
| report | wrong | broader | no | partly | 1 |
| report | wrong | broader | no | yes | 0 |
| report | wrong | broader | partly | abstained | 0 |
| report | wrong | broader | partly | no | 1 |
| report | wrong | broader | partly | partly | 1 |
| report | wrong | broader | partly | yes | 3 |
| report | wrong | broader | yes | abstained | 0 |
| report | wrong | broader | yes | no | 2 |
| report | wrong | broader | yes | partly | 1 |
| report | wrong | broader | yes | yes | 0 |
| report | abstention_evaluable | strict | no | n/a | 0 |
| report | abstention_evaluable | strict | no | no | 1 |
| report | abstention_evaluable | strict | no | yes | 1 |
| report | abstention_evaluable | strict | yes | n/a | 0 |
| report | abstention_evaluable | strict | yes | no | 1 |
| report | abstention_evaluable | strict | yes | yes | 29 |
| report | abstention_evaluable | broader | n/a | n/a | 0 |
| report | abstention_evaluable | broader | n/a | no | 0 |
| report | abstention_evaluable | broader | n/a | yes | 1 |
| report | abstention_evaluable | broader | no | n/a | 0 |
| report | abstention_evaluable | broader | no | no | 1 |
| report | abstention_evaluable | broader | no | yes | 1 |
| report | abstention_evaluable | broader | yes | n/a | 0 |
| report | abstention_evaluable | broader | yes | no | 1 |
| report | abstention_evaluable | broader | yes | yes | 29 |

### Rows counted by each definition

| split | metric | definition | n_rows | qualified_row_ids |
|---|---|---|---|---|
| tune | unsupported | strict | 3 | dev:L0052, dev:L0056, dev:L0059 |
| tune | unsupported | broader | 4 | dev:L0002, dev:L0052, dev:L0056, dev:L0059 |
| tune | wrong | strict | 9 | dev:L0008, dev:L0017, dev:L0021, dev:L0026, dev:L0039, dev:L0043, pilot:L0007, pilot:L0022, pilot:L0031 |
| tune | wrong | broader | 12 | dev:L0002, dev:L0008, dev:L0017, dev:L0021, dev:L0026, dev:L0039, dev:L0043, dev:L0052, dev:L0056, pilot:L0007, pilot:L0022, pilot:L0031 |
| tune | abstention_evaluable | strict | 17 | dev:L0011, dev:L0016, dev:L0025, dev:L0059, pilot:L0005, pilot:L0010, pilot:L0028, pilot:L0029, pilot:L0034, pilot:L0038, pilot:L0041, pilot:L0042, pilot:L0051, pilot:L0055, pilot:L0063, pilot:L0065, pilot:L0079 |
| tune | abstention_evaluable | broader | 18 | dev:L0011, dev:L0016, dev:L0025, dev:L0029, dev:L0059, pilot:L0005, pilot:L0010, pilot:L0028, pilot:L0029, pilot:L0034, pilot:L0038, pilot:L0041, pilot:L0042, pilot:L0051, pilot:L0055, pilot:L0063, pilot:L0065, pilot:L0079 |
| report | unsupported | strict | 5 | dev:L0004, dev:L0030, dev:L0035, dev:L0040, dev:L0050 |
| report | unsupported | broader | 10 | dev:L0004, dev:L0009, dev:L0030, dev:L0032, dev:L0035, dev:L0037, dev:L0040, dev:L0050, dev:L0055, pilot:L0075 |
| report | wrong | strict | 17 | dev:L0003, dev:L0004, dev:L0009, dev:L0027, dev:L0033, dev:L0037, dev:L0046, dev:L0048, dev:L0054, pilot:L0002, pilot:L0012, pilot:L0018, pilot:L0036, pilot:L0044, pilot:L0045, pilot:L0047, pilot:L0077 |
| report | wrong | broader | 25 | dev:L0003, dev:L0004, dev:L0009, dev:L0020, dev:L0023, dev:L0027, dev:L0028, dev:L0033, dev:L0035, dev:L0037, dev:L0040, dev:L0046, dev:L0048, dev:L0050, dev:L0054, pilot:L0002, pilot:L0012, pilot:L0018, pilot:L0036, pilot:L0044, pilot:L0045, pilot:L0046, pilot:L0047, pilot:L0075, pilot:L0077 |
| report | abstention_evaluable | strict | 32 | dev:L0007, dev:L0010, dev:L0014, dev:L0015, dev:L0019, dev:L0024, dev:L0031, dev:L0032, dev:L0038, dev:L0055, pilot:L0004, pilot:L0008, pilot:L0013, pilot:L0014, pilot:L0017, pilot:L0019, pilot:L0021, pilot:L0025, pilot:L0026, pilot:L0027, pilot:L0035, pilot:L0048, pilot:L0054, pilot:L0058, pilot:L0059, pilot:L0066, pilot:L0068, pilot:L0069, pilot:L0071, pilot:L0074, pilot:L0076, pilot:L0078 |
| report | abstention_evaluable | broader | 33 | dev:L0007, dev:L0010, dev:L0014, dev:L0015, dev:L0019, dev:L0024, dev:L0030, dev:L0031, dev:L0032, dev:L0038, dev:L0055, pilot:L0004, pilot:L0008, pilot:L0013, pilot:L0014, pilot:L0017, pilot:L0019, pilot:L0021, pilot:L0025, pilot:L0026, pilot:L0027, pilot:L0035, pilot:L0048, pilot:L0054, pilot:L0058, pilot:L0059, pilot:L0066, pilot:L0068, pilot:L0069, pilot:L0071, pilot:L0074, pilot:L0076, pilot:L0078 |

Per-row labels and agreement flags are in `judge_sensitivity_rows.csv`.


## 4. Labeling sheet

| item | value |
|---|---|
| file | labeling_sheet.csv |
| rows | 3 |
| shuffle_seed | 20261130 |
| config_hidden | yes |
| judge_output_hidden | yes |
| human_supported_empty | yes |
| human_correct_empty | yes |

The sheet omits config and all judge fields; human label columns are intentionally blank.

