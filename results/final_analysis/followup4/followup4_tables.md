# Stage 3 follow-up 4

## Integrity

| item | value |
|---|---|
| protected_hashes_before | 20 |
| protected_hashes_after | 20 |
| api_calls_made | 0 |
| bootstrap_resamples | 10000 |
| bootstrap_seed | 20261124 |
| bootstrap_p_floor_display | <0.001 |
| phase4_split_seed | 42 |
| phase4_heldout_n | 1390 |
| o200k_tiktoken_version | 0.14.0 |

## 1. Primary Holm-corrected comparisons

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

## 2. Supported-label normalization

| split | rows | no_context_rows | literal_NO_CONTEXT_rows | empty_context_rows | no_context_raw_human_supported_na | normalized_label_changes |
|---|---|---|---|---|---|---|
| tune | 51 | 17 | 17 | 0 | 15 | 2 |
| report | 89 | 26 | 26 | 0 | 23 | 3 |
| audit | 60 | 10 | 0 | 10 | 10 | 0 |

## 3. Unsupported judge sensitivity

- unsupported / strict: Human supported=no; judge agrees only when judge supported=no.
- unsupported / broader: Row counts if human or judge supported is no or partly; judge agrees only when the labels are equal and in {no, partly}.

### Agreement with Wilson and kappa intervals

| split | metric | definition | version | n_rows | judge_agrees_n | judge_disagrees_n | agreement | wilson95 | kappa | kappa95 | human_rule | judge_agree_rule |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tune | unsupported | strict | raw | 3 | 0 | 3 | 0.0000 | [0.0000, 0.5615] | 0.0000 | [0.0000, 0.0000] | {no} | {no} |
| tune | unsupported | broader | raw | 4 | 0 | 4 | 0.0000 | [0.0000, 0.4899] | 0.0000 | [0.0000, 0.0000] | {no, partly} | {no, partly} |
| tune | unsupported | strict | normalized | 1 | 0 | 1 | 0.0000 | [0.0000, 0.7935] | 0.0000 | n/a | {no} | {no} |
| tune | unsupported | broader | normalized | 2 | 0 | 2 | 0.0000 | [0.0000, 0.6576] | 0.0000 | [0.0000, 0.0000] | {no, partly} | {no, partly} |
| report | unsupported | strict | raw | 5 | 0 | 5 | 0.0000 | [0.0000, 0.4345] | 0.0000 | [0.0000, 0.0000] | {no} | {no} |
| report | unsupported | broader | raw | 10 | 0 | 10 | 0.0000 | [0.0000, 0.2775] | 0.0000 | [0.0000, 0.0000] | {no, partly} | {no, partly} |
| report | unsupported | strict | normalized | 2 | 0 | 2 | 0.0000 | [0.0000, 0.6576] | 0.0000 | [0.0000, 0.0000] | {no} | {no} |
| report | unsupported | broader | normalized | 7 | 0 | 7 | 0.0000 | [0.0000, 0.3543] | 0.0000 | [0.0000, 0.0000] | {no, partly} | {no, partly} |
| audit | unsupported | strict | raw | 0 | 0 | 0 | n/a | n/a | n/a | n/a | {no} | {no} |
| audit | unsupported | broader | raw | 5 | 1 | 4 | 0.2000 | [0.0362, 0.6245] | 0.0000 | [-0.3158, 0.3750] | {no, partly} | {no, partly} |
| audit | unsupported | strict | normalized | 0 | 0 | 0 | n/a | n/a | n/a | n/a | {no} | {no} |
| audit | unsupported | broader | normalized | 5 | 1 | 4 | 0.2000 | [0.0362, 0.6245] | 0.0000 | [-0.3158, 0.3750] | {no, partly} | {no, partly} |

### Every unsupported row under each definition

| split | definition | version | qualified_row_id | item_id | arm | context_state | human_raw | human_used | human_correct | judge_supported | judge_correct | judge_agrees | cell_count |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tune | strict | raw | dev:L0052 | C:tydi_ef98a8da82bd368b:104 | C0 | NO CONTEXT | no | no | yes | n/a | no | no | 3 |
| tune | strict | raw | dev:L0056 | C:tydi_1cc5a84b4303c47c:122 | C0 | NO CONTEXT | no | no | yes | n/a | no | no | 3 |
| tune | strict | raw | dev:L0059 | C:tydi_1cc5a84b4303c47c:122 | C2 | WITH CONTEXT | no | no | abstained | n/a | abstained | no | 3 |
| tune | broader | raw | dev:L0002 | A:497418#9:53 | C1 | WITH CONTEXT | partly | partly | partly | yes | yes | no | 1 |
| tune | broader | raw | dev:L0052 | C:tydi_ef98a8da82bd368b:104 | C0 | NO CONTEXT | no | no | yes | n/a | no | no | 3 |
| tune | broader | raw | dev:L0056 | C:tydi_1cc5a84b4303c47c:122 | C0 | NO CONTEXT | no | no | yes | n/a | no | no | 3 |
| tune | broader | raw | dev:L0059 | C:tydi_1cc5a84b4303c47c:122 | C2 | WITH CONTEXT | no | no | abstained | n/a | abstained | no | 3 |
| tune | strict | normalized | dev:L0059 | C:tydi_1cc5a84b4303c47c:122 | C2 | WITH CONTEXT | no | no | abstained | n/a | abstained | no | 1 |
| tune | broader | normalized | dev:L0002 | A:497418#9:53 | C1 | WITH CONTEXT | partly | partly | partly | yes | yes | no | 1 |
| tune | broader | normalized | dev:L0059 | C:tydi_1cc5a84b4303c47c:122 | C2 | WITH CONTEXT | no | no | abstained | n/a | abstained | no | 1 |
| report | strict | raw | dev:L0004 | A:600963#0:38 | C2 | WITH CONTEXT | no | no | no | yes | no | no | 1 |
| report | strict | raw | dev:L0030 | A:654377#7:16 | C2 | WITH CONTEXT | no | no | abstained | n/a | abstained | no | 4 |
| report | strict | raw | dev:L0035 | C:tydi_054e89106eb86679:32 | C0 | NO CONTEXT | no | no | yes | n/a | no | no | 4 |
| report | strict | raw | dev:L0040 | C:tydi_91882d6510397053:40 | C0 | NO CONTEXT | no | no | yes | n/a | no | no | 4 |
| report | strict | raw | dev:L0050 | C:tydi_bdd45588b6facee7:129 | C0 | NO CONTEXT | no | no | partly | n/a | no | no | 4 |
| report | broader | raw | dev:L0004 | A:600963#0:38 | C2 | WITH CONTEXT | no | no | no | yes | no | no | 1 |
| report | broader | raw | dev:L0009 | A:654377#7:16 | C3 | WITH CONTEXT | partly | partly | no | yes | no | no | 3 |
| report | broader | raw | dev:L0030 | A:654377#7:16 | C2 | WITH CONTEXT | no | no | abstained | n/a | abstained | no | 4 |
| report | broader | raw | dev:L0032 | cd_0049 | C3 | WITH CONTEXT | partly | partly | abstained | n/a | abstained | no | 2 |
| report | broader | raw | dev:L0035 | C:tydi_054e89106eb86679:32 | C0 | NO CONTEXT | no | no | yes | n/a | no | no | 4 |
| report | broader | raw | dev:L0037 | cd_0117 | C2 | WITH CONTEXT | partly | partly | no | yes | no | no | 3 |
| report | broader | raw | dev:L0040 | C:tydi_91882d6510397053:40 | C0 | NO CONTEXT | no | no | yes | n/a | no | no | 4 |
| report | broader | raw | dev:L0050 | C:tydi_bdd45588b6facee7:129 | C0 | NO CONTEXT | no | no | partly | n/a | no | no | 4 |
| report | broader | raw | dev:L0055 | cd_0117 | C1 | WITH CONTEXT | partly | partly | abstained | n/a | abstained | no | 2 |
| report | broader | raw | pilot:L0075 | A:61947#0:188 | C2 | WITH CONTEXT | partly | partly | partly | yes | yes | no | 3 |
| report | strict | normalized | dev:L0004 | A:600963#0:38 | C2 | WITH CONTEXT | no | no | no | yes | no | no | 1 |
| report | strict | normalized | dev:L0030 | A:654377#7:16 | C2 | WITH CONTEXT | no | no | abstained | n/a | abstained | no | 1 |
| report | broader | normalized | dev:L0004 | A:600963#0:38 | C2 | WITH CONTEXT | no | no | no | yes | no | no | 1 |
| report | broader | normalized | dev:L0009 | A:654377#7:16 | C3 | WITH CONTEXT | partly | partly | no | yes | no | no | 3 |
| report | broader | normalized | dev:L0030 | A:654377#7:16 | C2 | WITH CONTEXT | no | no | abstained | n/a | abstained | no | 1 |
| report | broader | normalized | dev:L0032 | cd_0049 | C3 | WITH CONTEXT | partly | partly | abstained | n/a | abstained | no | 2 |
| report | broader | normalized | dev:L0037 | cd_0117 | C2 | WITH CONTEXT | partly | partly | no | yes | no | no | 3 |
| report | broader | normalized | dev:L0055 | cd_0117 | C1 | WITH CONTEXT | partly | partly | abstained | n/a | abstained | no | 2 |
| report | broader | normalized | pilot:L0075 | A:61947#0:188 | C2 | WITH CONTEXT | partly | partly | partly | yes | yes | no | 3 |
| audit | broader | raw | M1_B512:cd_0039 | cd_0039 | M1_B512 | WITH CONTEXT | yes | yes | yes | no | yes | no | 3 |
| audit | broader | raw | M2_B512:A:7476#11:104 | A:7476#11:104 | M2_B512 | WITH CONTEXT | partly | partly | partly | partly | no | yes | 1 |
| audit | broader | raw | dense_top5_C1:A:405239#0:18 | A:405239#0:18 | dense_top5_C1 | WITH CONTEXT | yes | yes | yes | no | no | no | 3 |
| audit | broader | raw | M2_B512:A:1186#4:151 | A:1186#4:151 | M2_B512 | WITH CONTEXT | partly | partly | partly | yes | yes | no | 1 |
| audit | broader | raw | M1_B512:A:405239#0:18 | A:405239#0:18 | M1_B512 | WITH CONTEXT | yes | yes | yes | no | no | no | 3 |
| audit | broader | normalized | M1_B512:cd_0039 | cd_0039 | M1_B512 | WITH CONTEXT | yes | yes | yes | no | yes | no | 3 |
| audit | broader | normalized | M2_B512:A:7476#11:104 | A:7476#11:104 | M2_B512 | WITH CONTEXT | partly | partly | partly | partly | no | yes | 1 |
| audit | broader | normalized | dense_top5_C1:A:405239#0:18 | A:405239#0:18 | dense_top5_C1 | WITH CONTEXT | yes | yes | yes | no | no | no | 3 |
| audit | broader | normalized | M2_B512:A:1186#4:151 | A:1186#4:151 | M2_B512 | WITH CONTEXT | partly | partly | partly | yes | yes | no | 1 |
| audit | broader | normalized | M1_B512:A:405239#0:18 | A:405239#0:18 | M1_B512 | WITH CONTEXT | yes | yes | yes | no | no | no | 3 |

## 4. Supported agreement and with-context confusion

| split | version | n_rows | agrees_n | agreement | wilson95 | kappa | kappa95 | confusion |
|---|---|---|---|---|---|---|---|---|
| tune | raw | 51 | 47 | 0.9216 | [0.8150, 0.9691] | 0.8437 | [0.6980, 0.9609] | n/a->n/a:30 | no->n/a:3 | partly->yes:1 | yes->yes:17 |
| tune | normalized | 51 | 49 | 0.9608 | [0.8678, 0.9892] | 0.9177 | [0.8028, 1.0000] | n/a->n/a:32 | no->n/a:1 | partly->yes:1 | yes->yes:17 |
| report | raw | 89 | 79 | 0.8876 | [0.8054, 0.9378] | 0.7863 | [0.6709, 0.8925] | n/a->n/a:50 | no->n/a:4 | no->yes:1 | partly->n/a:2 | partly->yes:3 | yes->yes:29 |
| report | normalized | 89 | 82 | 0.9213 | [0.8464, 0.9614] | 0.8441 | [0.7373, 0.9346] | n/a->n/a:53 | no->n/a:1 | no->yes:1 | partly->n/a:2 | partly->yes:3 | yes->yes:29 |
| audit | raw | 60 | 56 | 0.9333 | [0.8407, 0.9738] | 0.8782 | [0.7637, 0.9690] | n/a->n/a:30 | partly->partly:1 | partly->yes:1 | yes->no:3 | yes->yes:25 |
| audit | normalized | 60 | 56 | 0.9333 | [0.8407, 0.9738] | 0.8782 | [0.7637, 0.9690] | n/a->n/a:30 | partly->partly:1 | partly->yes:1 | yes->no:3 | yes->yes:25 |

### With-context confusion matrices with numbers and Wilson 95% CIs

| split | version | human_supported | judge=n/a | judge=no | judge=partly | judge=yes | row_n |
|---|---|---|---|---|---|---|---|
| tune | raw | no | 1; 1.0000 [0.2065, 1.0000] | 0; 0.0000 [0.0000, 0.7935] | 0; 0.0000 [0.0000, 0.7935] | 0; 0.0000 [0.0000, 0.7935] | 1 |
| tune | raw | partly | 0; 0.0000 [0.0000, 0.7935] | 0; 0.0000 [0.0000, 0.7935] | 0; 0.0000 [0.0000, 0.7935] | 1; 1.0000 [0.2065, 1.0000] | 1 |
| tune | raw | yes | 0; 0.0000 [0.0000, 0.1843] | 0; 0.0000 [0.0000, 0.1843] | 0; 0.0000 [0.0000, 0.1843] | 17; 1.0000 [0.8157, 1.0000] | 17 |
| tune | normalized | no | 1; 1.0000 [0.2065, 1.0000] | 0; 0.0000 [0.0000, 0.7935] | 0; 0.0000 [0.0000, 0.7935] | 0; 0.0000 [0.0000, 0.7935] | 1 |
| tune | normalized | partly | 0; 0.0000 [0.0000, 0.7935] | 0; 0.0000 [0.0000, 0.7935] | 0; 0.0000 [0.0000, 0.7935] | 1; 1.0000 [0.2065, 1.0000] | 1 |
| tune | normalized | yes | 0; 0.0000 [0.0000, 0.1843] | 0; 0.0000 [0.0000, 0.1843] | 0; 0.0000 [0.0000, 0.1843] | 17; 1.0000 [0.8157, 1.0000] | 17 |
| report | raw | no | 1; 0.5000 [0.0945, 0.9055] | 0; 0.0000 [0.0000, 0.6576] | 0; 0.0000 [0.0000, 0.6576] | 1; 0.5000 [0.0945, 0.9055] | 2 |
| report | raw | partly | 2; 0.4000 [0.1176, 0.7693] | 0; 0.0000 [0.0000, 0.4345] | 0; 0.0000 [0.0000, 0.4345] | 3; 0.6000 [0.2307, 0.8824] | 5 |
| report | raw | yes | 0; 0.0000 [0.0000, 0.1170] | 0; 0.0000 [0.0000, 0.1170] | 0; 0.0000 [0.0000, 0.1170] | 29; 1.0000 [0.8830, 1.0000] | 29 |
| report | normalized | no | 1; 0.5000 [0.0945, 0.9055] | 0; 0.0000 [0.0000, 0.6576] | 0; 0.0000 [0.0000, 0.6576] | 1; 0.5000 [0.0945, 0.9055] | 2 |
| report | normalized | partly | 2; 0.4000 [0.1176, 0.7693] | 0; 0.0000 [0.0000, 0.4345] | 0; 0.0000 [0.0000, 0.4345] | 3; 0.6000 [0.2307, 0.8824] | 5 |
| report | normalized | yes | 0; 0.0000 [0.0000, 0.1170] | 0; 0.0000 [0.0000, 0.1170] | 0; 0.0000 [0.0000, 0.1170] | 29; 1.0000 [0.8830, 1.0000] | 29 |
| audit | raw | no | 0; n/a | 0; n/a | 0; n/a | 0; n/a | 0 |
| audit | raw | partly | 0; 0.0000 [0.0000, 0.6576] | 0; 0.0000 [0.0000, 0.6576] | 1; 0.5000 [0.0945, 0.9055] | 1; 0.5000 [0.0945, 0.9055] | 2 |
| audit | raw | yes | 0; 0.0000 [0.0000, 0.1206] | 3; 0.1071 [0.0371, 0.2720] | 0; 0.0000 [0.0000, 0.1206] | 25; 0.8929 [0.7280, 0.9629] | 28 |
| audit | normalized | no | 0; n/a | 0; n/a | 0; n/a | 0; n/a | 0 |
| audit | normalized | partly | 0; 0.0000 [0.0000, 0.6576] | 0; 0.0000 [0.0000, 0.6576] | 1; 0.5000 [0.0945, 0.9055] | 1; 0.5000 [0.0945, 0.9055] | 2 |
| audit | normalized | yes | 0; 0.0000 [0.0000, 0.1206] | 3; 0.1071 [0.0371, 0.2720] | 0; 0.0000 [0.0000, 0.1206] | 25; 0.8929 [0.7280, 0.9629] | 28 |

## 5. Phase 4 M1/M2 reproduction

Phase 4 reproduction uses the frozen Phase 4 held-out split, frozen Dense top-10 rankings, cached Phase 4 query vectors, current `src.compression.m1_hard_budget` and `src.compression.m2_e5`, and the source matcher `src.compression.contains_answer`.

M1 function context match: 4170/4170 item-budget checks.

| method | budget | n | reported_recall | reproduced_recall | recall_diff | reported_recall_ci95 | reproduced_recall_ci95 | reported_tokens | reproduced_tokens | token_diff | reported_token_ci95 | reproduced_token_ci95 | item_token_mismatch_n | item_recall_mismatch_n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 | 256 | 1390 | 0.646043 | 0.646043 | 0.000000000 | [0.620863, 0.671223] | [0.620863, 0.671223] | 255.999281 | 255.999281 | 0.000000000 | [255.997842, 256.000000] | [255.997842, 256.000000] | 0 | 0 |
| M1 | 512 | 1390 | 0.766187 | 0.766187 | 0.000000000 | [0.743885, 0.788489] | [0.743885, 0.788489] | 511.995683 | 511.995683 | 0.000000000 | [511.992086, 511.998561] | [511.992086, 511.998561] | 0 | 0 |
| M1 | 1024 | 1390 | 0.865468 | 0.865468 | 0.000000000 | [0.846763, 0.883453] | [0.846763, 0.883453] | 1020.294245 | 1020.294245 | 0.000000000 | [1018.431619, 1021.915126] | [1018.431619, 1021.915126] | 0 | 0 |
| M2 | 256 | 1390 | 0.634532 | 0.634532 | 0.000000000 | [0.608633, 0.659712] | [0.608633, 0.659712] | 252.652518 | 252.652518 | 0.000000000 | [252.427338, 252.868345] | [252.427338, 252.868345] | 0 | 0 |
| M2 | 512 | 1390 | 0.769065 | 0.769065 | 0.000000000 | [0.746763, 0.790647] | [0.746763, 0.790647] | 507.401439 | 507.401439 | 0.000000000 | [507.149640, 507.644622] | [507.149640, 507.644622] | 0 | 0 |
| M2 | 1024 | 1390 | 0.869784 | 0.869784 | 0.000000000 | [0.851799, 0.887050] | [0.851799, 0.887050] | 1011.638129 | 1011.638129 | 0.000000000 | [1009.769784, 1013.238129] | [1009.769784, 1013.238129] | 0 | 0 |

Item-level differences versus `phase4_per_query_metrics.jsonl`: 0.

## 6. Paired M1-minus-M2 recall

| subset | n_items | n_clusters | M1_recall | M2_recall | delta_M1_minus_M2 | ci95 | seed | resamples |
|---|---|---|---|---|---|---|---|---|
| Phase 4 held-out 1390 | 1390 | 1390 | 0.766187 | 0.769065 | -0.002878 | [-0.026619, 0.020863] | 20261124 | 10000 |
| Stage 3 test TyDi 133 | 133 | 133 | 0.864662 | 0.812030 | 0.052632 | [-0.007519, 0.112782] | 20261124 | 10000 |
| Stage 3 test drafted 91 | 91 | 91 | 0.857143 | 0.813187 | 0.043956 | [-0.021978, 0.109890] | 20261124 | 10000 |

## 7. Labeling sheet

The prior follow-up 3 sheet used retrieval configs `C1`, `C2`, and `C3`; answerable rows only; answered rows only; and judge correct in `{no, partly}`. It produced 3 rows with shuffle seed 20261130.

The new sheet uses the frozen final-run records instead of the old pilot rows.

| item | value |
|---|---|
| file | labeling_sheet.csv |
| key_file | labeling_sheet_key.csv |
| rows | 64 |
| failed_rows | 34 |
| positive_pool_rows | 528 |
| positive_sample_rows | 30 |
| eligible_rows | 563 |
| shuffle_seed | 20261201 |
| config_hidden | yes |
| judge_output_hidden | yes |
| human_supported_empty | yes |
| human_correct_empty | yes |

### Selection counts by arm

| stratum | criterion | rows | dense_top5_C1 | M1_B512 | M2_B512 |
|---|---|---|---|---|---|
| failed | retrieval arm answered answerable judge correct != yes | 34 | 11 | 10 | 13 |
| positive_sample | retrieval arm answered answerable judge correct=yes supported=yes; seeded sample | 30 | 12 | 11 | 7 |
| total | failed plus positive sample | 64 | 23 | 21 | 20 |

