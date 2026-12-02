# Follow-up 5 continuation analysis

Strictly offline and read-only. No dataset, split, prompt, judge output, or label sheet was modified. All new outputs are in `results/final_analysis/followup5/`.

- Protected hashes before: `20`
- Protected hashes after: `20`
- API calls: `0` by construction; this script only reads local files.

## 1. Derived support labels

Derived rule: `human_supported` becomes `n/a` when context is NO CONTEXT/empty or the model abstained; otherwise the raw human label is retained.

Rows changing label: `8`

| source | row_id | qualified_row_id | item_id | arm_id | context | abstained | human raw | human derived | judge supported | judge correct |
|---|---|---|---|---|---|---|---|---|---|---|
| tune | dev:L0052 | dev:L0052 | C:tydi_ef98a8da82bd368b:104 | C0 | NO CONTEXT | False | no | n/a | n/a | no |
| tune | dev:L0056 | dev:L0056 | C:tydi_1cc5a84b4303c47c:122 | C0 | NO CONTEXT | False | no | n/a | n/a | no |
| tune | dev:L0059 | dev:L0059 | C:tydi_1cc5a84b4303c47c:122 | C2 | WITH CONTEXT | True | no | n/a | n/a | abstained |
| report | dev:L0030 | dev:L0030 | A:654377#7:16 | C2 | WITH CONTEXT | True | no | n/a | n/a | abstained |
| report | dev:L0032 | dev:L0032 | cd_0049 | C3 | WITH CONTEXT | True | partly | n/a | n/a | abstained |
| report | dev:L0035 | dev:L0035 | C:tydi_054e89106eb86679:32 | C0 | NO CONTEXT | False | no | n/a | n/a | no |
| report | dev:L0040 | dev:L0040 | C:tydi_91882d6510397053:40 | C0 | NO CONTEXT | False | no | n/a | n/a | no |
| report | dev:L0050 | dev:L0050 | C:tydi_bdd45588b6facee7:129 | C0 | NO CONTEXT | False | no | n/a | n/a | no |

### Supported agreement

| source | version | subset | n | agree | raw agreement [95%] | kappa [95%] |
|---|---|---|---|---|---|---|
| tune | raw | all_rows | 51 | 47 | 0.9216 [0.8150, 0.9691] | 0.8437 [0.6980, 0.9609] |
| tune | raw | with_context | 34 | 32 | 0.9412 [0.8091, 0.9837] | 0.8885 [0.7397, 1.0000] |
| tune | derived | all_rows | 51 | 50 | 0.9804 [0.8970, 0.9965] | 0.9577 [0.8690, 1.0000] |
| tune | derived | with_context | 34 | 33 | 0.9706 [0.8508, 0.9948] | 0.9428 [0.8283, 1.0000] |
| report | raw | all_rows | 89 | 79 | 0.8876 [0.8054, 0.9378] | 0.7863 [0.6709, 0.8925] |
| report | raw | with_context | 63 | 56 | 0.8889 [0.7880, 0.9451] | 0.7997 [0.6684, 0.9091] |
| report | derived | all_rows | 89 | 84 | 0.9438 [0.8751, 0.9758] | 0.8854 [0.7897, 0.9751] |
| report | derived | with_context | 63 | 58 | 0.9206 [0.8273, 0.9656] | 0.8529 [0.7269, 0.9680] |
| audit | raw | all_rows | 60 | 56 | 0.9333 [0.8407, 0.9738] | 0.8782 [0.7637, 0.9690] |
| audit | raw | with_context | 50 | 46 | 0.9200 [0.8116, 0.9685] | 0.8540 [0.7145, 0.9633] |
| audit | derived | all_rows | 60 | 56 | 0.9333 [0.8407, 0.9738] | 0.8782 [0.7637, 0.9690] |
| audit | derived | with_context | 50 | 46 | 0.9200 [0.8116, 0.9685] | 0.8540 [0.7145, 0.9633] |
| sheet | raw | all_rows | 64 | 57 | 0.8906 [0.7910, 0.9460] | -0.0419 [-0.0741, 0.0000] |
| sheet | raw | with_context | 64 | 57 | 0.8906 [0.7910, 0.9460] | -0.0419 [-0.0741, 0.0000] |
| sheet | derived | all_rows | 64 | 57 | 0.8906 [0.7910, 0.9460] | -0.0419 [-0.0741, 0.0000] |
| sheet | derived | with_context | 64 | 57 | 0.8906 [0.7910, 0.9460] | -0.0419 [-0.0741, 0.0000] |
| pooled | raw | all_rows | 264 | 239 | 0.9053 [0.8639, 0.9350] | 0.8265 [0.7651, 0.8857] |
| pooled | raw | with_context | 211 | 191 | 0.9052 [0.8581, 0.9378] | 0.8072 [0.7289, 0.8797] |
| pooled | derived | all_rows | 264 | 247 | 0.9356 [0.8993, 0.9594] | 0.8791 [0.8255, 0.9279] |
| pooled | derived | with_context | 211 | 194 | 0.9194 [0.8748, 0.9491] | 0.8347 [0.7603, 0.9037] |

### With-context confusion matrices

**tune / raw**

| human supported | judge n/a | judge no | judge partly | judge yes | row n |
|---|---|---|---|---|---|
| n/a | 15; 1.0000 [0.7961, 1.0000] | 0; 0.0000 [0.0000, 0.2039] | 0; 0.0000 [0.0000, 0.2039] | 0; 0.0000 [0.0000, 0.2039] | 15 |
| no | 1; 1.0000 [0.2065, 1.0000] | 0; 0.0000 [0.0000, 0.7935] | 0; 0.0000 [0.0000, 0.7935] | 0; 0.0000 [0.0000, 0.7935] | 1 |
| partly | 0; 0.0000 [0.0000, 0.7935] | 0; 0.0000 [0.0000, 0.7935] | 0; 0.0000 [0.0000, 0.7935] | 1; 1.0000 [0.2065, 1.0000] | 1 |
| yes | 0; 0.0000 [0.0000, 0.1843] | 0; 0.0000 [0.0000, 0.1843] | 0; 0.0000 [0.0000, 0.1843] | 17; 1.0000 [0.8157, 1.0000] | 17 |

**tune / derived**

| human supported | judge n/a | judge no | judge partly | judge yes | row n |
|---|---|---|---|---|---|
| n/a | 16; 1.0000 [0.8064, 1.0000] | 0; 0.0000 [0.0000, 0.1936] | 0; 0.0000 [0.0000, 0.1936] | 0; 0.0000 [0.0000, 0.1936] | 16 |
| no | 0; n/a | 0; n/a | 0; n/a | 0; n/a | 0 |
| partly | 0; 0.0000 [0.0000, 0.7935] | 0; 0.0000 [0.0000, 0.7935] | 0; 0.0000 [0.0000, 0.7935] | 1; 1.0000 [0.2065, 1.0000] | 1 |
| yes | 0; 0.0000 [0.0000, 0.1843] | 0; 0.0000 [0.0000, 0.1843] | 0; 0.0000 [0.0000, 0.1843] | 17; 1.0000 [0.8157, 1.0000] | 17 |

**report / raw**

| human supported | judge n/a | judge no | judge partly | judge yes | row n |
|---|---|---|---|---|---|
| n/a | 27; 1.0000 [0.8754, 1.0000] | 0; 0.0000 [0.0000, 0.1246] | 0; 0.0000 [0.0000, 0.1246] | 0; 0.0000 [0.0000, 0.1246] | 27 |
| no | 1; 0.5000 [0.0945, 0.9055] | 0; 0.0000 [0.0000, 0.6576] | 0; 0.0000 [0.0000, 0.6576] | 1; 0.5000 [0.0945, 0.9055] | 2 |
| partly | 2; 0.4000 [0.1176, 0.7693] | 0; 0.0000 [0.0000, 0.4345] | 0; 0.0000 [0.0000, 0.4345] | 3; 0.6000 [0.2307, 0.8824] | 5 |
| yes | 0; 0.0000 [0.0000, 0.1170] | 0; 0.0000 [0.0000, 0.1170] | 0; 0.0000 [0.0000, 0.1170] | 29; 1.0000 [0.8830, 1.0000] | 29 |

**report / derived**

| human supported | judge n/a | judge no | judge partly | judge yes | row n |
|---|---|---|---|---|---|
| n/a | 29; 1.0000 [0.8830, 1.0000] | 0; 0.0000 [0.0000, 0.1170] | 0; 0.0000 [0.0000, 0.1170] | 0; 0.0000 [0.0000, 0.1170] | 29 |
| no | 0; 0.0000 [0.0000, 0.7935] | 0; 0.0000 [0.0000, 0.7935] | 0; 0.0000 [0.0000, 0.7935] | 1; 1.0000 [0.2065, 1.0000] | 1 |
| partly | 1; 0.2500 [0.0456, 0.6994] | 0; 0.0000 [0.0000, 0.4899] | 0; 0.0000 [0.0000, 0.4899] | 3; 0.7500 [0.3006, 0.9544] | 4 |
| yes | 0; 0.0000 [0.0000, 0.1170] | 0; 0.0000 [0.0000, 0.1170] | 0; 0.0000 [0.0000, 0.1170] | 29; 1.0000 [0.8830, 1.0000] | 29 |

**audit / raw**

| human supported | judge n/a | judge no | judge partly | judge yes | row n |
|---|---|---|---|---|---|
| n/a | 20; 1.0000 [0.8389, 1.0000] | 0; 0.0000 [0.0000, 0.1611] | 0; 0.0000 [0.0000, 0.1611] | 0; 0.0000 [0.0000, 0.1611] | 20 |
| no | 0; n/a | 0; n/a | 0; n/a | 0; n/a | 0 |
| partly | 0; 0.0000 [0.0000, 0.6576] | 0; 0.0000 [0.0000, 0.6576] | 1; 0.5000 [0.0945, 0.9055] | 1; 0.5000 [0.0945, 0.9055] | 2 |
| yes | 0; 0.0000 [0.0000, 0.1206] | 3; 0.1071 [0.0371, 0.2720] | 0; 0.0000 [0.0000, 0.1206] | 25; 0.8929 [0.7280, 0.9629] | 28 |

**audit / derived**

| human supported | judge n/a | judge no | judge partly | judge yes | row n |
|---|---|---|---|---|---|
| n/a | 20; 1.0000 [0.8389, 1.0000] | 0; 0.0000 [0.0000, 0.1611] | 0; 0.0000 [0.0000, 0.1611] | 0; 0.0000 [0.0000, 0.1611] | 20 |
| no | 0; n/a | 0; n/a | 0; n/a | 0; n/a | 0 |
| partly | 0; 0.0000 [0.0000, 0.6576] | 0; 0.0000 [0.0000, 0.6576] | 1; 0.5000 [0.0945, 0.9055] | 1; 0.5000 [0.0945, 0.9055] | 2 |
| yes | 0; 0.0000 [0.0000, 0.1206] | 3; 0.1071 [0.0371, 0.2720] | 0; 0.0000 [0.0000, 0.1206] | 25; 0.8929 [0.7280, 0.9629] | 28 |

**sheet / raw**

| human supported | judge n/a | judge no | judge partly | judge yes | row n |
|---|---|---|---|---|---|
| n/a | 0; n/a | 0; n/a | 0; n/a | 0; n/a | 0 |
| no | 0; 0.0000 [0.0000, 0.6576] | 0; 0.0000 [0.0000, 0.6576] | 0; 0.0000 [0.0000, 0.6576] | 2; 1.0000 [0.3424, 1.0000] | 2 |
| partly | 0; 0.0000 [0.0000, 0.6576] | 0; 0.0000 [0.0000, 0.6576] | 0; 0.0000 [0.0000, 0.6576] | 2; 1.0000 [0.3424, 1.0000] | 2 |
| yes | 0; 0.0000 [0.0000, 0.0602] | 2; 0.0333 [0.0092, 0.1136] | 1; 0.0167 [0.0029, 0.0886] | 57; 0.9500 [0.8630, 0.9829] | 60 |

**sheet / derived**

| human supported | judge n/a | judge no | judge partly | judge yes | row n |
|---|---|---|---|---|---|
| n/a | 0; n/a | 0; n/a | 0; n/a | 0; n/a | 0 |
| no | 0; 0.0000 [0.0000, 0.6576] | 0; 0.0000 [0.0000, 0.6576] | 0; 0.0000 [0.0000, 0.6576] | 2; 1.0000 [0.3424, 1.0000] | 2 |
| partly | 0; 0.0000 [0.0000, 0.6576] | 0; 0.0000 [0.0000, 0.6576] | 0; 0.0000 [0.0000, 0.6576] | 2; 1.0000 [0.3424, 1.0000] | 2 |
| yes | 0; 0.0000 [0.0000, 0.0602] | 2; 0.0333 [0.0092, 0.1136] | 1; 0.0167 [0.0029, 0.0886] | 57; 0.9500 [0.8630, 0.9829] | 60 |

**pooled / raw**

| human supported | judge n/a | judge no | judge partly | judge yes | row n |
|---|---|---|---|---|---|
| n/a | 62; 1.0000 [0.9417, 1.0000] | 0; 0.0000 [0.0000, 0.0583] | 0; 0.0000 [0.0000, 0.0583] | 0; 0.0000 [0.0000, 0.0583] | 62 |
| no | 2; 0.4000 [0.1176, 0.7693] | 0; 0.0000 [0.0000, 0.4345] | 0; 0.0000 [0.0000, 0.4345] | 3; 0.6000 [0.2307, 0.8824] | 5 |
| partly | 2; 0.2000 [0.0567, 0.5098] | 0; 0.0000 [0.0000, 0.2775] | 1; 0.1000 [0.0179, 0.4042] | 7; 0.7000 [0.3968, 0.8922] | 10 |
| yes | 0; 0.0000 [0.0000, 0.0279] | 5; 0.0373 [0.0160, 0.0844] | 1; 0.0075 [0.0013, 0.0411] | 128; 0.9552 [0.9058, 0.9793] | 134 |

**pooled / derived**

| human supported | judge n/a | judge no | judge partly | judge yes | row n |
|---|---|---|---|---|---|
| n/a | 65; 1.0000 [0.9442, 1.0000] | 0; 0.0000 [0.0000, 0.0558] | 0; 0.0000 [0.0000, 0.0558] | 0; 0.0000 [0.0000, 0.0558] | 65 |
| no | 0; 0.0000 [0.0000, 0.5615] | 0; 0.0000 [0.0000, 0.5615] | 0; 0.0000 [0.0000, 0.5615] | 3; 1.0000 [0.4385, 1.0000] | 3 |
| partly | 1; 0.1111 [0.0199, 0.4350] | 0; 0.0000 [0.0000, 0.2991] | 1; 0.1111 [0.0199, 0.4350] | 7; 0.7778 [0.4526, 0.9368] | 9 |
| yes | 0; 0.0000 [0.0000, 0.0279] | 5; 0.0373 [0.0160, 0.0844] | 1; 0.0075 [0.0013, 0.0411] | 128; 0.9552 [0.9058, 0.9793] | 134 |

## 2. Judge sensitivity on human-unsupported answered with-context rows

Unique pooled eligible rows: `141`; selected human `no`/`partly` rows: `12`; judge flagged `no`/`partly`: `1`; judge flag rate `0.0833` with Clopper-Pearson 95% CI `[0.0021, 0.3848]`.

Dedupe: first source in tune, report, audit, sheet order per (item_id, arm_id). Duplicate groups: `5`; duplicate rows: `10`. Human `no`=`3`, `partly`=`9`.

| source | row_id | item_id | arm_id | human supported | human correct | judge supported | judge correct | judge flagged |
|---|---|---|---|---|---|---|---|---|
| tune | dev:L0002 | A:497418#9:53 | C1 | partly | partly | yes | yes | False |
| report | dev:L0004 | A:600963#0:38 | C2 | no | no | yes | no | False |
| report | dev:L0009 | A:654377#7:16 | C3 | partly | no | yes | no | False |
| report | dev:L0037 | cd_0117 | C2 | partly | no | yes | no | False |
| report | dev:L0055 | cd_0117 | C1 | partly | abstained | n/a | abstained | False |
| report | pilot:L0075 | A:61947#0:188 | C2 | partly | partly | yes | yes | False |
| audit | SC-0022 | A:7476#11:104 | M2_B512 | partly | partly | partly | no | True |
| audit | SC-0053 | A:1186#4:151 | M2_B512 | partly | partly | yes | yes | False |
| sheet | F4L0004 | A:3288#38:10 | M2_B512 | no | no | yes | no | False |
| sheet | F4L0012 | A:17053#1:187 | dense_top5_C1 | partly | partly | yes | partly | False |
| sheet | F4L0019 | A:551497#5:156 | dense_top5_C1 | no | no | yes | no | False |
| sheet | F4L0060 | A:17053#1:187 | M1_B512 | partly | partly | yes | partly | False |

### Duplicate underlying rows

| item_id | arm_id | source | row_id | human supported | judge supported | conflict |
|---|---|---|---|---|---|---|
| A:405239#0:18 | M1_B512 | audit | SC-0058 | yes | no | False |
| A:405239#0:18 | M1_B512 | sheet | F4L0039 | yes | no | False |
| A:405239#0:18 | dense_top5_C1 | audit | SC-0030 | yes | no | False |
| A:405239#0:18 | dense_top5_C1 | sheet | F4L0064 | yes | no | False |
| A:7476#11:104 | M2_B512 | audit | SC-0022 | partly | partly | True |
| A:7476#11:104 | M2_B512 | sheet | F4L0001 | yes | partly | True |
| cd_0005 | M2_B512 | audit | SC-0043 | yes | yes | False |
| cd_0005 | M2_B512 | sheet | F4L0011 | yes | yes | False |
| cd_0021 | dense_top5_C1 | audit | SC-0057 | yes | yes | False |
| cd_0021 | dense_top5_C1 | sheet | F4L0056 | yes | yes | False |

## 3. Audit-sheet overlap

| item_id | arm_id | audit supported | sheet supported | audit correct | sheet correct | agrees supported | agrees correct |
|---|---|---|---|---|---|---|---|
| A:405239#0:18 | M1_B512 | yes | yes | yes | yes | True | True |
| A:405239#0:18 | dense_top5_C1 | yes | yes | yes | yes | True | True |
| A:7476#11:104 | M2_B512 | partly | yes | partly | no | False | False |
| cd_0005 | M2_B512 | yes | yes | yes | yes | True | True |
| cd_0021 | dense_top5_C1 | yes | yes | no | no | True | True |

| field | n | agree | raw agreement [95%] | kappa [95%] |
|---|---|---|---|---|
| human_supported | 5 | 4 | 0.8000 [0.3755, 0.9638] | 0.0000 [0.0000, 1.0000] |
| human_correct | 5 | 4 | 0.8000 [0.3755, 0.9638] | 0.6429 [0.2500, 1.0000] |

## 4. Accuracy sensitivity

False-positive sample: `1/30` human `correct != yes`; upper 95% Clopper-Pearson false-positive limit `0.1722`. Scenario (c) subtracts this limit times the remaining judge-yes answerable rows after excluding the 30-row positive sample. C0 has no positive-sample rows; applying the pooled retrieval-arm limit to C0 is an extrapolation.

| arm | scenario | n | successes | estimate | 95% CI | substituted failed rows | substituted human yes | remaining judge yes |
|---|---|---|---|---|---|---|---|---|
| C0 | a_as_judged | 224 | 106.0000 | 0.4732 | [0.4107, 0.5402] | 0 | 0 | 106 |
| C0 | b_human_on_34_failed | 224 | 106.0000 | 0.4732 | [0.4107, 0.5402] | 0 | 0 | 106 |
| C0 | c_upper_fp_on_remaining_judge_yes | 224 | 87.7500 | 0.3917 | [0.3400, 0.4472] | 0 | 0 | 106 |
| dense_top5_C1 | a_as_judged | 224 | 181.0000 | 0.8080 | [0.7545, 0.8571] | 11 | 2 | 169 |
| dense_top5_C1 | b_human_on_34_failed | 224 | 183.0000 | 0.8170 | [0.7634, 0.8661] | 11 | 2 | 169 |
| dense_top5_C1 | c_upper_fp_on_remaining_judge_yes | 224 | 153.9034 | 0.6871 | [0.6429, 0.7294] | 11 | 2 | 169 |
| M1_B512 | a_as_judged | 224 | 181.0000 | 0.8080 | [0.7545, 0.8571] | 10 | 1 | 170 |
| M1_B512 | b_human_on_34_failed | 224 | 182.0000 | 0.8125 | [0.7589, 0.8616] | 10 | 1 | 170 |
| M1_B512 | c_upper_fp_on_remaining_judge_yes | 224 | 152.7312 | 0.6818 | [0.6381, 0.7242] | 10 | 1 | 170 |
| M2_B512 | a_as_judged | 224 | 167.0000 | 0.7455 | [0.6875, 0.7991] | 13 | 0 | 160 |
| M2_B512 | b_human_on_34_failed | 224 | 167.0000 | 0.7455 | [0.6875, 0.7991] | 13 | 0 | 160 |
| M2_B512 | c_upper_fp_on_remaining_judge_yes | 224 | 139.4529 | 0.6226 | [0.5745, 0.6684] | 13 | 0 | 160 |

| comparison | scenario | difference | 95% CI |
|---|---|---|---|
| M1_B512 - dense_top5_C1 | a_as_judged | 0.0000 | [-0.0312, 0.0312] |
| M1_B512 - dense_top5_C1 | b_human_on_34_failed | -0.0045 | [-0.0312, 0.0268] |
| M1_B512 - dense_top5_C1 | c_upper_fp_on_remaining_judge_yes | -0.0053 | [-0.0311, 0.0206] |
| M1_B512 - M2_B512 | a_as_judged | 0.0625 | [0.0134, 0.1161] |
| M1_B512 - M2_B512 | b_human_on_34_failed | 0.0670 | [0.0179, 0.1161] |
| M1_B512 - M2_B512 | c_upper_fp_on_remaining_judge_yes | 0.0592 | [0.0180, 0.1015] |

## 5. Abstention decomposition

| arm | group | n | abstained | answered | abstention rate [95%] | with context n | with context abstained | share of abstentions | no context n | no context abstained | share of abstentions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | all | 275 | 3 | 272 | 0.0109 [0.0037, 0.0316] | 0 | 0 | 0.0000 | 275 | 3 | 1.0000 |
| C0 | answerable | 224 | 1 | 223 | 0.0045 [0.0008, 0.0248] | 0 | 0 | 0.0000 | 224 | 1 | 1.0000 |
| C0 | unanswerable | 51 | 2 | 49 | 0.0392 [0.0108, 0.1322] | 0 | 0 | 0.0000 | 51 | 2 | 1.0000 |
| C0 | naturally_unanswerable | 15 | 2 | 13 | 0.1333 [0.0374, 0.3788] | 0 | 0 | 0.0000 | 15 | 2 | 1.0000 |
| C0 | removed_evidence | 36 | 0 | 36 | 0.0000 [0.0000, 0.0964] | 0 | 0 | n/a | 36 | 0 | n/a |
| dense_top5_C1 | all | 275 | 66 | 209 | 0.2400 [0.1933, 0.2938] | 275 | 66 | 1.0000 | 0 | 0 | 0.0000 |
| dense_top5_C1 | answerable | 224 | 32 | 192 | 0.1429 [0.1030, 0.1947] | 224 | 32 | 1.0000 | 0 | 0 | 0.0000 |
| dense_top5_C1 | unanswerable | 51 | 34 | 17 | 0.6667 [0.5297, 0.7803] | 51 | 34 | 1.0000 | 0 | 0 | 0.0000 |
| dense_top5_C1 | naturally_unanswerable | 15 | 14 | 1 | 0.9333 [0.7018, 0.9881] | 15 | 14 | 1.0000 | 0 | 0 | 0.0000 |
| dense_top5_C1 | removed_evidence | 36 | 20 | 16 | 0.5556 [0.3958, 0.7046] | 36 | 20 | 1.0000 | 0 | 0 | 0.0000 |
| M1_B512 | all | 275 | 72 | 203 | 0.2618 [0.2134, 0.3168] | 275 | 72 | 1.0000 | 0 | 0 | 0.0000 |
| M1_B512 | answerable | 224 | 33 | 191 | 0.1473 [0.1069, 0.1997] | 224 | 33 | 1.0000 | 0 | 0 | 0.0000 |
| M1_B512 | unanswerable | 51 | 39 | 12 | 0.7647 [0.6324, 0.8600] | 51 | 39 | 1.0000 | 0 | 0 | 0.0000 |
| M1_B512 | naturally_unanswerable | 15 | 15 | 0 | 1.0000 [0.7961, 1.0000] | 15 | 15 | 1.0000 | 0 | 0 | 0.0000 |
| M1_B512 | removed_evidence | 36 | 24 | 12 | 0.6667 [0.5033, 0.7979] | 36 | 24 | 1.0000 | 0 | 0 | 0.0000 |
| M2_B512 | all | 275 | 77 | 198 | 0.2800 [0.2302, 0.3358] | 275 | 77 | 1.0000 | 0 | 0 | 0.0000 |
| M2_B512 | answerable | 224 | 44 | 180 | 0.1964 [0.1497, 0.2534] | 224 | 44 | 1.0000 | 0 | 0 | 0.0000 |
| M2_B512 | unanswerable | 51 | 33 | 18 | 0.6471 [0.5099, 0.7637] | 51 | 33 | 1.0000 | 0 | 0 | 0.0000 |
| M2_B512 | naturally_unanswerable | 15 | 15 | 0 | 1.0000 [0.7961, 1.0000] | 15 | 15 | 1.0000 | 0 | 0 | 0.0000 |
| M2_B512 | removed_evidence | 36 | 18 | 18 | 0.5000 [0.3447, 0.6553] | 36 | 18 | 1.0000 | 0 | 0 | 0.0000 |

`no context` above includes empty and literal `NO CONTEXT` rows; the CSV records both counts separately.

## 6. Faithfulness recomputation

Stage 3 baseline uses `judge_supported=yes` among answered answerable rows. The labeled-subset rows recompute the same denominator with the derived human support label; these labeled subsets are not population estimates because the 64-row sheet is stratum-enriched. Faithfulness CIs use Wilson 95% intervals; item 4 uses item-cluster bootstrap as requested.

| population | arm | n | support source | yes n | yes rate | 95% CI | raw human yes rate | derived human yes rate |
|---|---|---|---|---|---|---|---|---|
| stage3_test_all | C0 | 223 | judge_supported_yes | 0 | 0.0000 | [0.0000, 0.0169] | n/a | n/a |
| stage3_test_all | dense_top5_C1 | 192 | judge_supported_yes | 191 | 0.9948 | [0.9711, 0.9991] | n/a | n/a |
| stage3_test_all | M1_B512 | 191 | judge_supported_yes | 189 | 0.9895 | [0.9626, 0.9971] | n/a | n/a |
| stage3_test_all | M2_B512 | 180 | judge_supported_yes | 179 | 0.9944 | [0.9692, 0.9990] | n/a | n/a |
| labeled_tune | C1 | 6 | human_supported_derived | 5 | 0.8333 | [0.4365, 0.9699] | 0.8333 | 0.8333 |
| labeled_tune | C2 | 6 | human_supported_derived | 6 | 1.0000 | [0.6097, 1.0000] | 1.0000 | 1.0000 |
| labeled_tune | C3 | 6 | human_supported_derived | 6 | 1.0000 | [0.6097, 1.0000] | 1.0000 | 1.0000 |
| labeled_report | C1 | 13 | human_supported_derived | 12 | 0.9231 | [0.6669, 0.9863] | 0.9231 | 0.9231 |
| labeled_report | C2 | 13 | human_supported_derived | 10 | 0.7692 | [0.4974, 0.9182] | 0.7692 | 0.7692 |
| labeled_report | C3 | 8 | human_supported_derived | 7 | 0.8750 | [0.5291, 0.9776] | 0.8750 | 0.8750 |
| labeled_audit | M1_B512 | 10 | human_supported_derived | 10 | 1.0000 | [0.7225, 1.0000] | 1.0000 | 1.0000 |
| labeled_audit | M2_B512 | 9 | human_supported_derived | 7 | 0.7778 | [0.4526, 0.9368] | 0.7778 | 0.7778 |
| labeled_audit | dense_top5_C1 | 11 | human_supported_derived | 11 | 1.0000 | [0.7412, 1.0000] | 1.0000 | 1.0000 |
| labeled_sheet | M1_B512 | 21 | human_supported_derived | 20 | 0.9524 | [0.7733, 0.9915] | 0.9524 | 0.9524 |
| labeled_sheet | M2_B512 | 20 | human_supported_derived | 19 | 0.9500 | [0.7639, 0.9911] | 0.9500 | 0.9500 |
| labeled_sheet | dense_top5_C1 | 23 | human_supported_derived | 21 | 0.9130 | [0.7320, 0.9758] | 0.9130 | 0.9130 |
| labeled_pooled | C1 | 19 | human_supported_derived | 17 | 0.8947 | [0.6861, 0.9706] | 0.8947 | 0.8947 |
| labeled_pooled | C2 | 19 | human_supported_derived | 16 | 0.8421 | [0.6243, 0.9448] | 0.8421 | 0.8421 |
| labeled_pooled | C3 | 14 | human_supported_derived | 13 | 0.9286 | [0.6853, 0.9873] | 0.9286 | 0.9286 |
| labeled_pooled | M1_B512 | 31 | human_supported_derived | 30 | 0.9677 | [0.8381, 0.9943] | 0.9677 | 0.9677 |
| labeled_pooled | M2_B512 | 29 | human_supported_derived | 26 | 0.8966 | [0.7361, 0.9642] | 0.8966 | 0.8966 |
| labeled_pooled | dense_top5_C1 | 34 | human_supported_derived | 32 | 0.9412 | [0.8091, 0.9837] | 0.9412 | 0.9412 |

## 7. New 70-row labeling sheet

Seed `20261202`. Disagreement candidates `17`; unique `15`; selected `15`. Stratified context rows `55`. Every row is unique by `qualified_row_id`. Judge labels, strata, and context state appear only in the key.

| selection stratum | sample stratum | candidates | target | selected |
|---|---|---|---|---|
| human_supported_disagreement | all | 17 | 15 | 15 |
| stratified_context | C0|NO CONTEXT|answerable | 224 | 11 | 11 |
| stratified_context | C0|NO CONTEXT|unanswerable | 51 | 3 | 3 |
| stratified_context | M1_B512|WITH CONTEXT|answerable | 221 | 11 | 11 |
| stratified_context | M1_B512|WITH CONTEXT|unanswerable | 51 | 3 | 3 |
| stratified_context | M2_B512|WITH CONTEXT|answerable | 221 | 11 | 11 |
| stratified_context | M2_B512|WITH CONTEXT|unanswerable | 51 | 3 | 3 |
| stratified_context | dense_top5_C1|WITH CONTEXT|answerable | 221 | 10 | 10 |
| stratified_context | dense_top5_C1|WITH CONTEXT|unanswerable | 51 | 3 | 3 |
| total | all | 1100 | 70 | 70 |

Files: `labeling_sheet.csv`, `labeling_sheet_key.csv`, `labeling_sheet_selection.csv`.

## 8. Second-reader inter-annotator agreement

Joined `50` second-reader rows to the four first-reader review files by `id`; `43` rows have a first-reader decision and enter the primary analysis. `7` first-reader rows were blank (all in `removal_review_clean_remainder.csv`) and are excluded from the primary IAA.

The two reviewers used different vocabularies: first reader `my_decision` (`keep`/`accept`/`reject`/`fix`) versus second reader `human_correct` (`yes`/`no`/`partly`/`abstained`) and `human_supported` (`yes`/`no`/`partly`/`n/a`). The primary table therefore uses an explicit item-decision crosswalk: first `keep`/`Keep` -> `keep`, `reject`/`Reject` -> `remove`, `fix` -> `fix` for answerable/unanswerable sheets; removal-sheet `Accept` -> `remove` and `Reject` -> `keep`; second `human_supported=yes` -> `keep`, `partly` -> `fix`, `no` -> `remove`, and `abstained`+`n/a` -> `keep` (valid naturally unanswerable item).

Label counts:

- First `my_decision`: `{"accept": 11, "keep": 28, "reject": 4, "unreviewed": 7}`.
- Second `human_correct`: `{"abstained": 6, "no": 4, "partly": 3, "yes": 37}`.
- Second `human_supported`: `{"n/a": 6, "no": 15, "partly": 4, "yes": 25}`.

### 8.1 Primary derived item-decision agreement

| group | n | agrees | raw agreement | CP 95% | kappa | kappa bootstrap 95% |
|---|---|---|---|---|---|---|
| overall | 43 | 39 | 0.9070 | [0.7786, 0.9741] | 0.7795 | [0.5821, 0.9460] |
| answerable_review.csv | 23 | 23 | 1.0000 | [0.8518, 1.0000] | 1.0000 | [1.0000, 1.0000] |
| handwritten_unanswerable_review.csv | 6 | 5 | 0.8333 | [0.3588, 0.9958] | 0.0000 | [0.0000, 1.0000] |
| removal_review.csv | 14 | 11 | 0.7857 | [0.4920, 0.9534] | 0.5385 | [0.0000, 1.0000] |

Raw agreement uses Clopper-Pearson 95% intervals; kappa uses 10,000-row bootstrap intervals with seed `20261124`.

#### Primary confusion matrix: overall

| first \ second | keep | remove | fix |
|---|---|---|---|
| keep | 30 | 0 | 1 |
| remove | 1 | 9 | 2 |
| fix | 0 | 0 | 0 |

#### Primary confusion matrix: `answerable_review.csv`

| first \ second | keep | remove | fix |
|---|---|---|---|
| keep | 23 | 0 | 0 |
| remove | 0 | 0 | 0 |
| fix | 0 | 0 | 0 |

#### Primary confusion matrix: `handwritten_unanswerable_review.csv`

| first \ second | keep | remove | fix |
|---|---|---|---|
| keep | 5 | 0 | 0 |
| remove | 1 | 0 | 0 |
| fix | 0 | 0 | 0 |

#### Primary confusion matrix: `removal_review.csv`

| first \ second | keep | remove | fix |
|---|---|---|---|
| keep | 2 | 0 | 1 |
| remove | 0 | 9 | 2 |
| fix | 0 | 0 | 0 |

### 8.2 Strict crosswalk (descriptive only; labels are not the same construct)

| field pair | n | raw agreement | kappa | note |
|---|---|---|---|---|
| first_my_decision__human_correct | 50 | n/a | n/a | No shared label vocabulary; descriptive cross-tab only. Kappa is not meaningful because the label sets are not the same construct. |
| first_my_decision__human_supported | 50 | n/a | n/a | No shared label vocabulary; descriptive cross-tab only. Kappa is not meaningful because the label sets are not the same construct. |

The following matrices are full cross-tabs, not IAA estimates: first `my_decision` and second `human_correct`/`human_supported` do not share a label scale.

#### Cross-tab: first `my_decision` × second `human_correct`

| first \ second | abstained | no | partly | yes |
|---|---|---|---|---|
| accept | 0 | 3 | 2 | 6 |
| keep | 5 | 0 | 0 | 23 |
| reject | 1 | 0 | 0 | 3 |
| unreviewed | 0 | 1 | 1 | 5 |

#### Cross-tab: first `my_decision` × second `human_supported`

| first \ second | n/a | no | partly | yes |
|---|---|---|---|---|
| accept | 0 | 9 | 2 | 0 |
| keep | 5 | 0 | 0 | 23 |
| reject | 1 | 0 | 1 | 2 |
| unreviewed | 0 | 6 | 1 | 0 |

### 8.3 Shared same-name fields

The only same-name shared fields are inherited dataset metadata copied when `second_reader_sample.csv` was built; they are not independent second-reader annotations. The table is a copy audit, not IAA.

| field | n both | exact agree | normalized agree | CP 95% | kappa | role |
|---|---|---|---|---|---|---|
| source_file | 50 | 50/50 (1.0000) | 50/50 (1.0000) | [0.9289, 1.0000] | 1.0000 | copied_metadata_not_independent_annotation |
| question | 50 | 50/50 (1.0000) | 50/50 (1.0000) | [0.9289, 1.0000] | 1.0000 | copied_metadata_not_independent_annotation |
| hidden_gold_answer | 21 | 20/21 (0.9524) | 21/21 (1.0000) | [0.8389, 1.0000] | 1.0000 | copied_metadata_not_independent_annotation |
| audit_status_new | 21 | 21/21 (1.0000) | 21/21 (1.0000) | [0.8389, 1.0000] | 1.0000 | copied_metadata_not_independent_annotation |
| hidden_count | 21 | 0/21 (0.0000) | 21/21 (1.0000) | [0.8389, 1.0000] | 1.0000 | copied_metadata_not_independent_annotation |
| context_sent | 21 | 21/21 (1.0000) | 21/21 (1.0000) | [0.8389, 1.0000] | 1.0000 | copied_metadata_not_independent_annotation |
| clean_sample | 21 | 0/21 (0.0000) | 21/21 (1.0000) | [0.8389, 1.0000] | 1.0000 | copied_metadata_not_independent_annotation |
| gold_answer | 23 | 20/23 (0.8696) | 23/23 (1.0000) | [0.8518, 1.0000] | 1.0000 | copied_metadata_not_independent_annotation |
| dense_top10 | 6 | 6/6 (1.0000) | 6/6 (1.0000) | [0.5407, 1.0000] | 1.0000 | copied_metadata_not_independent_annotation |
| bm25_top10 | 6 | 5/6 (0.8333) | 6/6 (1.0000) | [0.5407, 1.0000] | 1.0000 | copied_metadata_not_independent_annotation |
| passage_text | 23 | 23/23 (1.0000) | 23/23 (1.0000) | [0.8518, 1.0000] | 1.0000 | copied_metadata_not_independent_annotation |
| alt_gold_ids | 9 | 9/9 (1.0000) | 9/9 (1.0000) | [0.6637, 1.0000] | 1.0000 | copied_metadata_not_independent_annotation |
| check_flags | 23 | 23/23 (1.0000) | 23/23 (1.0000) | [0.8518, 1.0000] | 1.0000 | copied_metadata_not_independent_annotation |

Normalization: `clean_sample` is lowercased, `hidden_count` is compared numerically, Bengali digits are mapped to ASCII, and LRM/RLM marks are stripped before comparison; `exact agree` remains the unnormalized check.

#### Copy-audit confusion matrices for categorical metadata

#### Copy-audit confusion: `audit_status_new`

| first \ second | ambiguous | clean |
|---|---|---|
| ambiguous | 6 | 0 |
| clean | 0 | 15 |

#### Copy-audit confusion: `clean_sample`

| first \ second | false | true |
|---|---|---|
| false | 13 | 0 |
| true | 0 | 8 |

The full categorical copy-audit matrices are in `second_reader_confusion.csv` under `analysis=shared_copied_metadata`; free-text metadata fields are exact-copy checks, not annotation fields.

Files: `second_reader_join.csv`, `second_reader_agreement.csv`, `second_reader_shared_fields.csv`, `second_reader_confusion.csv`.

## Output files

- `abstention_decomposition.csv`
- `accuracy_paired_differences.csv`
- `accuracy_sensitivity.csv`
- `audit_sheet_agreement.csv`
- `audit_sheet_overlap.csv`
- `derived_supported_changes.csv`
- `descriptive_counts.md`
- `duplicate_pooled_rows.csv`
- `faithfulness_recomputed.csv`
- `followup5_continuation_report.md`
- `followup5_continuation_run.json`
- `judge_sensitivity_pooled.csv`
- `judge_sensitivity_rows.csv`
- `labeling_sheet.csv`
- `labeling_sheet_key.csv`
- `labeling_sheet_selection.csv`
- `second_reader_agreement.csv`
- `second_reader_confusion.csv`
- `second_reader_join.csv`
- `second_reader_shared_fields.csv`
- `supported_agreement.csv`
- `with_context_confusion.csv`

