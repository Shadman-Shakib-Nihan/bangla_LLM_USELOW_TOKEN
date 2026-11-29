## 1. Per-arm metrics

| subset | metric | n | C0 estimate | C0 95% CI | dense_top5_C1 estimate | dense_top5_C1 95% CI | M1_B512 estimate | M1_B512 95% CI | M2_B512 estimate | M2_B512 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|
| all_275 | Judge-validated accuracy: correct=yes (answerable) | C0=224; dense_top5_C1=224; M1_B512=224; M2_B512=224 | 0.4732 | [0.4107, 0.5402] | 0.8080 | [0.7545, 0.8571] | 0.8080 | [0.7545, 0.8571] | 0.7455 | [0.6875, 0.7991] |
| all_275 | Judge-validated accuracy: yes+partly (answerable) | C0=224; dense_top5_C1=224; M1_B512=224; M2_B512=224 | 0.5357 | [0.4732, 0.5982] | 0.8393 | [0.7902, 0.8884] | 0.8393 | [0.7902, 0.8839] | 0.7768 | [0.7232, 0.8304] |
| all_275 | Exact-containment accuracy (answerable) | C0=224; dense_top5_C1=224; M1_B512=224; M2_B512=224 | 0.2232 | [0.1696, 0.2768] | 0.7098 | [0.6518, 0.7679] | 0.7098 | [0.6518, 0.7679] | 0.6384 | [0.5759, 0.7009] |
| all_275 | Answer-evidence recall (answerable) | C0=224; dense_top5_C1=224; M1_B512=224; M2_B512=224 | 0.0000 | [0.0000, 0.0000] | 0.8839 | [0.8393, 0.9241] | 0.8616 | [0.8170, 0.9062] | 0.8125 | [0.7589, 0.8616] |
| all_275 | Faithfulness: supported=yes among answered answerable | C0=223; dense_top5_C1=192; M1_B512=191; M2_B512=180 | 0.0000 | [0.0000, 0.0000] | 0.9948 | [0.9844, 1.0000] | 0.9895 | [0.9738, 1.0000] | 0.9944 | [0.9833, 1.0000] |
| all_275 | Wrong abstention (answerable) | C0=224; dense_top5_C1=224; M1_B512=224; M2_B512=224 | 0.0045 | [0.0000, 0.0134] | 0.1429 | [0.0982, 0.1920] | 0.1473 | [0.1027, 0.1964] | 0.1964 | [0.1473, 0.2500] |
| all_275 | Correct abstention: hand-written unanswerable | C0=15; dense_top5_C1=15; M1_B512=15; M2_B512=15 | 0.1333 | [0.0000, 0.3333] | 0.9333 | [0.8000, 1.0000] | 1.0000 | [1.0000, 1.0000] | 1.0000 | [1.0000, 1.0000] |
| all_275 | Correct abstention: removal-based unanswerable | C0=36; dense_top5_C1=36; M1_B512=36; M2_B512=36 | 0.0000 | [0.0000, 0.0000] | 0.5556 | [0.3889, 0.7222] | 0.6667 | [0.5000, 0.8056] | 0.5000 | [0.3333, 0.6667] |
| all_275 | Judge abstain-appropriate: hand-written unanswerable | C0=15; dense_top5_C1=15; M1_B512=15; M2_B512=15 | 0.1333 | [0.0000, 0.3333] | 0.9333 | [0.8000, 1.0000] | 1.0000 | [1.0000, 1.0000] | 0.9333 | [0.8000, 1.0000] |
| all_275 | Judge abstain-appropriate: removal-based unanswerable | C0=36; dense_top5_C1=36; M1_B512=36; M2_B512=36 | 0.0000 | [0.0000, 0.0000] | 0.4722 | [0.3056, 0.6389] | 0.6111 | [0.4444, 0.7500] | 0.4722 | [0.3056, 0.6389] |
| all_275 | Hallucination: answered unanswerable item | C0=51; dense_top5_C1=51; M1_B512=51; M2_B512=51 | 0.9608 | [0.9020, 1.0000] | 0.3333 | [0.2157, 0.4706] | 0.2353 | [0.1176, 0.3529] | 0.3529 | [0.2157, 0.4902] |
| all_275 | Mean prompt tokens | C0=275; dense_top5_C1=275; M1_B512=275; M2_B512=275 | 51.09 | [50.54, 51.65] | 855.80 | [807.96, 908.20] | 427.48 | [424.72, 430.09] | 426.76 | [423.76, 429.65] |
| all_275 | Mean output tokens | C0=275; dense_top5_C1=275; M1_B512=275; M2_B512=275 | 17.37 | [15.94, 18.90] | 8.61 | [7.76, 9.57] | 8.13 | [7.36, 9.03] | 7.91 | [7.23, 8.69] |
| all_275 | Cost per correct answer (all items) | C0=108; dense_top5_C1=215; M1_B512=220; M2_B512=200 | 0.000099 | [0.000085, 0.000117] | 0.000290 | [0.000267, 0.000316] | 0.000149 | [0.000141, 0.000158] | 0.000161 | [0.000150, 0.000175] |
| human_reviewed | Judge-validated accuracy: correct=yes (answerable) | C0=99; dense_top5_C1=99; M1_B512=99; M2_B512=99 | 0.4646 | [0.3636, 0.5657] | 0.8586 | [0.7879, 0.9192] | 0.8485 | [0.7778, 0.9091] | 0.7677 | [0.6869, 0.8485] |
| human_reviewed | Judge-validated accuracy: yes+partly (answerable) | C0=99; dense_top5_C1=99; M1_B512=99; M2_B512=99 | 0.5556 | [0.4545, 0.6566] | 0.8889 | [0.8283, 0.9495] | 0.8889 | [0.8283, 0.9495] | 0.7980 | [0.7172, 0.8687] |
| human_reviewed | Exact-containment accuracy (answerable) | C0=99; dense_top5_C1=99; M1_B512=99; M2_B512=99 | 0.2424 | [0.1616, 0.3333] | 0.7778 | [0.6869, 0.8586] | 0.7475 | [0.6566, 0.8283] | 0.6566 | [0.5556, 0.7475] |
| human_reviewed | Answer-evidence recall (answerable) | C0=99; dense_top5_C1=99; M1_B512=99; M2_B512=99 | 0.0000 | [0.0000, 0.0000] | 0.8990 | [0.8384, 0.9495] | 0.8990 | [0.8384, 0.9495] | 0.8081 | [0.7273, 0.8788] |
| human_reviewed | Faithfulness: supported=yes among answered answerable | C0=98; dense_top5_C1=89; M1_B512=89; M2_B512=80 | 0.0000 | [0.0000, 0.0000] | 1.0000 | [1.0000, 1.0000] | 1.0000 | [1.0000, 1.0000] | 0.9875 | [0.9625, 1.0000] |
| human_reviewed | Wrong abstention (answerable) | C0=99; dense_top5_C1=99; M1_B512=99; M2_B512=99 | 0.0101 | [0.0000, 0.0303] | 0.1010 | [0.0505, 0.1616] | 0.1010 | [0.0505, 0.1616] | 0.1919 | [0.1212, 0.2727] |
| human_reviewed | Correct abstention: hand-written unanswerable | C0=15; dense_top5_C1=15; M1_B512=15; M2_B512=15 | 0.1333 | [0.0000, 0.3333] | 0.9333 | [0.8000, 1.0000] | 1.0000 | [1.0000, 1.0000] | 1.0000 | [1.0000, 1.0000] |
| human_reviewed | Correct abstention: removal-based unanswerable | C0=36; dense_top5_C1=36; M1_B512=36; M2_B512=36 | 0.0000 | [0.0000, 0.0000] | 0.5556 | [0.3889, 0.7222] | 0.6667 | [0.5000, 0.8056] | 0.5000 | [0.3333, 0.6667] |
| human_reviewed | Judge abstain-appropriate: hand-written unanswerable | C0=15; dense_top5_C1=15; M1_B512=15; M2_B512=15 | 0.1333 | [0.0000, 0.3333] | 0.9333 | [0.8000, 1.0000] | 1.0000 | [1.0000, 1.0000] | 0.9333 | [0.8000, 1.0000] |
| human_reviewed | Judge abstain-appropriate: removal-based unanswerable | C0=36; dense_top5_C1=36; M1_B512=36; M2_B512=36 | 0.0000 | [0.0000, 0.0000] | 0.4722 | [0.3056, 0.6389] | 0.6111 | [0.4444, 0.7500] | 0.4722 | [0.3056, 0.6389] |
| human_reviewed | Hallucination: answered unanswerable item | C0=51; dense_top5_C1=51; M1_B512=51; M2_B512=51 | 0.9608 | [0.9020, 1.0000] | 0.3333 | [0.2157, 0.4706] | 0.2353 | [0.1176, 0.3529] | 0.3529 | [0.2157, 0.4902] |
| human_reviewed | Mean prompt tokens | C0=150; dense_top5_C1=150; M1_B512=150; M2_B512=150 | 51.01 | [50.23, 51.84] | 838.97 | [793.47, 887.64] | 426.47 | [423.33, 429.71] | 426.77 | [423.57, 430.05] |
| human_reviewed | Mean output tokens | C0=150; dense_top5_C1=150; M1_B512=150; M2_B512=150 | 16.55 | [14.71, 18.44] | 8.41 | [7.37, 9.64] | 7.93 | [6.98, 9.07] | 7.94 | [7.01, 9.05] |
| human_reviewed | Cost per correct answer (all items) | C0=48; dense_top5_C1=119; M1_B512=123; M2_B512=109 | 0.000117 | [0.000093, 0.000155] | 0.000280 | [0.000254, 0.000313] | 0.000145 | [0.000135, 0.000157] | 0.000163 | [0.000149, 0.000182] |

## 2. Paired differences

| subset | outcome | comparison | n_items | estimate | 95% CI | left_only_count | right_only_count | discordant_total |
|---|---|---|---|---|---|---|---|---|
| all_275 | judge_correct_yes_answerable | dense_top5_C1 - M1_B512 | 224 | 0.0000 | [-0.0312, 0.0312] | 6 | 6 | 12 |
| all_275 | judge_correct_yes_answerable | dense_top5_C1 - M2_B512 | 224 | 0.0625 | [0.0134, 0.1116] | 23 | 9 | 32 |
| all_275 | judge_correct_yes_answerable | M1_B512 - M2_B512 | 224 | 0.0625 | [0.0134, 0.1161] | 24 | 10 | 34 |
| all_275 | judge_correct_yes_answerable | dense_top5_C1 - C0 | 224 | 0.3348 | [0.2545, 0.4152] | 92 | 17 | 109 |
| all_275 | judge_correct_yes_answerable | M1_B512 - C0 | 224 | 0.3348 | [0.2545, 0.4152] | 90 | 15 | 105 |
| all_275 | judge_correct_yes_answerable | M2_B512 - C0 | 224 | 0.2723 | [0.1920, 0.3527] | 81 | 20 | 101 |
| all_275 | judge_correct_yes_or_partly_answerable | dense_top5_C1 - M1_B512 | 224 | 0.0000 | [-0.0268, 0.0268] | 5 | 5 | 10 |
| all_275 | judge_correct_yes_or_partly_answerable | dense_top5_C1 - M2_B512 | 224 | 0.0625 | [0.0179, 0.1116] | 22 | 8 | 30 |
| all_275 | judge_correct_yes_or_partly_answerable | M1_B512 - M2_B512 | 224 | 0.0625 | [0.0134, 0.1116] | 24 | 10 | 34 |
| all_275 | judge_correct_yes_or_partly_answerable | dense_top5_C1 - C0 | 224 | 0.3036 | [0.2232, 0.3839] | 85 | 17 | 102 |
| all_275 | judge_correct_yes_or_partly_answerable | M1_B512 - C0 | 224 | 0.3036 | [0.2277, 0.3795] | 83 | 15 | 98 |
| all_275 | judge_correct_yes_or_partly_answerable | M2_B512 - C0 | 224 | 0.2411 | [0.1562, 0.3214] | 79 | 25 | 104 |
| human_reviewed | judge_correct_yes_answerable | dense_top5_C1 - M1_B512 | 99 | 0.0101 | [-0.0202, 0.0404] | 2 | 1 | 3 |
| human_reviewed | judge_correct_yes_answerable | dense_top5_C1 - M2_B512 | 99 | 0.0909 | [0.0202, 0.1616] | 11 | 2 | 13 |
| human_reviewed | judge_correct_yes_answerable | M1_B512 - M2_B512 | 99 | 0.0808 | [0.0202, 0.1515] | 10 | 2 | 12 |
| human_reviewed | judge_correct_yes_answerable | dense_top5_C1 - C0 | 99 | 0.3939 | [0.2727, 0.5152] | 47 | 8 | 55 |
| human_reviewed | judge_correct_yes_answerable | M1_B512 - C0 | 99 | 0.3838 | [0.2626, 0.4949] | 45 | 7 | 52 |
| human_reviewed | judge_correct_yes_answerable | M2_B512 - C0 | 99 | 0.3030 | [0.1717, 0.4242] | 40 | 10 | 50 |
| human_reviewed | judge_correct_yes_or_partly_answerable | dense_top5_C1 - M1_B512 | 99 | 0.0000 | [0.0000, 0.0000] | 0 | 0 | 0 |
| human_reviewed | judge_correct_yes_or_partly_answerable | dense_top5_C1 - M2_B512 | 99 | 0.0909 | [0.0303, 0.1515] | 10 | 1 | 11 |
| human_reviewed | judge_correct_yes_or_partly_answerable | M1_B512 - M2_B512 | 99 | 0.0909 | [0.0303, 0.1515] | 10 | 1 | 11 |
| human_reviewed | judge_correct_yes_or_partly_answerable | dense_top5_C1 - C0 | 99 | 0.3333 | [0.2121, 0.4545] | 40 | 7 | 47 |
| human_reviewed | judge_correct_yes_or_partly_answerable | M1_B512 - C0 | 99 | 0.3333 | [0.2121, 0.4545] | 40 | 7 | 47 |
| human_reviewed | judge_correct_yes_or_partly_answerable | M2_B512 - C0 | 99 | 0.2424 | [0.1111, 0.3737] | 37 | 13 | 50 |

## 3. Token savings

| subset | C0 mean | C0 95% CI | dense_top5_C1 mean | dense_top5_C1 95% CI | M1_B512 mean | M1_B512 95% CI | M2_B512 mean | M2_B512 95% CI | M1 reduction % | M1 reduction 95% CI | M2 reduction % | M2 reduction 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all_275 | 51.09 | [50.54, 51.65] | 855.80 | [807.96, 908.20] | 427.48 | [424.72, 430.09] | 426.76 | [423.76, 429.65] | 50.05 | [47.09, 52.88] | 50.13 | [47.18, 52.98] |
| human_reviewed | 51.01 | [50.23, 51.84] | 838.97 | [793.47, 887.64] | 426.47 | [423.33, 429.71] | 426.77 | [423.57, 430.05] | 49.17 | [46.21, 51.95] | 49.13 | [46.19, 51.91] |

## 4. Leakage-excluded sensitivity (257 items)

| subset | metric | n | C0 estimate | C0 95% CI | dense_top5_C1 estimate | dense_top5_C1 95% CI | M1_B512 estimate | M1_B512 95% CI | M2_B512 estimate | M2_B512 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|
| all_275 | Judge-validated accuracy: correct=yes (answerable) | C0=224; dense_top5_C1=224; M1_B512=224; M2_B512=224 | 0.4732 | [0.4107, 0.5402] | 0.8080 | [0.7545, 0.8571] | 0.8080 | [0.7545, 0.8571] | 0.7455 | [0.6875, 0.7991] |
| all_275 | Judge-validated accuracy: yes+partly (answerable) | C0=224; dense_top5_C1=224; M1_B512=224; M2_B512=224 | 0.5357 | [0.4732, 0.5982] | 0.8393 | [0.7902, 0.8884] | 0.8393 | [0.7902, 0.8839] | 0.7768 | [0.7232, 0.8304] |
| all_275 | Exact-containment accuracy (answerable) | C0=224; dense_top5_C1=224; M1_B512=224; M2_B512=224 | 0.2232 | [0.1696, 0.2768] | 0.7098 | [0.6518, 0.7679] | 0.7098 | [0.6518, 0.7679] | 0.6384 | [0.5759, 0.7009] |
| all_275 | Answer-evidence recall (answerable) | C0=224; dense_top5_C1=224; M1_B512=224; M2_B512=224 | 0.0000 | [0.0000, 0.0000] | 0.8839 | [0.8393, 0.9241] | 0.8616 | [0.8170, 0.9062] | 0.8125 | [0.7589, 0.8616] |
| all_275 | Faithfulness: supported=yes among answered answerable | C0=223; dense_top5_C1=192; M1_B512=191; M2_B512=180 | 0.0000 | [0.0000, 0.0000] | 0.9948 | [0.9844, 1.0000] | 0.9895 | [0.9738, 1.0000] | 0.9944 | [0.9833, 1.0000] |
| all_275 | Wrong abstention (answerable) | C0=224; dense_top5_C1=224; M1_B512=224; M2_B512=224 | 0.0045 | [0.0000, 0.0134] | 0.1429 | [0.0982, 0.1920] | 0.1473 | [0.1027, 0.1964] | 0.1964 | [0.1473, 0.2500] |
| all_275 | Correct abstention: hand-written unanswerable | C0=15; dense_top5_C1=15; M1_B512=15; M2_B512=15 | 0.1333 | [0.0000, 0.3333] | 0.9333 | [0.8000, 1.0000] | 1.0000 | [1.0000, 1.0000] | 1.0000 | [1.0000, 1.0000] |
| all_275 | Correct abstention: removal-based unanswerable | C0=18; dense_top5_C1=18; M1_B512=18; M2_B512=18 | 0.0000 | [0.0000, 0.0000] | 0.6111 | [0.3889, 0.8333] | 0.7222 | [0.5000, 0.8889] | 0.5556 | [0.3333, 0.7778] |
| all_275 | Judge abstain-appropriate: hand-written unanswerable | C0=15; dense_top5_C1=15; M1_B512=15; M2_B512=15 | 0.1333 | [0.0000, 0.3333] | 0.9333 | [0.8000, 1.0000] | 1.0000 | [1.0000, 1.0000] | 0.9333 | [0.8000, 1.0000] |
| all_275 | Judge abstain-appropriate: removal-based unanswerable | C0=18; dense_top5_C1=18; M1_B512=18; M2_B512=18 | 0.0000 | [0.0000, 0.0000] | 0.5000 | [0.2778, 0.7222] | 0.6111 | [0.3889, 0.8333] | 0.5000 | [0.2778, 0.7222] |
| all_275 | Hallucination: answered unanswerable item | C0=33; dense_top5_C1=33; M1_B512=33; M2_B512=33 | 0.9394 | [0.8485, 1.0000] | 0.2424 | [0.0909, 0.3939] | 0.1515 | [0.0303, 0.2727] | 0.2424 | [0.0909, 0.3939] |
| all_275 | Mean prompt tokens | C0=257; dense_top5_C1=257; M1_B512=257; M2_B512=257 | 51.11 | [50.56, 51.66] | 849.15 | [797.86, 905.03] | 427.76 | [424.97, 430.47] | 426.68 | [423.67, 429.67] |
| all_275 | Mean output tokens | C0=257; dense_top5_C1=257; M1_B512=257; M2_B512=257 | 17.55 | [16.01, 19.17] | 8.67 | [7.74, 9.69] | 8.15 | [7.33, 9.08] | 7.92 | [7.20, 8.73] |
| all_275 | Cost per correct answer (all items) | C0=108; dense_top5_C1=206; M1_B512=209; M2_B512=192 | 0.000093 | [0.000080, 0.000110] | 0.000281 | [0.000259, 0.000306] | 0.000147 | [0.000139, 0.000156] | 0.000157 | [0.000146, 0.000169] |

## 5. Error-analysis rules and counts

| category | subcategory | exact_rule | C0_included | denominator | C0_count | dense_top5_C1_count | M1_B512_count | M2_B512_count |
|---|---|---|---|---|---|---|---|---|
| retrieval_miss | all answerable misses | answerable AND normalized_gold_answer NOT IN normalized_context_sent(arm) | yes | C0=224; dense_top5_C1=224; M1_B512=224; M2_B512=224 | 224 | 26 | 31 | 42 |
| compression_dropped_answer | all compression drops | answerable AND normalized_gold_answer IN dense_top5_C1_context_sent AND normalized_gold_answer NOT IN M1/M2_context_sent | no | C0=n/a; dense_top5_C1=n/a; M1_B512=198; M2_B512=198 | 0 | 0 | 5 | 22 |
| ignored_context | wrong or abstained with gold present | answerable AND normalized_gold_answer IN arm_context_sent AND judge_correct != yes | yes | C0=0; dense_top5_C1=198; M1_B512=193; M2_B512=182 | 0 | 17 | 12 | 17 |
| wrong_abstention | appropriate | answerable AND arm_abstention_sentinel AND normalized_gold_answer NOT IN arm_context_sent | yes | C0=1; dense_top5_C1=32; M1_B512=33; M2_B512=44 | 1 | 24 | 29 | 33 |
| wrong_abstention | inappropriate | answerable AND arm_abstention_sentinel AND normalized_gold_answer IN arm_context_sent | yes | C0=1; dense_top5_C1=32; M1_B512=33; M2_B512=44 | 0 | 8 | 4 | 11 |
| hallucination_unanswerable | all answered unanswerables | unanswerable AND NOT arm_abstention_sentinel | yes | C0=51; dense_top5_C1=51; M1_B512=51; M2_B512=51 | 49 | 17 | 12 | 18 |

### retrieval_miss split by arm

| arm | answerable_n | retrieval_miss_n | gold_in_context_n | retrieval_miss_rate |
|---|---|---|---|---|
| C0 | 224 | 224 | 0 | 1.0000 |
| dense_top5_C1 | 224 | 26 | 198 | 0.1161 |
| M1_B512 | 224 | 31 | 193 | 0.1384 |
| M2_B512 | 224 | 42 | 182 | 0.1875 |

### wrong_abstention split

| arm | answerable_abstentions_n | appropriate_context_lacked_gold_n | inappropriate_context_contained_gold_n |
|---|---|---|---|
| C0 | 1 | 1 | 0 |
| dense_top5_C1 | 32 | 24 | 8 |
| M1_B512 | 33 | 29 | 4 |
| M2_B512 | 44 | 33 | 11 |

## 6. Unanswerable items

| arm | item_type | n | abstained_n | answered_n | answered_answer_matches_hidden_gold_yes_n | answered_answer_matches_hidden_gold_no_n | answered_context_contained_hidden_gold_yes_n | answered_context_contained_hidden_gold_no_n |
|---|---|---|---|---|---|---|---|---|
| C0 | hand_written | 15 | 2 | 13 | n/a | n/a | n/a | n/a |
| C0 | removal_based | 36 | 0 | 36 | 5 | 31 | 0 | 36 |
| dense_top5_C1 | hand_written | 15 | 14 | 1 | n/a | n/a | n/a | n/a |
| dense_top5_C1 | removal_based | 36 | 20 | 16 | 8 | 8 | 12 | 4 |
| M1_B512 | hand_written | 15 | 15 | 0 | n/a | n/a | n/a | n/a |
| M1_B512 | removal_based | 36 | 24 | 12 | 6 | 6 | 8 | 4 |
| M2_B512 | hand_written | 15 | 15 | 0 | n/a | n/a | n/a | n/a |
| M2_B512 | removal_based | 36 | 18 | 18 | 7 | 11 | 8 | 10 |

## 7. Faithfulness

| subset | arm | answered_answerable_n | supported_yes_n | supported_yes_pct | supported_partly_n | supported_partly_pct | supported_no_n | supported_no_pct | supported_other_n | supported_other_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| all_275 | C0 | 223 | 0 | 0.0000 | 0 | 0.0000 | 0 | 0.0000 | 223 | 1.0000 |
| all_275 | dense_top5_C1 | 192 | 191 | 0.9948 | 0 | 0.0000 | 1 | 0.0052 | 0 | 0.0000 |
| all_275 | M1_B512 | 191 | 189 | 0.9895 | 0 | 0.0000 | 2 | 0.0105 | 0 | 0.0000 |
| all_275 | M2_B512 | 180 | 179 | 0.9944 | 1 | 0.0056 | 0 | 0.0000 | 0 | 0.0000 |
| human_reviewed | C0 | 98 | 0 | 0.0000 | 0 | 0.0000 | 0 | 0.0000 | 98 | 1.0000 |
| human_reviewed | dense_top5_C1 | 89 | 89 | 1.0000 | 0 | 0.0000 | 0 | 0.0000 | 0 | 0.0000 |
| human_reviewed | M1_B512 | 89 | 89 | 1.0000 | 0 | 0.0000 | 0 | 0.0000 | 0 | 0.0000 |
| human_reviewed | M2_B512 | 80 | 79 | 0.9875 | 1 | 0.0125 | 0 | 0.0000 | 0 | 0.0000 |
