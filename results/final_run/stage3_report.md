# Stage 3 final scoring

- status: `stage3_complete_pending_stage4_human_labels`
- offline: `true`; api_calls_made: `0`
- protected hashes: `20` verified before and after
- bootstrap: `10000` item-cluster replicates, seed `20261124`

## Metric definitions

- subsets:
  - all_275: All 275 test items (25 Stage 0 canary + 250 Stage 1 items)
  - human_reviewed: Frozen custom_final_v3.csv review_status == human_reviewed (150 items)
- judge_validated_accuracy: answerable: judge_correct == yes; unanswerable: judge_correct == abstained
- exact_match_accuracy: answerable: normalized model text exactly equals normalized gold answer; unanswerable: exact abstention sentinel
- answer_evidence_recall: answerable only: normalized gold answer is an exact substring of the frozen context_sent
- abstention: normalized model text exactly equals sentinel_for(arm): DONT_KNOW for C0, INSUFFICIENT_EVIDENCE otherwise
- unanswerable_splits: removed_evidence: removed_evidence_ids present; hand-written: naturally_unanswerable
- tokens_and_cost: generation usage from frozen JSONL; output_tokens includes thinking_tokens; conservative cost uses $0.25/M input and $1.50/M output+thinking, with cached rows charged $0
- bootstrap: item-cluster bootstrap, 10,000 replicates, seed 20261124, percentile 95% CI; paired comparisons resample the same item clusters for both arms
- wilson: Wilson score 95% interval for binomial proportions

## Per-arm metrics

### All 275 (n=275)

| metric | n | arm | estimate | Wilson 95% CI | bootstrap 95% CI |
|---|---:|---|---:|---|---|
| Judge-validated accuracy | 275 | C0 | 0.3927 | [0.3369, 0.4515] | [0.3345, 0.4509] |
| Judge-validated accuracy | 275 | dense_top5_C1 | 0.7818 | [0.7293, 0.8266] | [0.7309, 0.8291] |
| Judge-validated accuracy | 275 | M1_B512 | 0.8000 | [0.7487, 0.8430] | [0.7527, 0.8473] |
| Judge-validated accuracy | 275 | M2_B512 | 0.7273 | [0.6718, 0.7765] | [0.6727, 0.7818] |
| Exact-match accuracy | 275 | C0 | 0.0436 | [0.0251, 0.0747] | [0.0218, 0.0691] |
| Exact-match accuracy | 275 | dense_top5_C1 | 0.3818 | [0.3264, 0.4405] | [0.3236, 0.4400] |
| Exact-match accuracy | 275 | M1_B512 | 0.4182 | [0.3614, 0.4772] | [0.3600, 0.4764] |
| Exact-match accuracy | 275 | M2_B512 | 0.3891 | [0.3334, 0.4479] | [0.3309, 0.4473] |
| Answer-evidence recall | 224 | C0 | 0.0000 | [0.0000, 0.0169] | [0.0000, 0.0000] |
| Answer-evidence recall | 224 | dense_top5_C1 | 0.8839 | [0.8354, 0.9195] | [0.8393, 0.9241] |
| Answer-evidence recall | 224 | M1_B512 | 0.8616 | [0.8103, 0.9008] | [0.8170, 0.9062] |
| Answer-evidence recall | 224 | M2_B512 | 0.8125 | [0.7563, 0.8582] | [0.7589, 0.8616] |
| Abstention rate: answerable | 224 | C0 | 0.0045 | [0.0008, 0.0248] | [0.0000, 0.0134] |
| Abstention rate: answerable | 224 | dense_top5_C1 | 0.1429 | [0.1030, 0.1947] | [0.0982, 0.1920] |
| Abstention rate: answerable | 224 | M1_B512 | 0.1473 | [0.1069, 0.1997] | [0.1027, 0.1964] |
| Abstention rate: answerable | 224 | M2_B512 | 0.1964 | [0.1497, 0.2534] | [0.1473, 0.2500] |
| Abstention rate: unanswerable all | 51 | C0 | 0.0392 | [0.0108, 0.1322] | [0.0000, 0.0980] |
| Abstention rate: unanswerable all | 51 | dense_top5_C1 | 0.6667 | [0.5297, 0.7803] | [0.5294, 0.7843] |
| Abstention rate: unanswerable all | 51 | M1_B512 | 0.7647 | [0.6324, 0.8600] | [0.6471, 0.8824] |
| Abstention rate: unanswerable all | 51 | M2_B512 | 0.6471 | [0.5099, 0.7637] | [0.5098, 0.7843] |
| Abstention rate: removed-evidence | 36 | C0 | 0.0000 | [0.0000, 0.0964] | [0.0000, 0.0000] |
| Abstention rate: removed-evidence | 36 | dense_top5_C1 | 0.5556 | [0.3958, 0.7046] | [0.3889, 0.7222] |
| Abstention rate: removed-evidence | 36 | M1_B512 | 0.6667 | [0.5033, 0.7979] | [0.5000, 0.8056] |
| Abstention rate: removed-evidence | 36 | M2_B512 | 0.5000 | [0.3447, 0.6553] | [0.3333, 0.6667] |
| Abstention rate: hand-written unanswerable | 15 | C0 | 0.1333 | [0.0374, 0.3788] | [0.0000, 0.3333] |
| Abstention rate: hand-written unanswerable | 15 | dense_top5_C1 | 0.9333 | [0.7018, 0.9881] | [0.8000, 1.0000] |
| Abstention rate: hand-written unanswerable | 15 | M1_B512 | 1.0000 | [0.7961, 1.0000] | [1.0000, 1.0000] |
| Abstention rate: hand-written unanswerable | 15 | M2_B512 | 1.0000 | [0.7961, 1.0000] | [1.0000, 1.0000] |
| Avg prompt tokens | 275 | C0 | 51.09 | n/a | [50.54, 51.65] |
| Avg prompt tokens | 275 | dense_top5_C1 | 855.80 | n/a | [807.96, 908.20] |
| Avg prompt tokens | 275 | M1_B512 | 427.48 | n/a | [424.72, 430.09] |
| Avg prompt tokens | 275 | M2_B512 | 426.76 | n/a | [423.76, 429.65] |
| Avg output tokens | 275 | C0 | 17.37 | n/a | [15.94, 18.90] |
| Avg output tokens | 275 | dense_top5_C1 | 8.61 | n/a | [7.76, 9.57] |
| Avg output tokens | 275 | M1_B512 | 8.13 | n/a | [7.36, 9.03] |
| Avg output tokens | 275 | M2_B512 | 7.91 | n/a | [7.23, 8.69] |
| Conservative generation cost (USD/item) | 275 | C0 | 0.000039 | n/a | [0.000037, 0.000041] |
| Conservative generation cost (USD/item) | 275 | dense_top5_C1 | 0.000227 | n/a | [0.000215, 0.000240] |
| Conservative generation cost (USD/item) | 275 | M1_B512 | 0.000119 | n/a | [0.000118, 0.000121] |
| Conservative generation cost (USD/item) | 275 | M2_B512 | 0.000117 | n/a | [0.000115, 0.000119] |

### Human-reviewed only (n=150)

| metric | n | arm | estimate | Wilson 95% CI | bootstrap 95% CI |
|---|---:|---|---:|---|---|
| Judge-validated accuracy | 150 | C0 | 0.3200 | [0.2506, 0.3983] | [0.2467, 0.3933] |
| Judge-validated accuracy | 150 | dense_top5_C1 | 0.7933 | [0.7216, 0.8504] | [0.7267, 0.8533] |
| Judge-validated accuracy | 150 | M1_B512 | 0.8200 | [0.7508, 0.8732] | [0.7533, 0.8800] |
| Judge-validated accuracy | 150 | M2_B512 | 0.7267 | [0.6504, 0.7917] | [0.6533, 0.7933] |
| Exact-match accuracy | 150 | C0 | 0.0467 | [0.0228, 0.0932] | [0.0133, 0.0800] |
| Exact-match accuracy | 150 | dense_top5_C1 | 0.4600 | [0.3822, 0.5398] | [0.3800, 0.5400] |
| Exact-match accuracy | 150 | M1_B512 | 0.5000 | [0.4210, 0.5790] | [0.4200, 0.5800] |
| Exact-match accuracy | 150 | M2_B512 | 0.4467 | [0.3694, 0.5266] | [0.3667, 0.5267] |
| Answer-evidence recall | 99 | C0 | 0.0000 | [0.0000, 0.0374] | [0.0000, 0.0000] |
| Answer-evidence recall | 99 | dense_top5_C1 | 0.8990 | [0.8240, 0.9442] | [0.8384, 0.9495] |
| Answer-evidence recall | 99 | M1_B512 | 0.8990 | [0.8240, 0.9442] | [0.8384, 0.9495] |
| Answer-evidence recall | 99 | M2_B512 | 0.8081 | [0.7196, 0.8735] | [0.7273, 0.8788] |
| Abstention rate: answerable | 99 | C0 | 0.0101 | [0.0018, 0.0550] | [0.0000, 0.0303] |
| Abstention rate: answerable | 99 | dense_top5_C1 | 0.1010 | [0.0558, 0.1760] | [0.0505, 0.1616] |
| Abstention rate: answerable | 99 | M1_B512 | 0.1010 | [0.0558, 0.1760] | [0.0505, 0.1616] |
| Abstention rate: answerable | 99 | M2_B512 | 0.1919 | [0.1265, 0.2804] | [0.1212, 0.2727] |
| Abstention rate: unanswerable all | 51 | C0 | 0.0392 | [0.0108, 0.1322] | [0.0000, 0.0980] |
| Abstention rate: unanswerable all | 51 | dense_top5_C1 | 0.6667 | [0.5297, 0.7803] | [0.5294, 0.7843] |
| Abstention rate: unanswerable all | 51 | M1_B512 | 0.7647 | [0.6324, 0.8600] | [0.6471, 0.8824] |
| Abstention rate: unanswerable all | 51 | M2_B512 | 0.6471 | [0.5099, 0.7637] | [0.5098, 0.7843] |
| Abstention rate: removed-evidence | 36 | C0 | 0.0000 | [0.0000, 0.0964] | [0.0000, 0.0000] |
| Abstention rate: removed-evidence | 36 | dense_top5_C1 | 0.5556 | [0.3958, 0.7046] | [0.3889, 0.7222] |
| Abstention rate: removed-evidence | 36 | M1_B512 | 0.6667 | [0.5033, 0.7979] | [0.5000, 0.8056] |
| Abstention rate: removed-evidence | 36 | M2_B512 | 0.5000 | [0.3447, 0.6553] | [0.3333, 0.6667] |
| Abstention rate: hand-written unanswerable | 15 | C0 | 0.1333 | [0.0374, 0.3788] | [0.0000, 0.3333] |
| Abstention rate: hand-written unanswerable | 15 | dense_top5_C1 | 0.9333 | [0.7018, 0.9881] | [0.8000, 1.0000] |
| Abstention rate: hand-written unanswerable | 15 | M1_B512 | 1.0000 | [0.7961, 1.0000] | [1.0000, 1.0000] |
| Abstention rate: hand-written unanswerable | 15 | M2_B512 | 1.0000 | [0.7961, 1.0000] | [1.0000, 1.0000] |
| Avg prompt tokens | 150 | C0 | 51.01 | n/a | [50.23, 51.84] |
| Avg prompt tokens | 150 | dense_top5_C1 | 838.97 | n/a | [793.47, 887.64] |
| Avg prompt tokens | 150 | M1_B512 | 426.47 | n/a | [423.33, 429.71] |
| Avg prompt tokens | 150 | M2_B512 | 426.77 | n/a | [423.57, 430.05] |
| Avg output tokens | 150 | C0 | 16.55 | n/a | [14.71, 18.44] |
| Avg output tokens | 150 | dense_top5_C1 | 8.41 | n/a | [7.37, 9.64] |
| Avg output tokens | 150 | M1_B512 | 7.93 | n/a | [6.98, 9.07] |
| Avg output tokens | 150 | M2_B512 | 7.94 | n/a | [7.01, 9.05] |
| Conservative generation cost (USD/item) | 150 | C0 | 0.000038 | n/a | [0.000035, 0.000040] |
| Conservative generation cost (USD/item) | 150 | dense_top5_C1 | 0.000222 | n/a | [0.000211, 0.000234] |
| Conservative generation cost (USD/item) | 150 | M1_B512 | 0.000119 | n/a | [0.000117, 0.000120] |
| Conservative generation cost (USD/item) | 150 | M2_B512 | 0.000119 | n/a | [0.000117, 0.000120] |

## Paired item-cluster bootstrap comparisons

### All 275 (n=275)

| metric | comparison | delta | bootstrap 95% CI | significant |
|---|---|---:|---|---|
| Judge-validated accuracy | C0_minus_dense_top5_C1 | -0.3891 | [-0.4618, -0.3164] | YES |
| Judge-validated accuracy | C0_minus_M1_B512 | -0.4073 | [-0.4764, -0.3382] | YES |
| Judge-validated accuracy | C0_minus_M2_B512 | -0.3345 | [-0.4073, -0.2618] | YES |
| Judge-validated accuracy | dense_top5_C1_minus_M1_B512 | -0.0182 | [-0.0473, 0.0109] | NOT |
| Judge-validated accuracy | dense_top5_C1_minus_M2_B512 | 0.0545 | [0.0109, 0.0982] | YES |
| Judge-validated accuracy | M1_B512_minus_M2_B512 | 0.0727 | [0.0291, 0.1200] | YES |
| Exact-match accuracy | C0_minus_dense_top5_C1 | -0.3382 | [-0.3964, -0.2799] | YES |
| Exact-match accuracy | C0_minus_M1_B512 | -0.3745 | [-0.4327, -0.3164] | YES |
| Exact-match accuracy | C0_minus_M2_B512 | -0.3455 | [-0.4036, -0.2873] | YES |
| Exact-match accuracy | dense_top5_C1_minus_M1_B512 | -0.0364 | [-0.0655, -0.0073] | YES |
| Exact-match accuracy | dense_top5_C1_minus_M2_B512 | -0.0073 | [-0.0509, 0.0328] | NOT |
| Exact-match accuracy | M1_B512_minus_M2_B512 | 0.0291 | [-0.0145, 0.0691] | NOT |
| Answer-evidence recall | C0_minus_dense_top5_C1 | -0.8839 | [-0.9241, -0.8393] | YES |
| Answer-evidence recall | C0_minus_M1_B512 | -0.8616 | [-0.9062, -0.8170] | YES |
| Answer-evidence recall | C0_minus_M2_B512 | -0.8125 | [-0.8616, -0.7589] | YES |
| Answer-evidence recall | dense_top5_C1_minus_M1_B512 | 0.0223 | [0.0045, 0.0446] | YES |
| Answer-evidence recall | dense_top5_C1_minus_M2_B512 | 0.0714 | [0.0268, 0.1161] | YES |
| Answer-evidence recall | M1_B512_minus_M2_B512 | 0.0491 | [0.0045, 0.0982] | YES |
| Abstention rate: answerable | C0_minus_dense_top5_C1 | -0.1384 | [-0.1875, -0.0938] | YES |
| Abstention rate: answerable | C0_minus_M1_B512 | -0.1429 | [-0.1920, -0.0982] | YES |
| Abstention rate: answerable | C0_minus_M2_B512 | -0.1920 | [-0.2455, -0.1384] | YES |
| Abstention rate: answerable | dense_top5_C1_minus_M1_B512 | -0.0045 | [-0.0312, 0.0223] | NOT |
| Abstention rate: answerable | dense_top5_C1_minus_M2_B512 | -0.0536 | [-0.0982, -0.0089] | YES |
| Abstention rate: answerable | M1_B512_minus_M2_B512 | -0.0491 | [-0.0982, 0.0000] | NOT |
| Abstention rate: unanswerable all | C0_minus_dense_top5_C1 | -0.6275 | [-0.7647, -0.4902] | YES |
| Abstention rate: unanswerable all | C0_minus_M1_B512 | -0.7255 | [-0.8431, -0.6078] | YES |
| Abstention rate: unanswerable all | C0_minus_M2_B512 | -0.6078 | [-0.7451, -0.4706] | YES |
| Abstention rate: unanswerable all | dense_top5_C1_minus_M1_B512 | -0.0980 | [-0.1765, -0.0196] | YES |
| Abstention rate: unanswerable all | dense_top5_C1_minus_M2_B512 | 0.0196 | [-0.0784, 0.1176] | NOT |
| Abstention rate: unanswerable all | M1_B512_minus_M2_B512 | 0.1176 | [0.0196, 0.2353] | YES |
| Abstention rate: removed-evidence | C0_minus_dense_top5_C1 | -0.5556 | [-0.7222, -0.3889] | YES |
| Abstention rate: removed-evidence | C0_minus_M1_B512 | -0.6667 | [-0.8056, -0.5000] | YES |
| Abstention rate: removed-evidence | C0_minus_M2_B512 | -0.5000 | [-0.6667, -0.3333] | YES |
| Abstention rate: removed-evidence | dense_top5_C1_minus_M1_B512 | -0.1111 | [-0.2222, -0.0278] | YES |
| Abstention rate: removed-evidence | dense_top5_C1_minus_M2_B512 | 0.0556 | [-0.0833, 0.1944] | NOT |
| Abstention rate: removed-evidence | M1_B512_minus_M2_B512 | 0.1667 | [0.0278, 0.3056] | YES |
| Abstention rate: hand-written unanswerable | C0_minus_dense_top5_C1 | -0.8000 | [-1.0000, -0.4667] | YES |
| Abstention rate: hand-written unanswerable | C0_minus_M1_B512 | -0.8667 | [-1.0000, -0.6667] | YES |
| Abstention rate: hand-written unanswerable | C0_minus_M2_B512 | -0.8667 | [-1.0000, -0.6667] | YES |
| Abstention rate: hand-written unanswerable | dense_top5_C1_minus_M1_B512 | -0.0667 | [-0.2000, 0.0000] | NOT |
| Abstention rate: hand-written unanswerable | dense_top5_C1_minus_M2_B512 | -0.0667 | [-0.2000, 0.0000] | NOT |
| Abstention rate: hand-written unanswerable | M1_B512_minus_M2_B512 | 0.0000 | [0.0000, 0.0000] | NOT |
| Avg prompt tokens | C0_minus_dense_top5_C1 | -804.7164 | [-856.8686, -756.8399] | YES |
| Avg prompt tokens | C0_minus_M1_B512 | -376.3964 | [-378.9455, -373.7054] | YES |
| Avg prompt tokens | C0_minus_M2_B512 | -375.6691 | [-378.5165, -372.7018] | YES |
| Avg prompt tokens | dense_top5_C1_minus_M1_B512 | 428.3200 | [380.4069, 480.2513] | YES |
| Avg prompt tokens | dense_top5_C1_minus_M2_B512 | 429.0473 | [381.3763, 480.8332] | YES |
| Avg prompt tokens | M1_B512_minus_M2_B512 | 0.7273 | [-1.1419, 2.5383] | NOT |
| Avg output tokens | C0_minus_dense_top5_C1 | 8.7600 | [7.3381, 10.2583] | YES |
| Avg output tokens | C0_minus_M1_B512 | 9.2473 | [7.7855, 10.7856] | YES |
| Avg output tokens | C0_minus_M2_B512 | 9.4691 | [8.0945, 10.9345] | YES |
| Avg output tokens | dense_top5_C1_minus_M1_B512 | 0.4873 | [0.0255, 1.0000] | YES |
| Avg output tokens | dense_top5_C1_minus_M2_B512 | 0.7091 | [0.1382, 1.3564] | YES |
| Avg output tokens | M1_B512_minus_M2_B512 | 0.2218 | [-0.2365, 0.7164] | NOT |
| Conservative generation cost (USD/item) | C0_minus_dense_top5_C1 | -0.000188 | [-0.000201, -0.000176] | YES |
| Conservative generation cost (USD/item) | C0_minus_M1_B512 | -0.000080 | [-0.000082, -0.000078] | YES |
| Conservative generation cost (USD/item) | C0_minus_M2_B512 | -0.000079 | [-0.000081, -0.000076] | YES |
| Conservative generation cost (USD/item) | dense_top5_C1_minus_M1_B512 | 0.000108 | [0.000096, 0.000121] | YES |
| Conservative generation cost (USD/item) | dense_top5_C1_minus_M2_B512 | 0.000109 | [0.000097, 0.000123] | YES |
| Conservative generation cost (USD/item) | M1_B512_minus_M2_B512 | 0.000002 | [0.000000, 0.000003] | YES |

### Human-reviewed only (n=150)

| metric | comparison | delta | bootstrap 95% CI | significant |
|---|---|---:|---|---|
| Judge-validated accuracy | C0_minus_dense_top5_C1 | -0.4733 | [-0.5667, -0.3733] | YES |
| Judge-validated accuracy | C0_minus_M1_B512 | -0.5000 | [-0.5933, -0.4067] | YES |
| Judge-validated accuracy | C0_minus_M2_B512 | -0.4067 | [-0.5000, -0.3067] | YES |
| Judge-validated accuracy | dense_top5_C1_minus_M1_B512 | -0.0267 | [-0.0667, 0.0067] | NOT |
| Judge-validated accuracy | dense_top5_C1_minus_M2_B512 | 0.0667 | [0.0133, 0.1267] | YES |
| Judge-validated accuracy | M1_B512_minus_M2_B512 | 0.0933 | [0.0400, 0.1533] | YES |
| Exact-match accuracy | C0_minus_dense_top5_C1 | -0.4133 | [-0.5000, -0.3333] | YES |
| Exact-match accuracy | C0_minus_M1_B512 | -0.4533 | [-0.5333, -0.3667] | YES |
| Exact-match accuracy | C0_minus_M2_B512 | -0.4000 | [-0.4800, -0.3200] | YES |
| Exact-match accuracy | dense_top5_C1_minus_M1_B512 | -0.0400 | [-0.0800, -0.0067] | YES |
| Exact-match accuracy | dense_top5_C1_minus_M2_B512 | 0.0133 | [-0.0400, 0.0667] | NOT |
| Exact-match accuracy | M1_B512_minus_M2_B512 | 0.0533 | [0.0000, 0.1067] | NOT |
| Answer-evidence recall | C0_minus_dense_top5_C1 | -0.8990 | [-0.9495, -0.8384] | YES |
| Answer-evidence recall | C0_minus_M1_B512 | -0.8990 | [-0.9495, -0.8384] | YES |
| Answer-evidence recall | C0_minus_M2_B512 | -0.8081 | [-0.8788, -0.7273] | YES |
| Answer-evidence recall | dense_top5_C1_minus_M1_B512 | 0.0000 | [0.0000, 0.0000] | NOT |
| Answer-evidence recall | dense_top5_C1_minus_M2_B512 | 0.0909 | [0.0303, 0.1616] | YES |
| Answer-evidence recall | M1_B512_minus_M2_B512 | 0.0909 | [0.0303, 0.1616] | YES |
| Abstention rate: answerable | C0_minus_dense_top5_C1 | -0.0909 | [-0.1616, -0.0303] | YES |
| Abstention rate: answerable | C0_minus_M1_B512 | -0.0909 | [-0.1616, -0.0303] | YES |
| Abstention rate: answerable | C0_minus_M2_B512 | -0.1818 | [-0.2626, -0.1010] | YES |
| Abstention rate: answerable | dense_top5_C1_minus_M1_B512 | 0.0000 | [0.0000, 0.0000] | NOT |
| Abstention rate: answerable | dense_top5_C1_minus_M2_B512 | -0.0909 | [-0.1515, -0.0303] | YES |
| Abstention rate: answerable | M1_B512_minus_M2_B512 | -0.0909 | [-0.1515, -0.0303] | YES |
| Abstention rate: unanswerable all | C0_minus_dense_top5_C1 | -0.6275 | [-0.7647, -0.4902] | YES |
| Abstention rate: unanswerable all | C0_minus_M1_B512 | -0.7255 | [-0.8431, -0.6078] | YES |
| Abstention rate: unanswerable all | C0_minus_M2_B512 | -0.6078 | [-0.7451, -0.4706] | YES |
| Abstention rate: unanswerable all | dense_top5_C1_minus_M1_B512 | -0.0980 | [-0.1765, -0.0196] | YES |
| Abstention rate: unanswerable all | dense_top5_C1_minus_M2_B512 | 0.0196 | [-0.0784, 0.1176] | NOT |
| Abstention rate: unanswerable all | M1_B512_minus_M2_B512 | 0.1176 | [0.0196, 0.2353] | YES |
| Abstention rate: removed-evidence | C0_minus_dense_top5_C1 | -0.5556 | [-0.7222, -0.3889] | YES |
| Abstention rate: removed-evidence | C0_minus_M1_B512 | -0.6667 | [-0.8056, -0.5000] | YES |
| Abstention rate: removed-evidence | C0_minus_M2_B512 | -0.5000 | [-0.6667, -0.3333] | YES |
| Abstention rate: removed-evidence | dense_top5_C1_minus_M1_B512 | -0.1111 | [-0.2222, -0.0278] | YES |
| Abstention rate: removed-evidence | dense_top5_C1_minus_M2_B512 | 0.0556 | [-0.0833, 0.1944] | NOT |
| Abstention rate: removed-evidence | M1_B512_minus_M2_B512 | 0.1667 | [0.0278, 0.3056] | YES |
| Abstention rate: hand-written unanswerable | C0_minus_dense_top5_C1 | -0.8000 | [-1.0000, -0.4667] | YES |
| Abstention rate: hand-written unanswerable | C0_minus_M1_B512 | -0.8667 | [-1.0000, -0.6667] | YES |
| Abstention rate: hand-written unanswerable | C0_minus_M2_B512 | -0.8667 | [-1.0000, -0.6667] | YES |
| Abstention rate: hand-written unanswerable | dense_top5_C1_minus_M1_B512 | -0.0667 | [-0.2000, 0.0000] | NOT |
| Abstention rate: hand-written unanswerable | dense_top5_C1_minus_M2_B512 | -0.0667 | [-0.2000, 0.0000] | NOT |
| Abstention rate: hand-written unanswerable | M1_B512_minus_M2_B512 | 0.0000 | [0.0000, 0.0000] | NOT |
| Avg prompt tokens | C0_minus_dense_top5_C1 | -787.9533 | [-836.5943, -742.4662] | YES |
| Avg prompt tokens | C0_minus_M1_B512 | -375.4600 | [-378.3933, -372.5467] | YES |
| Avg prompt tokens | C0_minus_M2_B512 | -375.7600 | [-378.8400, -372.7398] | YES |
| Avg prompt tokens | dense_top5_C1_minus_M1_B512 | 412.4933 | [366.9927, 460.9670] | YES |
| Avg prompt tokens | dense_top5_C1_minus_M2_B512 | 412.1933 | [366.8817, 460.7472] | YES |
| Avg prompt tokens | M1_B512_minus_M2_B512 | -0.3000 | [-2.8535, 2.1933] | NOT |
| Avg output tokens | C0_minus_dense_top5_C1 | 8.1400 | [6.3267, 9.9867] | YES |
| Avg output tokens | C0_minus_M1_B512 | 8.6200 | [6.8067, 10.4800] | YES |
| Avg output tokens | C0_minus_M2_B512 | 8.6067 | [6.8733, 10.4000] | YES |
| Avg output tokens | dense_top5_C1_minus_M1_B512 | 0.4800 | [0.1667, 0.8600] | YES |
| Avg output tokens | dense_top5_C1_minus_M2_B512 | 0.4667 | [-0.1933, 1.2067] | NOT |
| Avg output tokens | M1_B512_minus_M2_B512 | -0.0133 | [-0.6200, 0.5867] | NOT |
| Conservative generation cost (USD/item) | C0_minus_dense_top5_C1 | -0.000185 | [-0.000197, -0.000173] | YES |
| Conservative generation cost (USD/item) | C0_minus_M1_B512 | -0.000081 | [-0.000084, -0.000078] | YES |
| Conservative generation cost (USD/item) | C0_minus_M2_B512 | -0.000081 | [-0.000084, -0.000078] | YES |
| Conservative generation cost (USD/item) | dense_top5_C1_minus_M1_B512 | 0.000104 | [0.000092, 0.000116] | YES |
| Conservative generation cost (USD/item) | dense_top5_C1_minus_M2_B512 | 0.000104 | [0.000092, 0.000116] | YES |
| Conservative generation cost (USD/item) | M1_B512_minus_M2_B512 | -0.000000 | [-0.000001, 0.000001] | NOT |

## Data checks

- expected_keys: `1100`
- generation_rows: `1100`
- judge_rows: `1100`
- generation_unique_keys: `1100`
- judge_unique_keys: `1100`
- generation_missing: `0`
- generation_extra: `0`
- judge_missing: `0`
- judge_extra: `0`
- generation_judge_key_mismatch: `0`
- judge_parse_ok: `1100`
- judge_prompt_hash_ok: `1100`
- stage0_nonactive_archived_rows: `67`
