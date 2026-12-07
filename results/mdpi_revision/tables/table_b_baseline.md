# RawTrunc_B512 baseline versus budget-matched compression

224 answerable test items; RawTrunc_B512 is strict UTF-8-safe truncation of dense top-5 at 512 o200k tokens

| Arm | n | Strict accuracy | Lenient accuracy | Abstention | Mean context tokens | Mean prompt tokens |
|---|---|---|---|---|---|---|
| M1_B512 | 224 | 80.8% [75.1, 85.4] (n=224) | 83.9% [78.6, 88.2] (n=224) | 14.7% [10.7, 20.0] (n=224) | 509.90 | 428.16 |
| M2_B512 | 224 | 74.6% [68.5, 79.8] (n=224) | 77.7% [71.8, 82.6] (n=224) | 19.6% [15.0, 25.3] (n=224) | 503.88 | 426.73 |
| RawTrunc_B512 | 224 | 80.4% [74.7, 85.0] (n=224) | 83.5% [78.1, 87.8] (n=224) | 15.2% [11.1, 20.5] (n=224) | 496.50 | 418.42 |
