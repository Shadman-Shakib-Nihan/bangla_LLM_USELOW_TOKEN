# Translated versus naturally occurring Bangla subset

exp3_gemini_subset; 48 translated and 34 natural answerable items; frozen Gemini-3.5-flash-lite judge

| Subset | Arm | n | Strict accuracy | Lenient accuracy | Abstention | Mean prompt tokens |
|---|---|---|---|---|---|---|
| translated | C0 | 48 | 47.9% [34.5, 61.7] (n=48) | 50.0% [36.4, 63.6] (n=48) | 0.0% [0.0, 7.4] (n=48) | 49.46 |
| translated | dense_top5_C1 | 48 | 81.2% [68.1, 89.8] (n=48) | 85.4% [72.8, 92.8] (n=48) | 12.5% [5.9, 24.7] (n=48) | 924.33 |
| translated | M1_B512 | 48 | 75.0% [61.2, 85.1] (n=48) | 81.2% [68.1, 89.8] (n=48) | 18.8% [10.2, 31.9] (n=48) | 430.52 |
| translated | M2_B512 | 48 | 75.0% [61.2, 85.1] (n=48) | 75.0% [61.2, 85.1] (n=48) | 20.8% [11.7, 34.3] (n=48) | 424.77 |
| natural | C0 | 34 | 50.0% [34.1, 65.9] (n=34) | 58.8% [42.2, 73.6] (n=34) | 0.0% [0.0, 10.2] (n=34) | 54.79 |
| natural | dense_top5_C1 | 34 | 82.4% [66.5, 91.7] (n=34) | 82.4% [66.5, 91.7] (n=34) | 14.7% [6.4, 30.1] (n=34) | 704.59 |
| natural | M1_B512 | 34 | 82.4% [66.5, 91.7] (n=34) | 82.4% [66.5, 91.7] (n=34) | 14.7% [6.4, 30.1] (n=34) | 424.29 |
| natural | M2_B512 | 34 | 70.6% [53.8, 83.2] (n=34) | 76.5% [60.0, 87.6] (n=34) | 20.6% [10.3, 36.8] (n=34) | 422.44 |
