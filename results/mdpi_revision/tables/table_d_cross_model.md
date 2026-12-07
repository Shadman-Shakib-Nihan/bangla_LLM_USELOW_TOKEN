# Cross-model comparison: Gemini versus Qwen generator on the same 100-item subset

exp3_gemini_subset and exp3_groq_subset; 82 answerable and 18 unanswerable items; frozen Gemini-3.5-flash-lite judge

| Generator | Arm | n | Strict accuracy | Lenient accuracy | Abstention | Mean prompt tokens |
|---|---|---|---|---|---|---|
| gemini-3.1-flash-lite | C0 | 82 | 48.8% [38.3, 59.4] (n=82) | 53.7% [42.9, 64.0] (n=82) | 0.0% [0.0, 4.5] (n=82) | 51.67 |
| gemini-3.1-flash-lite | dense_top5_C1 | 82 | 81.7% [72.0, 88.6] (n=82) | 84.1% [74.7, 90.5] (n=82) | 13.4% [7.7, 22.4] (n=82) | 833.22 |
| gemini-3.1-flash-lite | M1_B512 | 82 | 78.0% [67.9, 85.6] (n=82) | 81.7% [72.0, 88.6] (n=82) | 17.1% [10.5, 26.6] (n=82) | 427.94 |
| gemini-3.1-flash-lite | M2_B512 | 82 | 73.2% [62.7, 81.6] (n=82) | 75.6% [65.3, 83.6] (n=82) | 20.7% [13.4, 30.7] (n=82) | 423.80 |
| qwen/qwen3.8-27b | C0 | 82 | 12.2% [6.8, 21.0] (n=82) | 14.6% [8.6, 23.9] (n=82) | 70.7% [60.1, 79.5] (n=82) | 76.33 |
| qwen/qwen3.8-27b | dense_top5_C1 | 82 | 79.3% [69.3, 86.6] (n=82) | 81.7% [72.0, 88.6] (n=82) | 17.1% [10.5, 26.6] (n=82) | 1530.67 |
| qwen/qwen3.8-27b | M1_B512 | 82 | 76.8% [66.6, 84.6] (n=82) | 78.0% [67.9, 85.6] (n=82) | 19.5% [12.4, 29.4] (n=82) | 775.82 |
| qwen/qwen3.8-27b | M2_B512 | 82 | 68.3% [57.6, 77.4] (n=82) | 68.3% [57.6, 77.4] (n=82) | 26.8% [18.4, 37.3] (n=82) | 774.23 |
