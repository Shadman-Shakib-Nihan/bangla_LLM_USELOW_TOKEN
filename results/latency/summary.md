| Stage | Device | ac_run3 median / p95 (ms) | battery_run1 median / p95 (ms) | battery_run2 median / p95 (ms) | Peak RSS (MB) | Output = saved |
|---|---|---|---|---|---|---|
| retrieval | mps | 29.8 / 32.3 | 30.1 / 34.0 | 30.4 / 34.0 | 2042 | 100/100 |
| M1 | cpu (no model) | 1.4 / 2.5 | 1.4 / 2.5 | 1.4 / 2.5 | 439 | 100/100 |
| M2 | mps | 135.3 / 280.3 | 133.4 / 281.2 | 134.5 / 281.4 | 1646 | 100/100 |
| M3 | mps | 1470.5 / 3023.5 | 1461.1 / 3024.0 | 1453.0 / 3027.5 | 1117 | 100/100 |
| M4 | mps | 294.2 / 577.8 | 293.3 / 578.2 | 432.9 / 1226.5 | 2667 | 100/100 |

| Method | ac_run3 retrieval + stage, median / p95 (ms) | battery_run1 retrieval + stage, median / p95 (ms) | battery_run2 retrieval + stage, median / p95 (ms) |
|---|---|---|---|
| M1 | 31.0 / 34.6 | 31.6 / 35.8 | 31.9 / 35.4 |
| M2 | 163.0 / 309.8 | 165.3 / 314.9 | 164.9 / 308.8 |
| M3 | 1500.3 / 3054.2 | 1491.2 / 3058.1 | 1484.3 / 3057.9 |
| M4 | 324.2 / 606.4 | 325.0 / 609.2 | 461.9 / 1255.7 |

Median difference, battery_run1 vs ac_run3: retrieval +1.1%; M1 -0.7%; M2 -1.4%; M3 -0.6%; M4 -0.3%

Median difference, battery_run2 vs ac_run3: retrieval +2.1%; M1 -0.7%; M2 -0.6%; M3 -1.2%; M4 +47.1% (>10%)

Power source per stage (from power_log.txt): ac_run3: retrieval AC, M1 AC, M2 AC, M3 AC, M4 AC; battery_run1: retrieval AC, M1 AC, M2 AC, M3 AC, M4 AC; battery_run2: retrieval AC, M1 AC, M2 AC, M3 AC, M4 mixed (AC then battery)

| Arm | Context o200k tokens (mean, 224 answerable) | Generator input tokens (mean) | Input cost per query (US$) |
|---|---|---|---|
| Dense top-5 (no budget) | 1081.5 | 835.2 | 0.0002088 |
| M1 | 509.9 | 428.2 | 0.0001070 |
| M2 | 503.9 | 426.7 | 0.0001067 |
| M3 | 509.9 | 428.2 | 0.0001071 |
| M4 | 496.3 | 409.9 | 0.0001025 |
