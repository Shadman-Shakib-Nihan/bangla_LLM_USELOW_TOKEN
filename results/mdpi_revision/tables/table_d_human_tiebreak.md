# Human audit of hard judge cases

The 40-row audit contains 9 true judge disagreements and 31 judge agreements under the frozen checkpoint labels. Human labels are compared with the frozen Gemini judge and the independent gpt-oss-120b judge. Agreement uses a 95% Wilson interval; kappa uses a 10,000-resample bootstrap 95% CI.

| Scope | n | Human vs Gemini: agreement [Wilson] / kappa [CI] | Human vs gpt-oss-120b: agreement [Wilson] / kappa [CI] |
|---|---:|---:|---:|
| Overall | 40 | 0.8000 [0.6524, 0.8950] / 0.6787 [0.5122, 0.8431] | 0.8500 [0.7093, 0.9294] / 0.7590 [0.5985, 0.9127] |
| gemini-3.1-flash-lite | 8 | 0.2500 [0.0715, 0.5907] / -0.2632 [-0.4737, 0.0000] | 0.5000 [0.2152, 0.7848] / 0.3333 [0.0000, 0.7714] |
| qwen/qwen3.8-27b | 32 | 0.9375 [0.7985, 0.9827] / 0.8653 [0.6905, 1.0000] | 0.9375 [0.7985, 0.9827] / 0.8650 [0.6905, 1.0000] |
| Judge-disagreement subset | 9 | 0.2222 [0.0632, 0.5474] / -0.2353 [-0.4464, 0.0000] | 0.4444 [0.1888, 0.7333] / 0.2857 [0.0000, 0.6471] |
| Disagreement: gemini-3.1-flash-lite | 8 | 0.2500 [0.0715, 0.5907] / -0.2632 [-0.4737, 0.0000] | 0.5000 [0.2152, 0.7848] / 0.3333 [0.0000, 0.7714] |
| Disagreement: qwen/qwen3.8-27b | 1 | 0.0000 [0.0000, 0.7935] / 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.7935] / 0.0000 [0.0000, 0.0000] |
| Judge-agreement subset | 31 | 0.9677 [0.8381, 0.9943] / 0.9260 [0.7675, 1.0000] | 0.9677 [0.8381, 0.9943] / 0.9260 [0.7675, 1.0000] |
| Agreement: gemini-3.1-flash-lite | 0 | 0.0000 [0.0000, 0.0000] / 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] / 0.0000 [0.0000, 0.0000] |
| Agreement: qwen/qwen3.8-27b | 31 | 0.9677 [0.8381, 0.9943] / 0.9260 [0.7675, 1.0000] | 0.9677 [0.8381, 0.9943] / 0.9260 [0.7675, 1.0000] |
