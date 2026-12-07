# Table D: second-judge agreement and bias

Agreement uses a 95% Wilson score interval; Cohen's kappa uses a 10,000-resample paired bootstrap 95% CI. IPW restores population weights after hard-row oversampling.

| generator family | n | agreement [Wilson CI] / kappa [bootstrap CI] | IPW agreement |
|---|---:|---:|---:|
| Gemini answers | 100 | 0.9100 [0.8377, 0.9519] / 0.8708 [0.7857, 0.9426] | 0.9712 |
| Qwen answers | 100 | 0.9900 [0.9455, 0.9982] / 0.9835 [0.9490, 1.0000] | 0.9972 |

## Strict accuracy by arm

| generator family | arm | n | Gemini judge | second judge |
|---|---|---:|---:|---:|
| Gemini answers | C0 | 25 | 0.0000 | 0.0000 |
| Gemini answers | dense_top5_C1 | 25 | 0.5200 | 0.5600 |
| Gemini answers | M1_B512 | 25 | 0.5200 | 0.5200 |
| Gemini answers | M2_B512 | 25 | 0.4400 | 0.4400 |
| Qwen answers | C0 | 25 | 0.0400 | 0.0400 |
| Qwen answers | dense_top5_C1 | 25 | 0.6000 | 0.6000 |
| Qwen answers | M1_B512 | 25 | 0.6000 | 0.6000 |
| Qwen answers | M2_B512 | 25 | 0.4400 | 0.4400 |

## Arm rankings

- Gemini answers invariant: False
- Qwen answers invariant: True

## Notes

- Each second-judge row is paired with the original Gemini-3.5-flash-lite judgment for the same generator, item, arm, and exact answer text.
- Gemini answers are resolved from the frozen final_run stage0/stage1 answer and judgment files; Qwen answers are resolved from the revision checkpoint.
- Agreement uses a 95% Wilson score interval; Cohen's kappa uses a 10,000-resample bootstrap 95% CI.
- IPW restores population weights after hard-row oversampling using the frozen sample manifest.
- This table supersedes the earlier table that keyed original judgments only by item and arm and therefore compared some Qwen answers with Gemini answers.
