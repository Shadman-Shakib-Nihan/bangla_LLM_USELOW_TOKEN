# External held-out accuracy run: plan (no API calls made)

The held-out run is a separate external set of human-written TyDi QA Bangla questions. It is never pooled with the 224 test items.

## Sample
500 of the 1,390 held-out questions: `random.Random(20261110).sample(sorted(question_ids), 500)`, then sorted. The IDs are in `sample_500_ids.json`.

In this sample, the first gold string starts at offset 0–499 for 374 items and at 500 or later for 83 items. For 43 items it is not in the top 10. Evidence recall in the sample is 431 for dense top-5, 374 for M1 and 422 for M3.

## 1. Inventory
| What | Status |
|---|---|
| Questions and gold answers (1,390) | Present: `tydi_train_questions.jsonl` via `heldout_items()`. Exactly one non-empty gold answer per item. |
| Top-10 and top-100 dense rankings | Present: `phase3_final_rankings_top100.jsonl` (Dense e5-small, tydi_train) |
| Dense top-5 and M1 B512 contexts | Not saved as text. They rebuild deterministically from the rankings with the unchanged functions; o200k token counts and recall flags matched the stored records for all 1,390 earlier. |
| M3 B512 contexts | Present for all 1,390 (baseline context cache). Recomputing 8 sample items gave 8/8 exact matches. |
| Evidence recall (dense, M1, M2, M3, M4) | Present (phase 4 per-query records, baseline cache, position-test items.csv) |
| Gold format for the frozen judge | A single string in GOLD_ANSWER (`template.format(gold_answer=...)`). The held-out item's only gold answer is used as is. |
| Missing | Generations, judge labels and OpenRouter provider facts for the Gemini models |

## 2. M3 on this Mac
No reranking run is needed, because the contexts are cached. If a re-check is wanted, it runs on CPU with 2 threads at about 11 s per item (5.1–17.9 s over 8 items), which is about 95 minutes for 500 items. The model loads in 7 s, and peak memory is about 1.5 GB.

## 3. Provider check
Not done, because it needs OpenRouter metadata requests:
- `GET /api/v1/models`
- `GET /api/v1/models/{slug}/endpoints` for both Gemini models
- `GET /api/v1/credits`

These cost nothing but are API calls, so they wait for approval.

Known from the main study's direct Google API settings:
| Role | Model | Temperature | Seed | Max output tokens | Thinking |
|---|---|---|---|---|---|
| Generator | gemini-3.1-flash-lite | 0 | 20261110 | 512 | budget 0; 0 thinking tokens recorded |
| Frozen judge | gemini-3.5-flash-lite | 0 | 20261112 | 256 | budget null; 0 thinking tokens recorded |

The frozen judge also uses a response schema.

Google list prices from the saved configs:
| Model | Input ($/M) | Output ($/M) |
|---|---|---|
| gemini-3.1-flash-lite | 0.25 | 1.50 |
| gemini-3.5-flash-lite | 0.30 | 2.50 |

On the Google side, thinking tokens are billed as output.

## 4. Bridge check (design)
Use 30 answerable test items (seed 20261110), 10 per arm (dense top-5, M1, M3), with the saved contexts.

| Step | Calls | What it measures |
|---|---|---|
| (a) Regenerate on OpenRouter | 30 | Exact-match rate of the answer text with the saved Google answers |
| (b) Frozen judge on OpenRouter, on the saved answers | 30 | Label agreement with the saved labels (judge drift alone) |
| (c) Frozen judge on OpenRouter, on the new answers | 30 | Label agreement end to end |

Proceed only if strict labels agree on at least 28 of 30 in both (b) and (c). That threshold is to be decided.

Estimated cost at Google list prices: about $0.04, or $0.06 with the 1.5x margin.

## 5. Projection (Google list prices; gpt-oss at the observed OpenRouter cost)
Held-out dense top-5 contexts average 1.04 times the test size in o200k tokens (1,123 vs 1,082 on the sample).

Per call:
| Arm | Generation | Frozen judge | Second judge |
|---|---|---|---|
| Dense top-5 | about 870 in / 9 out, $0.00023 | about 1,360 in / 62 out, $0.00056 | $0.00074 |
| M1 | about 430 in / 8 out, $0.00012 | about 900 in / 62 out, $0.00043 | $0.00053 |
| M3 | about 430 in / 8 out, $0.00012 | about 900 in / 62 out, $0.00043 | $0.00052 |

Totals:
| Option | Calls | Estimate | With 1.5x margin |
|---|---|---|---|
| 500 × 3 arms | 4,500 (1,500 per role) | $1.84 | $2.75 |
| 1,390 × 3 arms | 12,510 | $5.10 | $7.65 |

The balance is unknown because `/credits` was not called. The last known key cap is $2. Suggested caps include the bridge check: $3.50 for the 500-item option and $9 for all 1,390.

## 6. Analysis plan
- **Strict accuracy per arm:** Wilson intervals.
- **Paired contrasts:** M1 − dense top-5 and M3 − M1, using an item-level bootstrap (10,000 resamples, seed 20261110), with intervals only and no tests unless the family is fixed in advance.
- **Evidence recall:** on the same 500 items.
- **Accuracy by gold-offset bin:** 0–499 (n = 374) vs 500+ (n = 83), top-10 list definition. Items without gold in the top 10 (n = 43) are reported separately.
- **Accuracy given recall:** strict accuracy when the gold string is present vs absent, per arm.
- **Agreement:** frozen vs gpt-oss-120b labels on the external set.
- **Reporting:** a separate external set throughout.

## 7. Gold answers and judging
The judge receives QUESTION, GOLD_ANSWER (the TyDi minimal span), CONTEXT (as sent) and MODEL_ANSWER, using the frozen prompt.

Risks:
- **Span boundaries:** TyDi spans are extractive and sometimes carry inflections or typos (for example "পোরবন্দরের হিন্দু মোধ পরিবারে", "আইডেন্টফিাইড"). The judge may mark a correct paraphrase "partly", so lenient accuracy should be shown too.
- **Single-character golds:** 13 of 1,390 items (2 in the sample), all digits apart from one Greek letter. The judge can still compare a count, but string-match recall is unreliable for them.
- **Short golds:** 35 sample items have golds of 3 characters or fewer, and 63 are numeric-only. These are reported as a sensitivity subset.
- **Answerability:** there are no empty golds and no yes/no items. All held-out items are answerable, so abstention means a wrong abstention.

---
# Update after approval (2026-12-21)

## Provider check (provider_check/metadata.json)
| Role | Slug | Version | Endpoint used | Price in/out per M | Thinking billed |
|---|---|---|---|---|---|
| Generator | google/gemini-3.1-flash-lite | 20260507 | Google AI Studio (standard) | $0.25 / $1.50 | Yes, as output ($1.50/M) |
| Frozen judge | google/gemini-3.5-flash-lite | 20260721 | Google AI Studio (standard) | $0.30 / $2.50 | Yes, as output ($2.50/M) |

Both endpoints list temperature, seed, max_tokens, response_format and structured outputs. Routing uses `order: ["google-ai-studio"]`, `allow_fallbacks: false` and `require_parameters: true`. The flex and priority tiers were not used.

Balance before the bridge check was $4.145, and after it about $4.11.

## Bridge check (bridge/summary.json): PASS
- **Generation:** 30/30 answers identical to the saved Google API text, all finishing with "stop", and 0 reasoning tokens.
- **Frozen judge on saved answers:** strict agreement 29/30, four-way agreement 29/30, and 0 parse failures.
- **Frozen judge on new answers:** strict agreement 29/30, four-way agreement 29/30, and 0 parse failures.
- **The one disagreement:** the same M3 item (A:678335#4:6) in both judge steps, saved "yes", new "partly".
- **Calls and cost:** 90 calls, $0.0325, all served by Google AI Studio. Billed cost equals the listed standard price exactly (ratio 1.000).

## Revised stages (projection.json)
| Stage | Items × arms | Calls | Estimate | 1.5x (stop line) |
|---|---|---|---|---|
| 1 | 500 × C0, dense top-5, M1, M3 | 6,000 | $2.17 | $3.26 |
| 2 (optional, exploratory) | 140 other late items × dense top-5, M1, M3 | 1,260 | $0.51 | $0.77 |
| 2 with C0 | 140 × 4 arms | 1,680 | $0.61 | $0.91 |

The analysis adds:
- accuracy by position bin (0–499, 500+, not in the top 10) for every arm including C0;
- accuracy when the evidence is present versus absent;
- strict and lenient accuracy;
- a subset with gold answers of 3 characters or fewer;
- agreement between the frozen judge and gpt-oss-120b.

Stage 2 is never pooled with the 500-item headline.

Stop rules: spend above 1.5x the stage estimate, any 402, or parse failures above 2%.
