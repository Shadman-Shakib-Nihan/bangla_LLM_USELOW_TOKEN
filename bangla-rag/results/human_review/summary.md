# Human review sheets

- Seed: `20261112`
- Removal review context: `C2_top5` (M1, 256 o200k; hidden threshold cosine >= `0.88`)
- Answer terms in contexts and passages are marked with `⟦...⟧` to avoid collision with existing `[[...]]` wiki links.
- `audit_status_new` is the overall new-rule item status across configs; `context_sent` is the final `C2_top5` context.
- `my_decision` and `my_notes` are present but empty in every review sheet; they are omitted from the second-reader sample.

## Counts

| File | Rows | Notes |
|---|---:|---|
| `removal_review.csv` | 94 | leaked 12, ambiguous 52, clean sample 30 |
| `removal_review_clean_remainder.csv` | 36 | remaining clean rows |
| `answerable_review.csv` | 150 | seeded sample from 317 accepted answerable items |
| `handwritten_unanswerable_review.csv` | 39 | all naturally_unanswerable items |
| `second_reader_sample.csv` | 50 | {'answerable_review.csv': 23, 'handwritten_unanswerable_review.csv': 6, 'removal_review.csv': 14, 'removal_review_clean_remainder.csv': 7} |

## Totals

- Audited removed_evidence items: 130
- Removal rows across both removal files: 130
- Accepted answerable items available: 317
- Hand-written unanswerable items: 39
