# Data card: Bangla/English token-efficient RAG

Version: frozen final analysis, 2026-12-02

Dataset file: `bangla-rag/data/custom_final_v3.csv`

Dataset SHA-256:
`1849ac09a775d155e68d57dfa24820ef89a270c8dfe566205a49d2045a07c083`

Split manifest:
`bangla-rag/data/splits_v3b/manifest.json`

## Summary

This is a Bengali question-answering dataset assembled for measuring the
accuracy, faithfulness, abstention, and token cost trade-offs of retrieval-
augmented generation. Questions and answers are in Bengali. Evidence passages
are Bengali text derived from public retrieval corpora. The frozen dataset has
418 rows: 311 answerable, 35 naturally unanswerable, and 72 removal-based
unanswerable items.

The final evaluation uses a frozen 275-item test split. The split has 224
answerable items, 15 hand-written naturally unanswerable items, and 36
removal-based unanswerable items. Of the 275 test items, 150 are marked
`human_reviewed` and 125 are `unreviewed_population`.

## Provenance

| Source file | Rows | Role |
| --- | ---: | --- |
| `batch2_answerable_review.csv` | 191 | Batch 2 answerable questions |
| `custom_drafts_v2.csv` | 120 | Batch 1 curated drafts |
| `batch2_removed_evidence_review.csv` | 72 | Batch 2 removal-based unanswerable items |
| `custom_drafts_unanswerable.csv` | 19 | Hand-written unanswerable items |
| `batch2_unanswerable_review.csv` | 16 | Batch 2 hand-written unanswerable items |

Batch 2 was generated from Bengali source passages in the MIRACL corpus and TyDi
QA GoldP Bengali. Those upstream corpora are Wikipedia-derived. Batch 1 is the
earlier curated draft set. Questions, answers, and review notes were produced or
checked during the project's human-review workflow. The source passages remain
subject to the upstream terms described in `LICENSE_DECISION.md`.

The repository README also documents FLORES-200, MIRACL, and TyDi QA as project
sources. FLORES-200 is used in the tokenizer-fertility phase, not as the final
QA test set.

## Splits

Split seed: `20261112`.

| Split | Rows | Answerable | Naturally unanswerable | Removal-based unanswerable |
| --- | ---: | ---: | ---: | ---: |
| `pilot` | 20 | 12 | 8 | 0 |
| `dev` | 123 | 75 | 12 | 36 |
| `test` | 275 | 224 | 15 | 36 |

The pilot split is unchanged from the earlier frozen pilot. Removal-based items
are test-only. Connected-component grouping over shared passage identifiers was
used to prevent related items from crossing splits. In the final test split all
connected clusters are singletons.

## Fields

Key fields in `custom_final_v3.csv`:

| Field | Meaning |
| --- | --- |
| `source_record_id` | Stable item identifier used by the frozen split. |
| `source_file` | Upstream review file that supplied the row. |
| `batch` | Batch 1 or Batch 2. |
| `category` | `answerable`, `naturally_unanswerable`, or `removed_evidence`. |
| `question_type` | `what`, `when`, `who`, `how_many`, `where`, or `why_how`. |
| `question` | Bengali question. |
| `answer` | Bengali reference answer; empty for some unanswerable items. |
| `passage_id` | Evidence passage identifier. |
| `passage_role` | Gold evidence, removed-gold reference, retrieved context, or source hint. |
| `passage_text` | Bengali evidence passage. |
| `removed_evidence_ids` | Identifiers removed to construct removal-based unanswerable items. |
| `review_status` | `human_reviewed` or `unreviewed_population`. |
| `my_notes` | Internal review notes. |

## Annotation and quality control

- Human review sheets and decisions are under `bangla-rag/results/human_review/`.
- Independent review artifacts are under
  `bangla-rag/results/independent_final_review/`.
- A second-reader sample exists in `bangla-rag/results/human_review/`.
- A 60-row human-vs-judge audit is frozen in `results/final_run/stage4_*` and
  summarized in `results/final_analysis/audit_agreement.json`.
- A 64-row follow-up label sheet with human `human_supported` and
  `human_correct` labels is frozen under `results/final_analysis/followup4/`.
- The label counts are 60 `yes`, 2 `partly`, and 2 `no` for `human_supported`;
  32 `yes`, 20 `partly`, and 12 `no` for `human_correct`.
- Removal-based leakage was audited. The stronger audit flagged 1 leaked and 34
  ambiguous items among 72 removal-based items; no frozen data was changed.
  Analysis reports a sensitivity table that excludes 18 stronger-rule
  leakage-flagged test items.
- Three answerable fix rows and one gold-typo row were checked. None entered the
  frozen 275-item test split.

Judge agreement is imperfect. The strict judge metric and deterministic
exact-containment metric are reported separately. No judge output was corrected
for the main analysis.

## Intended use

Suitable for:

- Research on Bengali retrieval-augmented generation.
- Token-budget, compression, and context-cost studies.
- Evaluation-methodology work on judge validation, abstention, and leakage.
- Reproducibility studies using cached model calls.

Not suitable for:

- High-stakes factual, medical, legal, or financial decisions.
- Claims about all Bengali varieties, dialects, or domains.
- Ranking a single best system without accounting for wide confidence intervals.
- Treating judge labels as ground truth.
- Redistributing upstream passages without checking source licenses.

## Limitations

- The test split has 275 items, including only 51 unanswerable items.
- The human-reviewed subset in the test split is 150 items.
- Most items are single-turn, factoid-style questions.
- The dataset is not a representative sample of all Bengali text or speakers.
- Some test items are `unreviewed_population` rows from the frozen population.
- The generation and judge results cover one generation model and one judge
  model at temperature 0.0.
- The 60-row judge audit and the 64-row follow-up labels are small.
- The 64-row follow-up is descriptive; it does not support new significance
  claims.
- The 1390-item Phase 4 reproduction is a deterministic compression check, not a
  new generation run.
- Removal-based unanswerable items remain difficult; leakage audits show
  ambiguity even when human review marked items as keep.
- Token and cost fields are conservative estimates from recorded usage, not
  billing records.
- No best arm is selected. The release preserves trade-off-oriented results.

## Privacy and sensitive content

The dataset contains public-figure names and public factual content drawn from
Wikipedia-derived corpora. No private user data, credentials, or API keys are
included. Human review notes should be inspected before public redistribution
because they were written as internal working notes.

## Licensing

Project source code is licensed under the MIT License. Project-created datasets,
splits, drafted questions, human annotations, and evaluation artifacts under
`data/`, `results/`, and `release/` are licensed under CC BY-SA 4.0.

Upstream material retains its original terms: Bangla Wikipedia (CC BY-SA
3.0/4.0), TyDi QA (Apache-2.0), MIRACL (Apache-2.0), and FLORES-200 (CC BY-SA
4.0). See [../LICENSE](../LICENSE), [../DATA_LICENSE.md](../DATA_LICENSE.md), and
[`LICENSE_DECISION.md`](LICENSE_DECISION.md).

## Maintenance

The final analysis is frozen. Do not mutate the frozen dataset, split, prompts,
judge outputs, label sheets, or caches in place. Corrections should be issued as
a new version with a new manifest, new hashes, and a change note. The protected
hash gate must remain at 20 paths unless an explicit versioned migration is
recorded.

## Citation

No publication citation is assigned. Use the repository URL and the dataset
SHA-256 when referencing this release:

```text
Bangla/English token-efficient RAG, frozen final analysis, 2026-12-02.
Dataset SHA-256: 1849ac09a775d155e68d57dfa24820ef89a270c8dfe566205a49d2045a07c083
https://github.com/Shadman-Shakib-Nihan/bangla_LLM_USELOW_TOKEN
```
