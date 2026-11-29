# Fix / gold_typo row decision

## Audit scope

- Offline, read-only membership audit of the three `fix` rows in `bangla-rag/results/final_build/pending_fix.csv` and the one `gold_typo` item recorded by the model-judge validation artifacts.
- No frozen dataset, split, manifest, generated output, judgment, or protected hash was modified.
- Membership was checked against:
  - `bangla-rag/data/splits_v3b/test.json` (275 test items)
  - `bangla-rag/data/splits_v3b/dev.json`
  - `bangla-rag/data/splits/dev.json` (legacy dev)
  - `bangla-rag/results/human_review/answerable_review.csv` (150 review rows)
  - `bangla-rag/data/custom_final_v3.csv`

## `fix` rows

- `A:634496#4:190`
  - Review note: `rewrite the question naturally`
  - Flags: `passage_shorter_than_800`
  - Current gold: `ব্যাপকভিত্তিক এবং সমন্বিত যৌন শিক্ষা`
  - In `splits_v3b/test.json`: **no**
  - In `splits_v3b/dev.json`: **no**
  - In legacy `splits/dev.json`: **yes**
  - In `answerable_review.csv`: **yes**
  - In `custom_final_v3.csv`: **no**

- `cd_0130`
  - Review note: `make the answer more complete`
  - Flags: `has_alt_gold;passage_shorter_than_800`
  - Current gold: `রেপোশে রাউন্ডে`
  - Alternative gold IDs: `126303#1;138406#1;138533#1;138533#3;138537#3`
  - In `splits_v3b/test.json`: **no**
  - In `splits_v3b/dev.json`: **no**
  - In legacy `splits/dev.json`: **yes**
  - In `answerable_review.csv`: **yes**
  - In `custom_final_v3.csv`: **no**

- `A:282592#1:31`
  - Review note: `there will be multiple answer`
  - Flags: `passage_shorter_than_800`
  - Current gold: `সিঙ্গাপুরে`
  - In `splits_v3b/test.json`: **no**
  - In `splits_v3b/dev.json`: **no**
  - In legacy `splits/dev.json`: **yes**
  - In `answerable_review.csv`: **yes**
  - In `custom_final_v3.csv`: **no**

## `gold_typo` row

- `cd_0058`
  - Tag source: `results/judge_validation/model_judge_v1/prepare.py:49`, `GOLD_TYPO_ITEM = "cd_0058"`
  - `validation_and_split.md:11`: `Gold-typo item cd_0058: 3 rows tagged gold_typo`
  - `final_report.md:63`: `gold_typo tagged items: ['cd_0058']`
  - Tagged human note: `NO CONTEXT; সঠিক অর্থ`
  - Separate rationale note: none
  - In `splits_v3b/test.json`: **no**
  - In `splits_v3b/dev.json`: **yes**
  - In `answerable_review.csv`: **yes**
  - In `custom_final_v3.csv`: **yes**, with `review_status=human_reviewed`

## Decision

- Do not patch, drop, or replace any row in the frozen dataset or frozen split.
- The three `fix` items are legacy-dev / review-sheet rows and are absent from both `custom_final_v3.csv` and the 275-item test split.
- `cd_0058` is a dev-only item and is absent from the 275-item test split.
- **0 of 275 test items are affected.**
- Main Stage 3 tables therefore retain `N = 275` test items: `224 answerable`, `51 unanswerable`.
- Main Stage 3 human-reviewed tables retain `N = 150` test items: `99 answerable`, `51 unanswerable`.
- Sensitivity Table (b) reports `0 affected test items`.

## Verification

- Protected-hash check command: `bangla-rag/.venv/bin/python -c "import sys; sys.path.insert(0, 'results/final_run'); import run_stage3_stage4 as rs; print('20/20 OK' if rs.verify_hashes() == 20 else 'HASH_COUNT_MISMATCH')"`
- Result for this audit: `20/20 OK`.
- `verify_hashes()` covers 18 manifest paths plus two protected cache DBs.
