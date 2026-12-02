# Bangla/English token-efficient RAG release

Release date: 2026-12-02

This folder is the release overlay for the frozen Stage 3/final-run analysis. It
does not replace or modify the frozen data, splits, prompts, judge outputs, label
sheets, or analysis results. The release package adds documentation, a
deterministic clean-copy rebuild, expected-output hashes, an offline test runner,
and explicit exclusion/licensing decisions.

The repository URL is <https://github.com/Shadman-Shakib-Nihan/bangla_LLM_USELOW_TOKEN>.

## What is frozen

- Test split: 275 items, seed `20261112`; 224 answerable, 15 hand-written
  unanswerable, and 36 removal-based unanswerable.
- Arms: `C0`, `dense_top5_C1`, `M1_B512`, `M2_B512`.
- Generation: `gemini-3.1-flash-lite`, temperature `0.0`.
- Judge: `gemini-3.5-flash-lite`, temperature `0.0`.
- Bootstrap: 10,000 passage-group resamples, seed `20261124`.
- Protected hash gate: 20 paths (18 manifest paths plus two protected cache
  databases).

The final run used free-tier calls and made no paid-tier calls. The cached-output
rebuild performs zero API calls.

## Package contents

| Path | Purpose |
| --- | --- |
| `DATACARD.md` | Dataset, provenance, intended use, limitations, and maintenance. |
| `EXCLUSIONS.md` | What is deliberately not redistributed and why. |
| `LICENSE_DECISION.md` | License options and the required decision checklist. |
| `rebuild_analysis.py` | Rebuilds all machine-generated Stage 3/follow-up tables and figures in a clean temporary copy, verifies protected hashes, and compares every output to the expected hashes. |
| `expected_output_hashes.json` | Frozen expected hashes for 70 reproducible outputs, 20 protected paths, 2 frozen human-label artifacts, and the 64-row label counts. |
| `reproduction_report.json` | Result of the last local clean-copy rebuild. |
| `run_offline_tests.sh` | Runs the full offline test suite plus the release contract tests. |
| `tests/test_release_package.py` | Checks protected hashes, expected hashes, release docs, exclusion policy, and frozen label artifacts. |

## Rebuild all tables and figures

Prerequisites:

- Python 3.12 environment created from `bangla-rag/requirements.txt`.
- Frozen workspace data under `bangla-rag/data/`.
- Protected cache databases at
  `bangla-rag/results/phase5_v3/cache.sqlite` and
  `results/judge_validation/model_judge_v1/judge_cache.sqlite`.
- No network access is required. The script removes `GEMINI_API_KEY` and
  `GOOGLE_API_KEY` from the child environment.

```bash
cd /path/to/bangla_LLM
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
bangla-rag/.venv/bin/python release/rebuild_analysis.py
```

The script:

1. Verifies the 20 protected hashes in the source workspace.
2. Creates a clean temporary copy outside the tracked tree, excluding `.git`,
   `.venv`, `papers`, `release`, caches of Python bytecode, and local secrets.
3. Verifies the 20 protected hashes again in the clean copy.
4. Runs Stage 3 analysis, follow-up 1, follow-up 2, follow-up 3, and follow-up 4
   in dependency order.
5. Verifies the 20 protected hashes after every stage that exposes the gate.
6. Compares all 70 reproducible outputs to `expected_output_hashes.json`.
7. Checks that the regenerated follow-up 4 label sheet is structurally identical
   with blank human-label cells, and that the 64 filled labels in the frozen
   source sheet are unchanged.
8. Verifies that the source workspace was not modified.
9. Writes `reproduction_report.json` and exits nonzero on any mismatch.

Expected local result:

```text
status: ok
api_calls_made: 0
protected hashes: 20 before source, 20 before clean, 20 after clean, 20 after source
reproduced outputs: 70
frozen human-label artifacts checked: 2
```

Observed wall time on the frozen workspace: about 6 minutes 40 seconds, dominated
by the 1,390-item Phase 4 reproduction in follow-up 4.

The two PDF figures differ only in their embedded Matplotlib creation timestamp.
The rebuild compares them after normalizing `/CreationDate` and `/ModDate`.
`stage3_analysis.json` contains a workspace listing under `outputs`; the rebuild
compares every field except that listing.

## Offline tests

```bash
bash release/run_offline_tests.sh
```

This runs the existing offline suite and the release contract tests. The test
suite makes no API calls. Current result: `309 passed, 1 skipped` in about
12 seconds.

## Protected hash check

```bash
bangla-rag/.venv/bin/python -c "import sys; sys.path.insert(0, 'results/final_run'); import run_stage3_stage4 as rs; print(rs.verify_hashes())"
```

Expected output: `20`.

If the protected caches are absent, this command fails by design. The caches are
not redistributed by this release; see `EXCLUSIONS.md`. The release is an overlay
on the frozen working tree, not a standalone data bundle.

## Reproducible outputs

The rebuild covers:

- Stage 3: `integrity.csv`, `per_arm_metrics.csv`, `paired_differences.csv`,
  `token_savings.csv`, both sensitivity tables, audit/error JSON, both figures in
  PNG and PDF, `error_analysis.md`, `integrity.json`, `stage3_analysis.md`, and
  `stage3_analysis.json`.
- Follow-up 1: per-arm, paired, token, leakage, error-rule, retrieval-miss,
  wrong-abstention, unanswerable, and faithfulness tables.
- Follow-up 2: removal-gold, interval revisions, abstention, judge-without-gold,
  multiplicity, M2 failure diagnosis, recall by source group, 512-token budget,
  cost, judge denominators, report, and integrity.
- Follow-up 3: Holm tests, parity files/checks, Phase 4 TyDi parity, judge
  sensitivity tables, the 3-row blank label sheet, report, and integrity.
- Follow-up 4: Holm tests, normalization audit, unsupported/supported agreement,
  Phase 4 reproduction, paired M1/M2 recall, label selection/key, the 64-row
  structural label sheet, report, and integrity.

Not regenerated by the rebuild:

- `fix_rows_decision.md` and `tests_report.json`: human-authored decision and
  test evidence.
- `Bangla_RAG_Complete_Paper_Reference.pdf` and `_build/`: rendered report
  artifacts produced by `build_complete_paper_pdf.py`; PDF rendering depends on
  local Chrome and is not part of the deterministic table/figure gate.
- `followup4/labeling_sheet.csv` human labels: the sheet is regenerated blank and
  checked structurally; the filled source sheet is frozen and hash-checked.
- `followup5/descriptive_counts.md`: a read-only descriptive appendix computed
  from the 64 human labels. It is frozen and hash-checked, not regenerated,
  because it contains human annotations rather than only cached model calls.

## License

- **Code**: [MIT License](../LICENSE).
- **Data, splits, drafted questions, human annotations, and evaluation
  artifacts** under `data/`, `results/`, and `release/`: [CC BY-SA 4.0](../DATA_LICENSE.md).

Upstream material retains its original license and attribution requirements,
including Bangla Wikipedia (CC BY-SA 3.0/4.0), TyDi QA (Apache-2.0), MIRACL
(Apache-2.0), and FLORES-200 (CC BY-SA 4.0). See
[DATA_LICENSE.md](../DATA_LICENSE.md) and
[LICENSE_DECISION.md](LICENSE_DECISION.md).
