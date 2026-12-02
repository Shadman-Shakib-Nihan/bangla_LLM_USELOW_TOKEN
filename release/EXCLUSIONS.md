# Release exclusions

The release package is an overlay on the frozen working tree. It contains the
release documentation, rebuild orchestration, expected hashes, and offline tests.
It deliberately does not copy all working files into `release/`.

## Not redistributed

| Path or pattern | Reason | Release treatment |
| --- | --- | --- |
| `.env`, `.env.*`, any credential file | May contain API keys or local secrets. | Never include. The rebuild removes `GEMINI_API_KEY` and `GOOGLE_API_KEY` from child processes. |
| `.venv/`, `bangla-rag/.venv/` | Machine-specific virtual environment; large and non-portable. | Recreate from `bangla-rag/requirements.txt`. |
| `papers/` | Third-party PDFs with unclear redistribution terms. | Excluded by `.gitignore`. |
| `bangla-rag/data/raw/`, `data/processed/`, `data/cache/`, `data/embeddings/`, `data/tiktoken/` | Raw corpora, derived caches, embeddings, and tokenizer artifacts; large and license-sensitive. | Rebuild or obtain from upstream where permitted. |
| `*.sqlite`, `*.sqlite3`, `*.db` | Cache databases, including protected model and judge caches. | Not copied into the release. Required only for the strict 20-path hash gate. |
| `*.zip`, `*.tar`, `*.tar.gz`, `*.tgz` | Source archives and downloaded bundles. | Obtain from upstream. |
| Model weight files (`*.bin`, `*.safetensors`, `*.pt`, `*.pth`, `*.gguf`, `*.onnx`) | Large third-party artifacts with separate terms. | Download separately where permitted. |
| `__pycache__/`, `*.pyc`, `.DS_Store` | Local build and operating-system noise. | Excluded from clean rebuild copies and release commits. |
| `bangla-rag/results/human_review/` working sheets | Internal reviewer notes and second-reader annotations. | Not copied into `release/`; inspect for sensitive notes before any redistribution. |
| `results/final_analysis/_build/`, `Bangla_RAG_Complete_Paper_Reference.pdf` | Locally rendered report artifacts; PDF generation depends on local Chrome. | Rebuild with `build_complete_paper_pdf.py` if needed; not part of the deterministic table/figure gate. |
| `.git/` | Version-control internals. | Excluded from clean rebuild copies. |

## Included by reference, not copied

These frozen inputs remain in the repository or working tree and are required for
reproduction. They are not bundled into `release/`:

- `bangla-rag/data/custom_final_v3.csv`
- `bangla-rag/data/splits_v3b/`
- `results/final_run/stage0_generations.jsonl`
- `results/final_run/stage1_generations.jsonl`
- `results/final_run/stage0_judgments.jsonl`
- `results/final_run/stage1_judgments.jsonl`
- `results/judge_validation/model_judge_v1/joined_rows.csv`
- `results/judge_validation/model_judge_v1/judge_v3_tune.jsonl`
- `results/judge_validation/model_judge_v1/judge_v3_report.jsonl`
- `results/final_analysis/followup4/labeling_sheet.csv`
- `results/final_analysis/followup5/descriptive_counts.md`

## Protected caches

The strict hash gate covers 20 paths, including:

- `bangla-rag/results/phase5_v3/cache.sqlite`
- `results/judge_validation/model_judge_v1/judge_cache.sqlite`

These caches are not redistributed. Without them, the rebuild script fails on the
hash gate by design. This release is therefore an overlay for the frozen working
tree, not a standalone data bundle. A future standalone bundle would need a
separate license review and a cache-subset decision.

## Third-party material

- MIRACL and TyDi QA source passages are upstream Wikipedia-derived material.
- FLORES-200 is used in the tokenizer phase and is distributed upstream under
  CC BY-SA 4.0.
- Model outputs from Gemini are subject to the provider's terms.
- PDFs under `papers/` are not redistributed.

Verify all upstream terms before publishing a dataset bundle, model-output dump,
or packaged archive. Do not relicense third-party content as project-owned.
