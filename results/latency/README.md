# Latency benchmark (local pipeline stages, no API calls)

## What was measured
- **Items:** 100 answerable test items, drawn with `random.Random(20261110).sample(sorted answerable ids, 100)`. The IDs are in `sample_ids.json`. The first 5 items were also run as warm-ups, and those 5 timings were discarded.
- **Process per stage:** each stage ran in its own process (`scripts/bench.py <stage> <run>`), so peak resident memory (`ru_maxrss`) is per method. Each process loads its models once, before timing.
- **Stage functions:** the same ones the main experiments used.
  - **Retrieval:** E5 query embedding, FAISS flat search over all units, and max-over-units parent ranking (top 10 kept).
  - **M1:** rank-order concatenation of the top 10 passages, cut at 512 o200k tokens.
  - **M2:** sentence splitting of the top 10 passages, E5 scoring of every sentence, then selection up to 512 tokens.
  - **M3:** BGE cross-encoder rerank of the 10 passages, then the cut.
  - **M4:** LLMLingua-2 compression of the top 5 passages, then the cut.
- **Stage inputs:** each stage takes the saved, fingerprint-checked top-10 test rankings as input, so stage times exclude retrieval. Per-method totals add retrieval and stage times per item (the same items in the same order), then take the median and p95.
- **Output check:** every stage output was compared with the saved main-study context and matched for 100/100 items in every stage and every run.
- **Device:** MPS for E5, the BGE reranker and LLMLingua-2, as in the main test-split runs. M1 uses no model.
- **GPU timing:** `torch.mps.synchronize()` is called before the clock is read at the end of every timed item, so GPU work is counted.
- **Threads:** `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` were set to 1 before numpy and torch were imported, along with `torch.set_num_threads(1)` and `faiss.omp_set_num_threads(1)`. Each run recorded the settings it ended up with: environment {'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'VECLIB_MAXIMUM_THREADS': '1'}, torch 1 (interop 1), faiss 1, and the BLAS pools at [1].
- **Peak memory:** peak RSS covers memory held by the CPU process. Unified GPU memory allocated through MPS is reported separately as `mps_driver_allocated_mb` in `summary.json`.

## Machine and power
- **Machine:** Apple M2 (Mac14,7, 13-inch MacBook Pro, which has a fan), 8 GB. Each run was wrapped in `caffeinate -i`, with other apps closed by the user and Low Power Mode off.
- **Power:** `power_log.txt` records the power source every 5 seconds and before and after each stage.

| Run | Power source |
|---|---|
| `battery_run1` | AC for every stage. The adapter was connected 3 seconds before the run started, so the "battery" label in the file name is wrong. |
| `battery_run2` | AC for retrieval, M1, M2 and M3. **Mixed for M4**: mixed (AC then battery). |
| `ac_run3` | AC for every stage. This is the repeat on AC that the user requested, and it is the reference run. |

The file names keep the labels the runs were started with; the table above gives the actual power sources.

## Run-to-run check (medians against `ac_run3`)
- **`battery_run1`:** every stage is within 1.4%.
- **`battery_run2`:** retrieval, M1, M2 and M3 are within 2.1%, but **M4 is +47.1% (more than 10%)**. That is the stage that switched to battery, so its M4 timing is not used.

The tables are in `summary.md`.

## Files
- **Benchmark:** `scripts/bench.py` (one stage per process), `scripts/run_all.sh` (driver plus power logging).
- **Summary script:** `scripts/summarize.py`, run as `summarize.py ac_run3 battery_run1 battery_run2`.
- **Raw timings:** `raw/<run>_<stage>.json`, with per-item timings, thread settings and versions.
- **Summaries:** `summary.json`, `summary.md`.
- **Logs:** `power_log.txt`, `run_all.log`, `run_all_ac.log`.

## Context tokens and generator input cost
- **Context tokens:** taken from the o200k `context_tokens` saved with the main-study test contexts.
- **Generator input tokens:** the saved Gemini usage counts in the main-study generation records, averaged over the 224 answerable items.
- **Cost:** generator input tokens × $0.25 per million input tokens, the price saved in `bangla-rag/results/phase5_v3/config.json`.
- **Scope:** input cost only, with no output tokens. No API calls were made.
