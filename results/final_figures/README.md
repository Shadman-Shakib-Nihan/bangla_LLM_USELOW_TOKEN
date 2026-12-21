# Final figures and LaTeX tables for the manuscript

Everything here is produced by `scripts/make_final.py`. The script reads saved result files only; no number is typed by hand and no API calls are made. It writes only to this folder.

```
MPLCONFIGDIR=<scratch dir> bangla-rag/.venv/bin/python results/final_figures/scripts/make_final.py
```

**Style:** the settings of `experiments/mdpi_revision/plot_style.py`, which the revision figures use: Arial, MDPI print sizes and Okabe–Ito colours. They are copied into the script rather than imported.

**Grayscale and colour-blind readers:** every series also differs by marker, line style or hatching.

**Formats:** each figure is a vector PDF (fonts embedded as TrueType) plus a 300 dpi PNG.

**Tables:** `booktabs` rules inside a plain `tabular`, numbers to one decimal, 95% intervals in brackets. Each `.tex` file names its source on its first line and has a caption draft in its closing comments. No LaTeX engine is installed on this machine, so the tables have not been compiled.

## Figures (`figures/`)

| File | Content | Numbers come from |
|---|---|---|
| `figA_permutation_recall.pdf/.png` | Evidence recall (%) at B = 512 against target rank (1, 2, 3, 5, 7, 10) for M1, RawTrunc (ranks 1–5 only), M2 and M3, with 95% item-bootstrap bands. Dense top-5 (ranks 1–5) and full top-10 are dashed reference lines at 100%, labelled "by construction". n = 205 test items. | `results/position_test/phase_c/phase_c_recall.csv`, aggregate rows with `group = rank` |
| `figB_heldout_accuracy_by_position.pdf/.png` | Strict accuracy (%) for C0, dense top-5, M1 and M3 on the 500 random held-out questions, in two panels: gold string at token 0–499 (n = 374) and 500+ (n = 83). Filled markers: frozen judge with 95% Wilson intervals. Small hollow markers: gpt-oss-120b judge. | **Frozen judge:** `results/heldout_accuracy/stage1/analysis.json` (`by_position_bin`). **gpt-oss-120b:** computed per item from `results/heldout_accuracy/stage1/oss.jsonl`, with bins from `results/position_test/phase_b/items.csv` and the item list in `results/heldout_accuracy/sample_500_ids.json` (see note 1). |
| `figC_late_answer_outcomes.pdf/.png` | Late-answer set (n = 223): stacked bars of yes / partly / no / abstention for C0, dense top-5, M1 and M3, frozen judge. Labels are counts. | `results/heldout_accuracy/analysis_late.json`, `LATE223.outcomes_all` (see note 2) |
| `figD_position_dist.pdf/.png` + `figD_position_dist_caption.tex` | Answer position, test split (n = 224) vs held-out (n = 1,390). (a) Share of items by rank of the first gold passage (1, 2, 3, 4–5, 6–10, not in top 10). (b) Share of items by o200k token offset in the top-10 list (0–99, 100–249, 250–499, 500+, not in top 10), with a dotted line at the 512-token budget, drawn at the 500 bin edge. Counts are on the bars. The caption file has a draft caption and `\label{fig:position_dist}`; it also states how many items start at tokens 500–511, which the script computes. | `results/position_test/phase_b/items.csv`: columns `split`, `rank_bin`, `offset_bin`, `offset_top10` |

## Tables (`tables/`)

| File | Content | Numbers come from |
|---|---|---|
| `table1_heldout_accuracy.tex` | Accuracy (%) on the 500 random held-out questions, both judges, strict and lenient, with 95% Wilson intervals. | `results/heldout_accuracy/analysis_late.json`: `R500.accuracy_frozen`, `R500.accuracy_gpt_oss` (checked against `stage1/analysis.json`) |
| `table2_late_answer_set.tex` | Late-answer set (n = 223, exploratory). Accuracy for both judges, strict and lenient, plus the four paired differences (M1 − dense top-5, M3 − M1, M1 − C0, dense top-5 − C0) in percentage points, with 95% item-bootstrap intervals. | `results/heldout_accuracy/analysis_late.json`: `LATE223.accuracy_frozen`, `LATE223.accuracy_gpt_oss`, `LATE223.contrasts` |
| `table3_permutation_recall.tex` | Permutation recall (%) by target rank. (a) All 205 items: M1, RawTrunc, M2, M3. (b) Clean (n = 153) vs replaced (n = 52) items: M1, M2, M3. "---" means RawTrunc reads only the top 5. | `results/position_test/phase_c/phase_c_recall.csv`, aggregate rows with `group = rank` and `group = robustness` |
| `table4_latency.tex` | Latency per stage on 100 answerable test items: median and p95 (ms), retrieval plus stage per method, peak resident memory (MB) and mean context tokens counted with the **o200k_base** tokenizer (tiktoken). Measured on an Apple M2 laptop with 8 GB, on AC power. | `results/latency/summary.json`: `per_run.ac_run3` (the AC run) and `tokens_and_cost.arms.*.answerable_224.context_o200k_mean`. Method details are in `results/latency/README.md`. |

## Notes
1. **gpt-oss judge by position bin (Figure B).** `stage1/analysis.json` saves the bins for the frozen judge only. The script therefore computes both judges per item, using the bin rule of `analyze_stage1.py` (0–499 = offset bins 0–99, 100–249 and 250–499; 500+ = offset bin 500+) and the same Wilson interval. It checks that its frozen-judge numbers equal the saved ones (k, n, % and interval for every arm and bin) and stops if they differ.
2. **Abstention in Figure C** is the sum of answers that returned the abstention sentinel and the few answers the judge labelled "abstained" without the sentinel: C0 has 1 + 2, the other arms 0. The script checks that the four segments add up to 223 for every arm. Abstention counts as wrong, because every held-out question is answerable.
3. **The 500 random questions and the 223 late-answer questions are separate external sets.** They are never pooled with the 224 answerable test items. The late-answer set was selected on answer position, so it is exploratory.
4. **C0 depends on the judge** (Tables 1 and 2): report both judges.
5. **M2/M3 natural-order contexts** in the permutation test were verified against saved artifacts, not by a fresh rebuild.
