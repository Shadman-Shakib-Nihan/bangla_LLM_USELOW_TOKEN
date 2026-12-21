# Phase C: gold-position permutation test (recall only)

## Design

We used 205 answerable test items whose gold string occurs in the natural top 10. Each item has one target passage: its highest-ranked gold-bearing passage. In the 52 multi-gold items, the other gold-bearing passages were removed, gaps closed, and clean passages from ranks 11–100 appended in retrieval order. Distractors retain their original relative order. No items were dropped.

For each item, the target passage was removed and inserted at ranks **1, 2, 3, 5, 7, and 10**. These sparse positions sample the start, early ranks, middle, and tail of the ten-passage list. Ranks 4, 6, 8, and 9 were not computed. RawTrunc and dense top-5 are N/A at ranks 7 and 10.

The **Shuffle** control applies M1 with five random passage orders to each target-rank context, using seed 20261110. Its pooled result averages the 5 shuffles over all six target ranks within each item, then bootstraps items. It is one pooled result, not a per-rank column.

Evidence recall is exact normalized gold-string presence in the context. Permuted contexts are artificial. M2 and M3 score passages individually, so their target-rank curves are near-flat by construction; variation can come from score ties, packing order, and the budget cut. Dense top-5 and full top-10 are by-construction references. All intervals are 95% percentile item-level bootstrap intervals with 10,000 resamples and seed 20261110.

## Natural-order rebuild gate

The saved M2 context hashes matched their stored hashes for **205/205** items; M3 hashes matched for **205/205**. Recomputed recall from the saved contexts matched saved Phase B flags for **205/205** M2 items and **205/205** M3 items. Per-item evidence is in `rebuild_gate.json`. The on-disk frozen contexts and Phase B flags were available, so this gate validates those artifacts without a fresh model rerun.

Natural-rank M1 reproduced saved contexts for **153/153** single-gold items. Replaced items: **52**; dropped items: **0**.

## Recall by target rank

Percent recall (95% CI); Shuffle is pooled separately below.

| group | n | M1 | RawTrunc | DenseTop5 | M2 | M3 | FullTop10 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 205 | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) | 87.8 (82.9–92.2) | 95.1 (92.2–98.0) | 100.0 (100.0–100.0) |
| 2 | 205 | 90.2 (85.9–94.1) | 90.2 (86.3–94.1) | 100.0 (100.0–100.0) | 87.8 (83.4–92.2) | 95.1 (92.2–98.0) | 100.0 (100.0–100.0) |
| 3 | 205 | 59.0 (52.2–65.9) | 59.0 (52.2–65.9) | 100.0 (100.0–100.0) | 87.8 (82.9–92.2) | 95.1 (92.2–98.0) | 100.0 (100.0–100.0) |
| 5 | 205 | 15.6 (10.7–20.5) | 15.6 (10.7–21.0) | 100.0 (100.0–100.0) | 87.8 (82.9–92.2) | 95.1 (91.7–98.0) | 100.0 (100.0–100.0) |
| 7 | 205 | 5.9 (2.9–9.3) | N/A | N/A | 87.8 (83.4–92.2) | 95.1 (92.2–98.0) | 100.0 (100.0–100.0) |
| 10 | 205 | 2.0 (0.5–3.9) | N/A | N/A | 87.8 (82.9–92.2) | 95.1 (92.2–98.0) | 100.0 (100.0–100.0) |

**Pooled Shuffle:** 29.6 (27.4–32.0); n=205 items.

## Recall by natural gold-offset bin

Offset is o200k tokens in the normalized natural top-10 concatenation before the first normalized gold match, passages joined by a blank line. All arms are averaged over ranks 1, 2, 3, and 5. Dense and full top-10 are by-construction references.

| group | n | M1 | RawTrunc | DenseTop5 | M2 | M3 | FullTop10 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-99 | 155 | 66.9 (63.5–70.3) | 66.9 (63.5–70.3) | 100.0 (100.0–100.0) | 89.0 (83.9–93.5) | 99.4 (98.1–100.0) | 100.0 (100.0–100.0) |
| 100-249 | 29 | 62.9 (54.3–71.6) | 62.9 (54.3–71.6) | 100.0 (100.0–100.0) | 93.1 (82.8–100.0) | 86.2 (72.4–96.6) | 100.0 (100.0–100.0) |
| 250-499 | 8 | 78.1 (68.8–87.5) | 78.1 (68.8–87.5) | 100.0 (100.0–100.0) | 75.0 (37.5–100.0) | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) |
| 500+ | 13 | 57.7 (48.1–67.3) | 57.7 (48.1–67.3) | 100.0 (100.0–100.0) | 69.2 (46.2–92.3) | 61.5 (30.8–84.6) | 100.0 (100.0–100.0) |

## Robustness by replacement status

Clean items have one natural gold-bearing passage (n=153). Replaced items have multiple natural gold-bearing passages, with the extras removed and replaced (n=52).

### Clean items

| group | n | M1 | RawTrunc | M2 | M3 |
|---:|---:|---:|---:|---:|---:|
| clean:1 | 153 | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) | 88.2 (83.0–92.8) | 94.8 (90.8–98.0) |
| clean:2 | 153 | 92.2 (87.6–96.1) | 92.2 (87.6–96.1) | 88.2 (83.0–92.8) | 94.8 (90.8–98.0) |
| clean:3 | 153 | 59.5 (51.6–67.3) | 59.5 (51.6–67.3) | 88.2 (83.0–92.8) | 94.8 (90.8–98.0) |
| clean:5 | 153 | 16.3 (10.5–22.2) | 16.3 (10.5–22.2) | 88.2 (83.0–92.8) | 94.8 (90.8–98.0) |
| clean:7 | 153 | 6.5 (2.6–10.5) | N/A | 88.2 (83.0–92.8) | 94.8 (90.8–98.0) |
| clean:10 | 153 | 2.6 (0.7–5.2) | N/A | 88.2 (83.0–92.8) | 94.8 (90.8–98.0) |

### Replaced items

| group | n | M1 | RawTrunc | M2 | M3 |
|---:|---:|---:|---:|---:|---:|
| replaced:1 | 52 | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) | 86.5 (76.9–94.2) | 96.2 (90.4–100.0) |
| replaced:2 | 52 | 84.6 (75.0–94.2) | 84.6 (75.0–94.2) | 86.5 (76.9–94.2) | 96.2 (90.4–100.0) |
| replaced:3 | 52 | 57.7 (44.2–71.2) | 57.7 (44.2–71.2) | 86.5 (76.9–94.2) | 96.2 (90.4–100.0) |
| replaced:5 | 52 | 13.5 (5.8–23.1) | 13.5 (5.8–23.1) | 86.5 (76.9–94.2) | 96.2 (90.4–100.0) |
| replaced:7 | 52 | 3.8 (0.0–9.6) | N/A | 86.5 (76.9–94.2) | 96.2 (90.4–100.0) |
| replaced:10 | 52 | 0.0 (0.0–0.0) | N/A | 86.5 (76.9–96.2) | 96.2 (90.4–100.0) |

## Paired differences

Differences are percentage points; paired item outcomes stay together during resampling.

| paired contrast | n | difference (pp) | 95% item-bootstrap CI |
|---|---:|---:|---:|
| M1_r1_minus_r3 | 205 | 41.0 | 34.1–47.8 |
| M1_r1_minus_r5 | 205 | 84.4 | 79.5–89.3 |
| M3_minus_M1_r1 | 205 | -4.9 | -7.8–-2.0 |
| M3_minus_M1_r3 | 205 | 36.1 | 29.3–42.9 |
| M3_minus_M1_r5 | 205 | 79.5 | 74.1–84.9 |
| M3_minus_M1_r10 | 205 | 93.2 | 89.8–96.6 |

Detailed item and aggregate values are in `phase_c_recall.csv`; the recall curve is `phase_c_recall.svg`.
