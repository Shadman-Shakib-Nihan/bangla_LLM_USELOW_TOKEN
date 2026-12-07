"""Generate the 13 publication-grade MDPI figures from frozen local artifacts."""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath

sys.path.insert(0, str(Path(__file__).resolve().parent))

import finalize_revision as fr
import plot_style as ps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "mdpi_revision"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
SEED = 20261110
RESAMPLES = 10000
OUTCOME_ORDER = ["Correct (yes)", "Partial (partly)", "Incorrect (no)", "Abstained"]
OUTCOME_LABELS = {
    "yes": "Correct (yes)",
    "partly": "Partial (partly)",
    "no": "Incorrect (no)",
    "abstained": "Abstained",
}
OUTCOME_COLORS = {
    "yes": ps.PALETTE["M1"],
    "partly": ps.PALETTE["highlight"],
    "no": ps.PALETTE["RawTrunc_B512"],
    "abstained": ps.PALETTE["C0"],
}
SUBSET_ARMS = ["C0", "dense_top5_C1", "M1_B512", "M2_B512"]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def bootstrap_mean_ci(values: Iterable[float], *, offset: int = 0) -> list[float]:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(SEED + offset)
    means = np.empty(RESAMPLES, dtype=float)
    n = arr.size
    for i in range(RESAMPLES):
        means[i] = arr[rng.integers(0, n, n)].mean()
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def bootstrap_ratio_ci(
    numerator_rows: list[dict[str, Any]],
    denominator_rows: list[dict[str, Any]],
    *,
    offset: int = 0,
) -> list[float]:
    num = np.asarray([r["correct"] == "yes" for r in numerator_rows], dtype=float)
    den = np.asarray([r["correct"] == "yes" for r in denominator_rows], dtype=float)
    if not num.size or not den.size:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(SEED + offset)
    ratios = np.empty(RESAMPLES, dtype=float)
    for i in range(RESAMPLES):
        n = num[rng.integers(0, num.size, num.size)].mean()
        d = den[rng.integers(0, den.size, den.size)].mean()
        ratios[i] = n / d if d > 0 else np.nan
    return [
        float(np.nanpercentile(ratios, 2.5)),
        float(np.nanpercentile(ratios, 97.5)),
    ]


def wilson_pct(k: int, n: int) -> tuple[float, float]:
    low, high = fr.rate(k, n)["wilson95"]
    return 100.0 * low, 100.0 * high


def mean_ci_pct(values: Iterable[float], *, offset: int = 0) -> tuple[float, float]:
    low, high = bootstrap_mean_ci(values, offset=offset)
    return 100.0 * low, 100.0 * high


def records_for(
    records: list[dict[str, Any]],
    *,
    experiment: str | None = None,
    arm: str | None = None,
    category: str | None = None,
    generator: str | None = None,
) -> list[dict[str, Any]]:
    rows = records
    if experiment is not None:
        rows = [r for r in rows if r["experiment"] == experiment]
    if arm is not None:
        rows = [r for r in rows if r["arm"] == arm]
    if category is not None:
        rows = [r for r in rows if r["category"] == category]
    if generator is not None:
        rows = [r for r in rows if r["generator_model"] == generator]
    return rows


def correct_counts(rows: list[dict[str, Any]]) -> Counter[str]:
    return Counter(str(r["correct"]) for r in rows)


def paired_pairs(
    records: list[dict[str, Any]],
    *,
    experiment: str,
    arm: str,
    baseline: str,
    generator: str = fr.GEN_GEMINI,
) -> list[tuple[int, int]]:
    rows = [
        r
        for r in records
        if r["experiment"] == experiment
        and r["generator_model"] == generator
        and r["category"] == "answerable"
        and r["arm"] in {arm, baseline}
    ]
    by_key = {(r["item_id"], r["arm"]): int(r["correct"] == "yes") for r in rows}
    items = {r["item_id"] for r in rows}
    return [
        (by_key[(item, arm)], by_key[(item, baseline)])
        for item in sorted(items)
        if (item, arm) in by_key and (item, baseline) in by_key
    ]


def fig1_pipeline(data: dict[str, Any]) -> dict[str, Any]:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    def box(
        x: float,
        y: float,
        w: float,
        h: float,
        heading: str,
        body: str,
        color: str,
    ) -> FancyBboxPatch:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.03,rounding_size=0.06",
            linewidth=0.8,
            edgecolor=color,
            facecolor="white",
        )
        ax.add_patch(patch)
        ax.text(
            x + 0.1,
            y + h - 0.18,
            heading,
            ha="left",
            va="top",
            fontsize=7.6,
            fontweight="bold",
            color="#222222",
        )
        ax.text(
            x + 0.1,
            y + h - 0.50,
            body,
            ha="left",
            va="top",
            fontsize=6.9,
            color="#333333",
            linespacing=1.25,
        )
        return patch

    box(
        0.2,
        4.25,
        2.15,
        1.65,
        "Frozen benchmark",
        "418 Bangla RAG items\n311 answerable\n35 natural + 72 removal",
        ps.PALETTE["C0"],
    )
    box(
        2.75,
        4.25,
        1.95,
        1.65,
        "Test split",
        "275 items\n224 answerable\n15 natural + 36 removal",
        ps.PALETTE["C0"],
    )
    box(
        5.10,
        4.25,
        2.35,
        1.65,
        "Context arms",
        "C0 | dense top-5 | RawTrunc\nM1 / M2 at B = 256, 512, 1024\no200k_base token budget",
        ps.PALETTE["dense_top5_C1"],
    )
    box(
        7.85,
        4.25,
        1.95,
        1.65,
        "Generators",
        "Gemini 3.1 Flash-Lite\nQwen3.8-27B subset\nn = 100 paired items",
        ps.PALETTE["M1"],
    )

    box(
        1.25,
        1.55,
        2.10,
        1.55,
        "Frozen judge",
        "Gemini 3.5 Flash-Lite\nall 275 test items\nstrict + lenient + abstain",
        ps.PALETTE["M2"],
    )
    box(
        3.65,
        1.55,
        2.15,
        1.55,
        "Second judge",
        "gpt-oss-120b\n200 paired answers\nseed = 20261110",
        ps.PALETTE["highlight"],
    )
    box(
        6.10,
        1.55,
        2.15,
        1.55,
        "Human audit",
        "blinded 40 hard rows\n9 disagreements\n31 agreements",
        ps.PALETTE["RawTrunc_B512"],
    )
    box(
        8.55,
        1.55,
        1.25,
        1.55,
        "Outputs",
        "Tables 2–7\nFigures 2–8\ncheckpoints",
        ps.PALETTE["C0"],
    )

    arrow_kw = {
        "arrowstyle": "-|>",
        "mutation_scale": 8,
        "linewidth": 0.9,
        "color": "#555555",
        "shrinkA": 2,
        "shrinkB": 2,
    }
    for x0, x1 in ((2.35, 2.75), (4.70, 5.10), (7.45, 7.85)):
        ax.add_patch(FancyArrowPatch((x0, 5.05), (x1, 5.05), **arrow_kw))
    ax.add_patch(
        FancyArrowPatch(
            (8.82, 4.25),
            (2.30, 3.10),
            connectionstyle="arc3,rad=-0.18",
            **arrow_kw,
        )
    )
    for x0, x1 in ((3.35, 3.65), (5.80, 6.10), (8.25, 8.55)):
        ax.add_patch(FancyArrowPatch((x0, 2.32), (x1, 2.32), **arrow_kw))

    data["fig1_pipeline"] = {
        "n_test": 275,
        "n_answerable": 224,
        "n_natural_unanswerable": 15,
        "n_removal_unanswerable": 36,
        "second_judge_n": 200,
        "human_n": 40,
        "ci": "none (exact benchmark and audit counts)",
        "sources": ["Table 1", "Tables 2–7", "second_judge_summary.json"],
    }
    return ps.save_figure(fig, "fig1_pipeline")


def fig2_tokenizer_ratio(data: dict[str, Any]) -> dict[str, Any]:
    summary = pd.read_csv(ROOT / "bangla-rag" / "results" / "phase1_fertility_summary.csv")
    per = pd.read_csv(ROOT / "bangla-rag" / "results" / "phase1_token_counts.csv")
    tokenizers = [
        ("gemini_gemini-3.8-flash", "Gemini", "gemini:gemini-3.8-flash"),
        ("o200k_base", "o200k", "o200k_base"),
        ("qwen2.5", "Qwen2.5", "qwen2.5"),
    ]
    plot_rows: list[dict[str, Any]] = []
    for i, (tag, label, summary_name) in enumerate(tokenizers):
        ratios = (
            per[f"tokens_bn_{tag}"].astype(float)
            / per[f"tokens_en_{tag}"].astype(float).replace(0, np.nan)
        ).dropna()
        low, high = bootstrap_mean_ci(ratios, offset=i)
        summary_row = summary.loc[summary["tokenizer"] == summary_name].iloc[0]
        plot_rows.append(
            {
                "label": label,
                "mean": float(ratios.mean()),
                "ci": [low, high],
                "corpus_ratio": float(summary_row["corpus_ratio"]),
                "n": int(ratios.size),
            }
        )

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    x = np.arange(len(plot_rows))
    bars = ax.bar(
        x,
        [row["mean"] for row in plot_rows],
        width=0.58,
        color=ps.PALETTE["highlight"],
        edgecolor="#333333",
        linewidth=0.6,
        label="Mean per-sentence ratio",
        zorder=2,
    )
    for bar, row in zip(bars, plot_rows):
        low, high = row["ci"]
        ax.errorbar(
            bar.get_x() + bar.get_width() / 2,
            row["mean"],
            yerr=[[row["mean"] - low], [high - row["mean"]]],
            fmt="none",
            ecolor="#222222",
            elinewidth=1.2,
            capsize=2.5,
            zorder=4,
        )
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            high + 0.10,
            f"{row['mean']:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#222222",
        )
    ax.scatter(
        x,
        [row["corpus_ratio"] for row in plot_rows],
        marker="D",
        s=28,
        color=ps.PALETTE["dense_top5_C1"],
        edgecolor="#222222",
        linewidth=0.5,
        label="Corpus-total ratio",
        zorder=5,
    )
    for xi, row in zip(x, plot_rows):
        ax.text(
            xi,
            row["corpus_ratio"] - 0.14,
            f"{row['corpus_ratio']:.2f}",
            ha="center",
            va="top",
            fontsize=7.0,
            color=ps.PALETTE["dense_top5_C1"],
        )
    ax.axhline(1.0, color="#666666", linewidth=0.8, linestyle="--", zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([row["label"] for row in plot_rows])
    ax.set_ylabel("Bangla / English token ratio")
    ax.set_ylim(0, max(row["ci"][1] for row in plot_rows) * 1.18)
    ps.style_axis(ax, ygrid=True)
    ax.legend(loc="upper left", ncol=2)
    data["fig2_tokenizer_ratio"] = {
        "n_sentences": int(plot_rows[0]["n"]),
        "rows": plot_rows,
        "ci": "95% bootstrap over 997 aligned FLORES-200 sentences",
        "sources": [
            "bangla-rag/results/phase1_fertility_summary.csv",
            "bangla-rag/results/phase1_token_counts.csv",
        ],
    }
    return ps.save_figure(fig, "fig2_tokenizer_ratio")


def fig3_budget_curve(
    data: dict[str, Any], table_a: dict[str, Any], table_b: dict[str, Any]
) -> dict[str, Any]:
    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    series: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in table_a["rows"]:
        series[row["family"]].append(row)
    for family in ("M1", "M2"):
        rows = sorted(series[family], key=lambda row: row["budget"])
        xs = [row["budget"] for row in rows]
        ys = [100.0 * row["strict"]["rate"] for row in rows]
        lows = [100.0 * row["strict"]["wilson95"][0] for row in rows]
        highs = [100.0 * row["strict"]["wilson95"][1] for row in rows]
        color = ps.arm_color(family)
        ax.plot(
            xs,
            ys,
            color=color,
            marker=ps.arm_marker(family),
            markersize=5.0,
            linewidth=1.7,
            label=ps.arm_label(family),
            zorder=3,
        )
        ax.errorbar(
            xs,
            ys,
            yerr=[np.array(ys) - lows, np.array(highs) - ys],
            fmt="none",
            ecolor=color,
            elinewidth=1.2,
            capsize=2.5,
            zorder=4,
        )
        for x, y, high in zip(xs, ys, highs):
            ax.text(x, high + 0.45, f"{y:.1f}", ha="center", va="bottom", fontsize=7.0, color=color)

    raw = next(row for row in table_b["rows"] if row["group"] == "RawTrunc_B512")
    raw_y = 100.0 * raw["strict"]["rate"]
    raw_low = 100.0 * raw["strict"]["wilson95"][0]
    raw_high = 100.0 * raw["strict"]["wilson95"][1]
    ax.errorbar(
        [512],
        [raw_y],
        yerr=[[raw_y - raw_low], [raw_high - raw_y]],
        fmt=ps.arm_marker("RawTrunc_B512"),
        color=ps.PALETTE["RawTrunc_B512"],
        markerfacecolor=ps.PALETTE["RawTrunc_B512"],
        markeredgecolor="#222222",
        markersize=5.2,
        elinewidth=1.2,
        capsize=2.5,
        label="RawTrunc B=512",
        zorder=5,
    )
    ax.text(527, raw_y - 1.8, f"{raw_y:.1f}", ha="left", va="top", fontsize=7.0, color=ps.PALETTE["RawTrunc_B512"])
    ax.set_xticks([256, 512, 1024])
    ax.set_xlabel("Context budget B (o200k_base tokens)")
    ax.set_ylabel("Strict accuracy (%)")
    ax.set_ylim(64, 88)
    ps.style_axis(ax, ygrid=True)
    ax.legend(loc="lower right", ncol=1)
    data["fig3_budget_curve"] = {
        "n_answerable": 224,
        "ci": "95% Wilson score intervals",
        "rows": table_a["rows"],
        "rawtrunc": raw,
        "sources": ["table_a_budget_sweep.json", "table_b_baseline.json"],
    }
    return ps.save_figure(fig, "fig3_budget_curve")


def fig4_pareto_frontier(
    data: dict[str, Any],
    records: list[dict[str, Any]],
    table_a: dict[str, Any],
    table_b: dict[str, Any],
) -> dict[str, Any]:
    points: list[dict[str, Any]] = []
    for row in table_a["rows"]:
        arm = row["group"]
        experiment = "exp2_m1_m2"
        prompt_vals = [
            r["prompt_tokens"]
            for r in records_for(records, experiment=experiment, arm=arm, category="answerable")
        ]
        token_ci = bootstrap_mean_ci(prompt_vals, offset=len(points) + 10)
        points.append(
            {
                "arm": arm,
                "family": row["family"],
                "mean_prompt_tokens": row["mean_prompt_tokens"],
                "prompt_ci": token_ci,
                "strict_pct": 100.0 * row["strict"]["rate"],
                "strict_ci": [100.0 * value for value in row["strict"]["wilson95"]],
                "n": row["n"],
            }
        )
    raw = next(row for row in table_b["rows"] if row["group"] == "RawTrunc_B512")
    raw_prompt = [
        r["prompt_tokens"]
        for r in records_for(
            records, experiment="exp1_rawtrunc", arm="RawTrunc_B512", category="answerable"
        )
    ]
    points.append(
        {
            "arm": "RawTrunc_B512",
            "family": "RawTrunc_B512",
            "mean_prompt_tokens": raw["mean_prompt_tokens"],
            "prompt_ci": bootstrap_mean_ci(raw_prompt, offset=99),
            "strict_pct": 100.0 * raw["strict"]["rate"],
            "strict_ci": [100.0 * value for value in raw["strict"]["wilson95"]],
            "n": raw["n"],
        }
    )

    frontier: list[dict[str, Any]] = []
    best = -math.inf
    for point in sorted(points, key=lambda p: p["mean_prompt_tokens"]):
        if point["strict_pct"] > best:
            frontier.append(point)
            best = point["strict_pct"]

    fig, ax = plt.subplots(figsize=(7.1, 4.2))
    for point in points:
        arm = point["arm"]
        color = ps.arm_color(arm)
        marker = ps.arm_marker(arm)
        x = point["mean_prompt_tokens"]
        y = point["strict_pct"]
        xerr = np.array(
            [
                [x - point["prompt_ci"][0]],
                [point["prompt_ci"][1] - x],
            ]
        )
        yerr = np.array(
            [
                [y - point["strict_ci"][0]],
                [point["strict_ci"][1] - y],
            ]
        )
        ax.errorbar(
            [x],
            [y],
            xerr=xerr,
            yerr=yerr,
            fmt=marker,
            color=color,
            markerfacecolor=color,
            markeredgecolor="#222222",
            markeredgewidth=0.45,
            markersize=5.0,
            elinewidth=1.0,
            capsize=2.0,
            zorder=4,
        )
    if len(frontier) > 1:
        ax.plot(
            [point["mean_prompt_tokens"] for point in frontier],
            [point["strict_pct"] for point in frontier],
            color=ps.PALETTE["highlight"],
            linestyle="--",
            linewidth=1.2,
            zorder=2,
            label="Non-dominated frontier",
        )
    offsets = {
        "RawTrunc_B512": (6, -10),
        "M1_B256": (5, -12),
        "M1_B512": (5, 6),
        "M1_B1024": (-12, 8),
        "M2_B256": (5, -12),
        "M2_B512": (5, -12),
        "M2_B1024": (-20, -12),
    }
    for point in points:
        dx, dy = offsets.get(point["arm"], (4, 4))
        ax.annotate(
            ps.arm_label(point["arm"]),
            (point["mean_prompt_tokens"], point["strict_pct"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.4,
            color=ps.arm_color(point["arm"]),
            ha="left" if dx >= 0 else "right",
            va="bottom" if dy >= 0 else "top",
        )
    ax.set_xlabel("Mean prompt tokens (o200k_base)")
    ax.set_ylabel("Strict accuracy (%)")
    ax.set_ylim(64, 88)
    ps.style_axis(ax, ygrid=True)
    ax.legend(loc="lower right")
    data["fig4_pareto_frontier"] = {
        "n_answerable": 224,
        "ci": "95% bootstrap for mean prompt tokens; 95% Wilson for strict accuracy",
        "points": points,
        "frontier": [point["arm"] for point in frontier],
        "sources": ["table_a_budget_sweep.json", "table_b_baseline.json", "checkpoints"],
    }
    return ps.save_figure(fig, "fig4_pareto_frontier")


def fig5_sankey_outcomes(
    data: dict[str, Any], records: list[dict[str, Any]]
) -> dict[str, Any]:
    flows: dict[str, dict[str, int]] = {}
    for arm in SUBSET_ARMS:
        rows = records_for(
            records,
            experiment="exp3_gemini_subset",
            arm=arm,
            generator=fr.GEN_GEMINI,
        )
        counts = correct_counts(rows)
        flows[arm] = {label: counts.get(label, 0) for label in ("yes", "partly", "no", "abstained")}
    total = sum(sum(row.values()) for row in flows.values())
    source_totals = {arm: sum(flows[arm].values()) for arm in SUBSET_ARMS}
    target_totals = {
        label: sum(flows[arm][label] for arm in SUBSET_ARMS)
        for label in ("yes", "partly", "no", "abstained")
    }

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    top, bottom = 0.94, 0.08
    height = top - bottom
    x_source0, x_source1 = 0.06, 0.105
    x_target0, x_target1 = 0.895, 0.94
    x_mid_source, x_mid_target = 0.36, 0.64

    def stacked_positions(order: list[str], totals: dict[str, int]):
        y = top
        out: dict[str, tuple[float, float]] = {}
        for key in order:
            h = height * totals[key] / total
            out[key] = (y - h, y)
            y -= h
        return out

    source_pos = stacked_positions(SUBSET_ARMS, source_totals)
    target_pos = stacked_positions(list(target_totals), target_totals)
    source_cursor = {arm: source_pos[arm][1] for arm in SUBSET_ARMS}
    target_cursor = {label: target_pos[label][1] for label in target_totals}
    for arm in SUBSET_ARMS:
        for label in ("yes", "partly", "no", "abstained"):
            count = flows[arm][label]
            if count <= 0:
                continue
            h = height * count / total
            sy0 = source_cursor[arm]
            sy1 = sy0 - h
            source_cursor[arm] = sy1
            ty0 = target_cursor[label]
            ty1 = ty0 - h
            target_cursor[label] = ty1
            vertices = [
                (x_source1, sy1),
                (x_mid_source, sy1),
                (x_mid_target, ty1),
                (x_target0, ty1),
                (x_target0, ty0),
                (x_mid_target, ty0),
                (x_mid_source, sy0),
                (x_source1, sy0),
                (x_source1, sy1),
            ]
            codes = [
                MplPath.MOVETO,
                MplPath.CURVE4,
                MplPath.CURVE4,
                MplPath.CURVE4,
                MplPath.LINETO,
                MplPath.CURVE4,
                MplPath.CURVE4,
                MplPath.CURVE4,
                MplPath.CLOSEPOLY,
            ]
            ax.add_patch(
                PathPatch(
                    MplPath(vertices, codes),
                    facecolor=ps.arm_color(arm),
                    edgecolor="none",
                    alpha=0.32,
                    zorder=1,
                )
            )

    for arm in SUBSET_ARMS:
        y0, y1 = source_pos[arm]
        ax.add_patch(
            Rectangle(
                (x_source0, y0),
                x_source1 - x_source0,
                y1 - y0,
                facecolor=ps.arm_color(arm),
                edgecolor="#222222",
                linewidth=0.6,
                zorder=3,
            )
        )
        ax.text(
            x_source0 - 0.012,
            (y0 + y1) / 2,
            f"{ps.arm_label(arm)}\nn={source_totals[arm]}",
            ha="right",
            va="center",
            fontsize=7.2,
            color="#222222",
            linespacing=1.2,
        )
    for label in ("yes", "partly", "no", "abstained"):
        y0, y1 = target_pos[label]
        ax.add_patch(
            Rectangle(
                (x_target0, y0),
                x_target1 - x_target0,
                y1 - y0,
                facecolor=OUTCOME_COLORS[label],
                edgecolor="#222222",
                linewidth=0.6,
                zorder=3,
            )
        )
        ax.text(
            x_target1 + 0.012,
            (y0 + y1) / 2,
            f"{OUTCOME_LABELS[label]}\nn={target_totals[label]}",
            ha="left",
            va="center",
            fontsize=7.2,
            color="#222222",
            linespacing=1.2,
        )
    data["fig5_sankey_outcomes"] = {
        "n_per_arm": 100,
        "n_total": total,
        "flows": flows,
        "ci": "none (exact outcome counts; 100-item paired subset)",
        "sources": ["checkpoints/generations.jsonl", "checkpoints/judges.jsonl"],
    }
    return ps.save_figure(fig, "fig5_sankey_outcomes")


def fig6_error_decomposition(
    data: dict[str, Any], records: list[dict[str, Any]]
) -> dict[str, Any]:
    categories = [("Partial only", "partly"), ("Incorrect", "no"), ("Abstained", "abstained")]
    colors = {
        "partly": ps.PALETTE["highlight"],
        "no": ps.PALETTE["RawTrunc_B512"],
        "abstained": ps.PALETTE["C0"],
    }
    rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    for arm in SUBSET_ARMS:
        rows_by_arm[arm] = records_for(
            records,
            experiment="exp3_gemini_subset",
            arm=arm,
            category="answerable",
            generator=fr.GEN_GEMINI,
        )
    n = len(rows_by_arm[SUBSET_ARMS[0]])
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    x = np.arange(len(SUBSET_ARMS))
    width = 0.23
    for idx, (label, key) in enumerate(categories):
        values = []
        lows = []
        highs = []
        for arm in SUBSET_ARMS:
            k = sum(r["correct"] == key for r in rows_by_arm[arm])
            low, high = wilson_pct(k, n)
            values.append(100.0 * k / n)
            lows.append(low)
            highs.append(high)
        positions = x + (idx - 1) * width
        bars = ax.bar(
            positions,
            values,
            width=width,
            color=colors[key],
            edgecolor="#333333",
            linewidth=0.5,
            label=label,
            zorder=2,
        )
        for bar, value, low, high in zip(bars, values, lows, highs):
            ax.errorbar(
                bar.get_x() + bar.get_width() / 2,
                value,
                yerr=[[value - low], [high - value]],
                fmt="none",
                ecolor="#222222",
                elinewidth=1.0,
                capsize=2.0,
                zorder=4,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([ps.arm_label(arm) for arm in SUBSET_ARMS])
    ax.set_ylabel("Share of answerable items (%)")
    ax.set_ylim(0, 45)
    ps.style_axis(ax, ygrid=True)
    ax.legend(loc="upper left", ncol=3)
    ax.text(
        0.99,
        0.97,
        f"n={n} answerable items per arm",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        color="#444444",
    )
    data["fig6_error_decomposition"] = {
        "n_answerable_per_arm": n,
        "ci": "95% Wilson score intervals",
        "rows": {
            arm: {
                key: sum(r["correct"] == key for r in rows_by_arm[arm])
                for _, key in categories
            }
            for arm in SUBSET_ARMS
        },
        "sources": ["checkpoints/generations.jsonl", "checkpoints/judges.jsonl"],
    }
    return ps.save_figure(fig, "fig6_error_decomposition")


def fig7_abstention_panels(
    data: dict[str, Any], cross: dict[str, Any]
) -> dict[str, Any]:
    answerable = {
        (row["generator_model"], row["arm"]): row for row in cross["answerable"]
    }
    unanswerable = {
        (row["generator_model"], row["arm"]): row for row in cross["unanswerable"]
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True)
    width = 0.36
    x = np.arange(len(SUBSET_ARMS))
    for ax, source, key, panel in (
        (axes[0], answerable, "abstained", "(a)"),
        (axes[1], unanswerable, "appropriate_abstention", "(b)"),
    ):
        for gen_idx, generator in enumerate((fr.GEN_GEMINI, fr.GEN_QWEN)):
            spec = ps.generator_style(generator)
            values = []
            lows = []
            highs = []
            for arm in SUBSET_ARMS:
                entry = source[(generator, arm)][key]
                values.append(100.0 * entry["rate"])
                low, high = wilson_pct(entry["k"], entry["n"])
                lows.append(low)
                highs.append(high)
            positions = x + (gen_idx - 0.5) * width
            bars = ax.bar(
                positions,
                values,
                width=width,
                facecolor=ps.PALETTE["dense_top5_C1"] if spec["filled"] else "white",
                edgecolor=ps.PALETTE["highlight"] if not spec["filled"] else "#333333",
                hatch=spec["hatch"],
                linewidth=0.8,
                label=spec["label"],
                zorder=2,
            )
            for bar, value, low, high in zip(bars, values, lows, highs):
                ax.errorbar(
                    bar.get_x() + bar.get_width() / 2,
                    value,
                    yerr=[[value - low], [high - value]],
                    fmt="none",
                    ecolor="#222222",
                    elinewidth=1.0,
                    capsize=2.0,
                    zorder=4,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([ps.arm_label(arm) for arm in SUBSET_ARMS], rotation=10)
        ps.style_axis(ax, ygrid=True)
        ps.panel_label(ax, panel)
    axes[0].set_ylabel("Abstention (%)")
    axes[1].set_ylabel("Appropriate abstention (%)")
    axes[0].set_title("")
    axes[1].set_title("")
    axes[0].legend(loc="upper left", ncol=1)
    axes[0].text(
        0.99,
        0.97,
        "n=82 answerable",
        transform=axes[0].transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        color="#444444",
    )
    axes[1].text(
        0.99,
        0.97,
        "n=18 unanswerable",
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        color="#444444",
    )
    for ax in axes:
        ax.set_ylim(0, 100)
    data["fig7_abstention_panels"] = {
        "n_answerable": 82,
        "n_unanswerable": 18,
        "ci": "95% Wilson score intervals",
        "answerable": cross["answerable"],
        "unanswerable": cross["unanswerable"],
        "sources": ["table_d_cross_model.json"],
    }
    return ps.save_figure(fig, "fig7_abstention_panels")


def fig8_judge_reliability(
    data: dict[str, Any], second: dict[str, Any], human: dict[str, Any]
) -> dict[str, Any]:
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 6.0))
    ax_agree, ax_kappa, ax_human, ax_conf = axes.ravel()

    generators = [fr.GEN_GEMINI, fr.GEN_QWEN]
    labels = ["Gemini answers", "Qwen answers", "Overall"]
    blocks = [second["by_generator"][gen] for gen in generators] + [second["overall"]]
    x = np.arange(len(labels))
    agree = [100.0 * block["observed_agreement"] for block in blocks]
    agree_low = [100.0 * block["agreement_wilson95"][0] for block in blocks]
    agree_high = [100.0 * block["agreement_wilson95"][1] for block in blocks]
    ax_agree.bar(
        x,
        agree,
        width=0.58,
        color=ps.PALETTE["dense_top5_C1"],
        edgecolor="#333333",
        linewidth=0.5,
        zorder=2,
    )
    ax_agree.errorbar(
        x,
        agree,
        yerr=[
            np.array(agree) - np.array(agree_low),
            np.array(agree_high) - np.array(agree),
        ],
        fmt="none",
        ecolor="#222222",
        elinewidth=1.0,
        capsize=2.5,
        zorder=4,
    )
    for xi, block, value in zip(x, blocks, agree):
        ax_agree.text(
            xi,
            value + 1.5,
            f"{value:.1f}%\nIPW {100.0 * block['ipw_weighted_agreement']:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.7,
            color="#222222",
            linespacing=1.2,
        )
    ax_agree.set_xticks(x)
    ax_agree.set_xticklabels(labels)
    ax_agree.set_ylabel("Observed agreement (%)")
    ax_agree.set_ylim(70, 103)
    ps.style_axis(ax_agree, ygrid=True)
    ps.panel_label(ax_agree, "(a)")

    kappa = [block["cohen_kappa"] for block in blocks]
    kappa_low = [block["kappa_bootstrap95"][0] for block in blocks]
    kappa_high = [block["kappa_bootstrap95"][1] for block in blocks]
    ax_kappa.bar(
        x,
        kappa,
        width=0.58,
        color=ps.PALETTE["M1"],
        edgecolor="#333333",
        linewidth=0.5,
        zorder=2,
    )
    ax_kappa.errorbar(
        x,
        kappa,
        yerr=[
            np.array(kappa) - np.array(kappa_low),
            np.array(kappa_high) - np.array(kappa),
        ],
        fmt="none",
        ecolor="#222222",
        elinewidth=1.0,
        capsize=2.5,
        zorder=4,
    )
    for xi, value in zip(x, kappa):
        ax_kappa.text(
            xi,
            value + 0.012,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#222222",
        )
    ax_kappa.set_xticks(x)
    ax_kappa.set_xticklabels(labels)
    ax_kappa.set_ylabel("Cohen's kappa")
    ax_kappa.set_ylim(0.75, 1.02)
    ps.style_axis(ax_kappa, ygrid=True)
    ps.panel_label(ax_kappa, "(b)")

    scopes = [
        ("Overall", human["overall"]),
        ("True disagreements", human["disagreement_subset"]),
        ("Judge agreements", human["agreement_subset"]),
    ]
    xh = np.arange(len(scopes))
    width = 0.36
    for idx, (key, label, color) in enumerate(
        (
            ("human_vs_gemini", "Human vs Gemini", ps.PALETTE["dense_top5_C1"]),
            ("human_vs_second", "Human vs gpt-oss-120b", ps.PALETTE["highlight"]),
        )
    ):
        values = [100.0 * block[key]["observed_agreement"] for _, block in scopes]
        lows = [100.0 * block[key]["agreement_wilson95"][0] for _, block in scopes]
        highs = [100.0 * block[key]["agreement_wilson95"][1] for _, block in scopes]
        positions = xh + (idx - 0.5) * width
        bars = ax_human.bar(
            positions,
            values,
            width=width,
            color=color,
            edgecolor="#333333",
            linewidth=0.5,
            label=label,
            zorder=2,
        )
        for bar, value, low, high in zip(bars, values, lows, highs):
            ax_human.errorbar(
                bar.get_x() + bar.get_width() / 2,
                value,
                yerr=[[value - low], [high - value]],
                fmt="none",
                ecolor="#222222",
                elinewidth=1.0,
                capsize=2.0,
                zorder=4,
            )
    ax_human.set_xticks(xh)
    ax_human.set_xticklabels([label for label, _ in scopes], rotation=10)
    ax_human.set_ylabel("Human-judge agreement (%)")
    ax_human.set_ylim(0, 108)
    ps.style_axis(ax_human, ygrid=True)
    ax_human.legend(loc="upper left", ncol=1)
    ps.panel_label(ax_human, "(c)")

    order = ["yes", "partly", "no", "abstained"]
    matrix = np.zeros((4, 4), dtype=int)
    for generator in generators:
        for key, count in second["label_pairs"][generator].items():
            left, right = [part.strip() for part in key.split("->")]
            matrix[order.index(left), order.index(right)] += int(count)
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "mdpi_blue", ["#F4F4F4", ps.PALETTE["dense_top5_C1"]]
    )
    im = ax_conf.imshow(matrix, cmap=cmap, aspect="auto")
    ax_conf.set_xticks(range(4))
    ax_conf.set_yticks(range(4))
    ax_conf.set_xticklabels(order)
    ax_conf.set_yticklabels(order)
    ax_conf.set_xlabel("Second judge label")
    ax_conf.set_ylabel("Frozen judge label")
    for row in range(4):
        for col in range(4):
            value = int(matrix[row, col])
            color = "white" if value > matrix.max() * 0.55 else "#222222"
            ax_conf.text(col, row, str(value), ha="center", va="center", fontsize=7.2, color=color)
    ax_conf.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax_conf.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax_conf.grid(which="minor", color="white", linewidth=1.0)
    ax_conf.tick_params(which="minor", bottom=False, left=False)
    for spine in ax_conf.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax_conf, fraction=0.046, pad=0.03)
    cbar.set_label("Paired answers (n)")
    cbar.ax.tick_params(labelsize=7)
    ps.panel_label(ax_conf, "(d)")

    fig.tight_layout(w_pad=1.2, h_pad=2.0)
    data["fig8_judge_reliability"] = {
        "second_judge_n": 200,
        "human_n": 40,
        "ci": "95% Wilson for agreement; 95% bootstrap for Cohen's kappa",
        "second_judge": second,
        "human": human,
        "sources": ["table_d_second_judge.json", "table_d_human_tiebreak.json"],
    }
    return ps.save_figure(fig, "fig8_judge_reliability")


def figA1_dataset_funnel(data: dict[str, Any]) -> dict[str, Any]:
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.5))
    ax0, ax1 = axes
    ax0.barh(
        [0],
        [251],
        color=ps.PALETTE["M1"],
        edgecolor="#333333",
        linewidth=0.5,
        height=0.45,
        label="Human-reviewed",
    )
    ax0.barh(
        [0],
        [167],
        left=[251],
        color=ps.PALETTE["C0"],
        edgecolor="#333333",
        linewidth=0.5,
        height=0.45,
        label="Unreviewed",
    )
    ax0.text(251 / 2, 0, "251", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    ax0.text(251 + 167 / 2, 0, "167", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    ax0.set_yticks([])
    ax0.set_xlim(0, 418)
    ax0.set_xlabel("Items (n = 418)")
    ps.style_axis(ax0, ygrid=False)
    ax0.set_xticks([0, 100, 200, 300, 400])
    ax0.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ps.panel_label(ax0, "(a)")

    parts = [
        ("Answerable", 224, ps.PALETTE["M1"]),
        ("Natural unanswerable", 15, ps.PALETTE["highlight"]),
        ("Removed evidence", 36, ps.PALETTE["RawTrunc_B512"]),
    ]
    left = 0
    for label, count, color in parts:
        ax1.barh(
            [0],
            [count],
            left=[left],
            color=color,
            edgecolor="#333333",
            linewidth=0.5,
            height=0.45,
            label=label,
        )
        ax1.text(
            left + count / 2,
            0,
            str(count),
            ha="center",
            va="center",
            fontsize=8,
            color="white",
            fontweight="bold",
        )
        left += count
    ax1.set_yticks([])
    ax1.set_xlim(0, 275)
    ax1.set_xlabel("Items (n = 275 test items)")
    ax1.set_xticks([0, 50, 100, 150, 200, 250])
    ps.style_axis(ax1, ygrid=False)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ps.panel_label(ax1, "(b)")
    fig.tight_layout(h_pad=2.2)
    data["figA1_dataset_funnel"] = {
        "n_full": 418,
        "n_human_reviewed": 251,
        "n_unreviewed": 167,
        "n_test": 275,
        "n_test_answerable": 224,
        "n_test_natural_unanswerable": 15,
        "n_test_removal_unanswerable": 36,
        "ci": "none (exact census counts from Table 1)",
        "sources": ["Table 1"],
    }
    return ps.save_figure(fig, "figA1_dataset_funnel")


def figA2_forest_plot(
    data: dict[str, Any], records: list[dict[str, Any]], table_b: dict[str, Any]
) -> dict[str, Any]:
    effects: list[dict[str, Any]] = []
    for comparison in table_b["paired_comparisons"]:
        arm = comparison["arm"]
        effects.append(
            {
                "label": f"{ps.arm_label(arm)} vs RawTrunc B=512 (n=224)",
                "arm": arm,
                "delta_pp": comparison["delta_pp"],
                "ci": [100.0 * comparison["bootstrap95"][0], 100.0 * comparison["bootstrap95"][1]],
                "n": comparison["n"],
            }
        )
    for arm in ("M1_B512", "M2_B512"):
        pairs = paired_pairs(
            records,
            experiment="exp3_gemini_subset",
            arm=arm,
            baseline="dense_top5_C1",
            generator=fr.GEN_GEMINI,
        )
        result = fr.paired_bootstrap_delta(pairs)
        effects.append(
            {
                "label": f"{ps.arm_label(arm)} vs dense top-5 (n={result['n']})",
                "arm": arm,
                "delta_pp": result["delta_pp"],
                "ci": [100.0 * result["bootstrap95"][0], 100.0 * result["bootstrap95"][1]],
                "n": result["n"],
            }
        )

    fig, ax = plt.subplots(figsize=(7.1, 3.8))
    y = np.arange(len(effects))[::-1]
    for yi, effect in zip(y, effects):
        color = ps.arm_color(effect["arm"])
        low, high = effect["ci"]
        ax.errorbar(
            effect["delta_pp"],
            yi,
            xerr=[[effect["delta_pp"] - low], [high - effect["delta_pp"]]],
            fmt=ps.arm_marker(effect["arm"]),
            color=color,
            markerfacecolor=color,
            markeredgecolor="#222222",
            markeredgewidth=0.45,
            markersize=5.0,
            elinewidth=1.2,
            capsize=2.5,
            zorder=3,
        )
        ax.text(
            high + 0.25,
            yi,
            f"{effect['delta_pp']:+.2f} pp",
            ha="left",
            va="center",
            fontsize=7.0,
            color="#222222",
        )
    ax.axvline(0, color="#666666", linewidth=0.8, linestyle="--", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([effect["label"] for effect in effects])
    ax.set_xlabel("Paired strict-accuracy difference (percentage points)")
    ax.set_xlim(-15.5, 5.5)
    ps.style_axis(ax, ygrid=False)
    data["figA2_forest_plot"] = {
        "ci": "95% item-level paired bootstrap intervals (10,000 resamples)",
        "effects": effects,
        "sources": ["table_b_baseline.json", "checkpoints"],
    }
    return ps.save_figure(fig, "figA2_forest_plot")


def figA3_dumbbell_replication(
    data: dict[str, Any], cross: dict[str, Any]
) -> dict[str, Any]:
    rows = {
        (row["generator_model"], row["arm"]): row for row in cross["answerable"]
    }
    fig, ax = plt.subplots(figsize=(7.1, 4.0))
    y = np.arange(len(SUBSET_ARMS))[::-1]
    for yi, arm in zip(y, SUBSET_ARMS):
        gem = rows[(fr.GEN_GEMINI, arm)]["strict"]
        qwen = rows[(fr.GEN_QWEN, arm)]["strict"]
        ax.plot(
            [100.0 * gem["rate"], 100.0 * qwen["rate"]],
            [yi, yi],
            color="#B0B0B0",
            linewidth=1.3,
            zorder=1,
        )
        for entry, generator, offset in (
            (gem, fr.GEN_GEMINI, -0.10),
            (qwen, fr.GEN_QWEN, 0.10),
        ):
            spec = ps.generator_style(generator)
            color = ps.PALETTE["dense_top5_C1"] if spec["filled"] else ps.PALETTE["highlight"]
            value = 100.0 * entry["rate"]
            low, high = wilson_pct(entry["k"], entry["n"])
            ax.errorbar(
                [value],
                [yi + offset],
                xerr=[[value - low], [high - value]],
                fmt="o" if spec["filled"] else "o",
                color=color,
                markerfacecolor=color if spec["filled"] else "white",
                markeredgecolor=color,
                markeredgewidth=0.9,
                markersize=5.0,
                elinewidth=1.0,
                capsize=2.0,
                zorder=3,
            )
    ax.set_yticks(y)
    ax.set_yticklabels([ps.arm_label(arm) for arm in SUBSET_ARMS])
    ax.set_xlabel("Strict accuracy (%)")
    ax.set_xlim(0, 100)
    ps.style_axis(ax, ygrid=False)
    ax.legend(
        handles=[
            plt.Line2D([], [], marker="o", color=ps.PALETTE["dense_top5_C1"], linestyle="none", markersize=5, label="Gemini 3.1 Flash-Lite"),
            plt.Line2D([], [], marker="o", color=ps.PALETTE["highlight"], markerfacecolor="white", linestyle="none", markersize=5, label="Qwen3.8-27B (open)"),
        ],
        loc="lower right",
        ncol=1,
    )
    data["figA3_dumbbell_replication"] = {
        "n_answerable": 82,
        "ci": "95% Wilson score intervals",
        "rows": cross["answerable"],
        "sources": ["table_d_cross_model.json"],
    }
    return ps.save_figure(fig, "figA3_dumbbell_replication")


def figA4_subgroup_multiples(
    data: dict[str, Any], records: list[dict[str, Any]], languages: dict[str, str]
) -> dict[str, Any]:
    rows = [
        r
        for r in records
        if r["experiment"] == "exp3_gemini_subset"
        and r["generator_model"] == fr.GEN_GEMINI
        and r["category"] == "answerable"
        and r["arm"] in SUBSET_ARMS
    ]
    effects: list[dict[str, Any]] = []
    for idx, arm in enumerate(SUBSET_ARMS):
        arm_rows = [r for r in rows if r["arm"] == arm]
        translated = [r for r in arm_rows if languages.get(r["item_id"]) == "translated"]
        natural = [r for r in arm_rows if languages.get(r["item_id"]) == "natural"]
        rate_t = sum(r["correct"] == "yes" for r in translated) / len(translated)
        rate_n = sum(r["correct"] == "yes" for r in natural) / len(natural)
        ratio = rate_n / rate_t if rate_t > 0 else float("nan")
        ci = bootstrap_ratio_ci(natural, translated, offset=300 + idx)
        effects.append(
            {
                "arm": arm,
                "n_translated": len(translated),
                "n_natural": len(natural),
                "ratio": ratio,
                "ci": ci,
                "rate_translated": rate_t,
                "rate_natural": rate_n,
            }
        )

    fig, ax = plt.subplots(figsize=(7.0, 3.7))
    y = np.arange(len(effects))[::-1]
    for yi, effect in zip(y, effects):
        color = ps.arm_color(effect["arm"])
        low, high = effect["ci"]
        ax.errorbar(
            effect["ratio"],
            yi,
            xerr=[[effect["ratio"] - low], [high - effect["ratio"]]],
            fmt=ps.arm_marker(effect["arm"]),
            color=color,
            markerfacecolor=color,
            markeredgecolor="#222222",
            markeredgewidth=0.45,
            markersize=5.0,
            elinewidth=1.2,
            capsize=2.5,
            zorder=3,
        )
        ax.text(
            high + 0.006,
            yi,
            f"{effect['ratio']:.3f}",
            ha="left",
            va="center",
            fontsize=7.0,
            color="#222222",
        )
    ax.axvline(1.0, color="#666666", linewidth=0.8, linestyle="--", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([ps.arm_label(arm) for arm in SUBSET_ARMS])
    ax.set_xlabel("Natural / translated strict-accuracy ratio")
    ps.style_axis(ax, ygrid=False)
    data["figA4_subgroup_multiples"] = {
        "n_translated": 48,
        "n_natural": 34,
        "ci": "95% independent bootstrap intervals (10,000 resamples)",
        "effects": effects,
        "sources": ["table_c_bangla_subset.json", "checkpoints", "custom_final_v3.csv"],
    }
    return ps.save_figure(fig, "figA4_subgroup_multiples")


def figA5_radar_summary(
    data: dict[str, Any], records: list[dict[str, Any]]
) -> dict[str, Any]:
    metric_labels = [
        "Strict accuracy",
        "Lenient accuracy",
        "Non-abstention",
        "Prompt-token efficiency",
    ]
    arm_rows: dict[str, list[dict[str, Any]]] = {}
    for arm in SUBSET_ARMS:
        arm_rows[arm] = records_for(
            records,
            experiment="exp3_gemini_subset",
            arm=arm,
            category="answerable",
            generator=fr.GEN_GEMINI,
        )
    max_mean_tokens = max(
        np.mean([r["prompt_tokens"] for r in arm_rows[arm]]) for arm in SUBSET_ARMS
    )
    point_values: dict[str, list[float]] = {}
    ci_values: dict[str, list[list[float]]] = {}
    for arm_idx, arm in enumerate(SUBSET_ARMS):
        rows = arm_rows[arm]
        strict = np.asarray([r["correct"] == "yes" for r in rows], dtype=float)
        lenient = np.asarray([r["correct"] in {"yes", "partly"} for r in rows], dtype=float)
        nonabst = np.asarray([r["correct"] != "abstained" for r in rows], dtype=float)
        tokens = np.asarray([r["prompt_tokens"] for r in rows], dtype=float)
        points = [
            float(strict.mean()),
            float(lenient.mean()),
            float(nonabst.mean()),
            1.0 - float(tokens.mean()) / max_mean_tokens,
        ]
        rng = np.random.default_rng(SEED + 500 + arm_idx)
        boot = np.empty((RESAMPLES, 4), dtype=float)
        for i in range(RESAMPLES):
            idx = rng.integers(0, len(rows), len(rows))
            boot[i, 0] = strict[idx].mean()
            boot[i, 1] = lenient[idx].mean()
            boot[i, 2] = nonabst[idx].mean()
            boot[i, 3] = 1.0 - tokens[idx].mean() / max_mean_tokens
        cis = [
            [float(np.percentile(boot[:, j], 2.5)), float(np.percentile(boot[:, j], 97.5))]
            for j in range(4)
        ]
        point_values[arm] = points
        ci_values[arm] = cis

    angles = np.linspace(0, 2 * np.pi, len(metric_labels), endpoint=False).tolist()
    angles_closed = angles + angles[:1]
    fig, ax = plt.subplots(figsize=(5.3, 5.0), subplot_kw={"polar": True})
    for arm in SUBSET_ARMS:
        values = point_values[arm] + point_values[arm][:1]
        color = ps.arm_color(arm)
        ax.plot(
            angles_closed,
            values,
            color=color,
            marker=ps.arm_marker(arm),
            markersize=4.2,
            linewidth=1.4,
            label=ps.arm_label(arm),
            zorder=3,
        )
        lows = [ci_values[arm][i][0] for i in range(4)]
        highs = [ci_values[arm][i][1] for i in range(4)]
        for angle, value, low, high in zip(angles, point_values[arm], lows, highs):
            ax.errorbar(
                angle,
                value,
                yerr=[[value - low], [high - value]],
                fmt="none",
                ecolor=color,
                elinewidth=1.0,
                capsize=1.5,
                alpha=0.75,
                zorder=4,
            )
    ax.set_xticks(angles)
    ax.set_xticklabels(metric_labels, fontsize=7.4)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=6.5)
    ax.grid(color="#D9D9D9", linewidth=0.5)
    ax.spines["polar"].set_color("#999999")
    ax.spines["polar"].set_linewidth(0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    data["figA5_radar_summary"] = {
        "n_answerable": 82,
        "ci": "95% item-level bootstrap intervals (10,000 resamples)",
        "max_mean_prompt_tokens": float(max_mean_tokens),
        "points": point_values,
        "ci_values": ci_values,
        "sources": ["checkpoints", "table_d_cross_model.json"],
    }
    return ps.save_figure(fig, "figA5_radar_summary")


def main() -> int:
    ps.configure_matplotlib()
    table_a = load_json(TABLES / "table_a_budget_sweep.json")
    table_b = load_json(TABLES / "table_b_baseline.json")
    table_c = load_json(TABLES / "table_c_bangla_subset.json")
    cross = load_json(TABLES / "table_d_cross_model.json")
    second = load_json(TABLES / "table_d_second_judge.json")
    human = load_json(TABLES / "table_d_human_tiebreak.json")

    generations, judges, second_rows, contexts = fr.load_data()
    records = fr.join_records(generations, judges)
    languages = fr.language_map(contexts)
    data: dict[str, Any] = {
        "generated_at_utc": fr.utc_now(),
        "seed": SEED,
        "bootstrap_resamples": RESAMPLES,
        "palette": ps.PALETTE,
        "records": len(records),
    }

    outputs = [
        fig1_pipeline(data),
        fig2_tokenizer_ratio(data),
        fig3_budget_curve(data, table_a, table_b),
        fig4_pareto_frontier(data, records, table_a, table_b),
        fig5_sankey_outcomes(data, records),
        fig6_error_decomposition(data, records),
        fig7_abstention_panels(data, cross),
        fig8_judge_reliability(data, second, human),
        figA1_dataset_funnel(data),
        figA2_forest_plot(data, records, table_b),
        figA3_dumbbell_replication(data, cross),
        figA4_subgroup_multiples(data, records, languages),
        figA5_radar_summary(data, records),
    ]

    manifest = {
        "generated_at_utc": data["generated_at_utc"],
        "seed": SEED,
        "bootstrap_resamples": RESAMPLES,
        "palette": ps.PALETTE,
        "figures": outputs,
    }
    (OUT / "figure_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "figure_data.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(outputs)} figures to {FIGURES}")
    for output in outputs:
        print(f"  {output['stem']}.pdf / .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
