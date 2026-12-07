"""Shared MDPI print style and Okabe-Ito palette for the 13 revision figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = ROOT / "results" / "mdpi_revision" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "C0": "#7F7F7F",
    "dense_top5_C1": "#0072B2",
    "RawTrunc_B512": "#D55E00",
    "M1": "#009E73",
    "M2": "#E69F00",
    "highlight": "#CC79A7",
}

FONT_STACK = ["Arial", "Helvetica", "DejaVu Sans", "Noto Sans Bengali"]
GENERATOR_STYLES = {
    "gemini-3.1-flash-lite": {"label": "Gemini 3.1 Flash-Lite", "filled": True, "hatch": None},
    "qwen/qwen3.8-27b": {"label": "Qwen3.8-27B", "filled": False, "hatch": "///"},
}
ARM_MARKERS = {
    "C0": "o",
    "dense_top5_C1": "s",
    "RawTrunc_B512": "D",
    "M1": "^",
    "M2": "v",
}
ARM_LABELS = {
    "C0": "C0 (no context)",
    "dense_top5_C1": "Dense top-5",
    "RawTrunc_B512": "RawTrunc B=512",
    "M1": "M1",
    "M2": "M2",
}


def configure_matplotlib() -> None:
    available = {font.name for font in font_manager.fontManager.ttflist}
    stack = [font for font in FONT_STACK if font in available] or ["DejaVu Sans"]
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": stack,
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "lines.linewidth": 1.6,
            "lines.markersize": 4.5,
            "patch.linewidth": 0.8,
            "hatch.linewidth": 0.7,
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.5,
            "grid.linestyle": "-",
            "axes.grid": False,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axis(ax, *, ygrid: bool = True) -> None:
    ax.grid(False)
    if ygrid:
        ax.grid(axis="y", which="major")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_color("#333333")
    ax.tick_params(direction="out", length=2.5, width=0.7, pad=2.0)


def panel_label(ax, label: str) -> None:
    ax.text(
        0.012,
        0.985,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color="#222222",
        zorder=20,
    )


def arm_family(arm: str) -> str:
    if arm.startswith("M1"):
        return "M1"
    if arm.startswith("M2"):
        return "M2"
    return arm


def arm_color(arm: str) -> str:
    return PALETTE.get(arm_family(arm), PALETTE["C0"])


def arm_marker(arm: str) -> str:
    return ARM_MARKERS.get(arm_family(arm), "o")


def arm_label(arm: str, budget: int | None = None) -> str:
    if arm.startswith("M1_"):
        return f"M1 (B={budget or arm.rsplit('B', 1)[-1]})"
    if arm.startswith("M2_"):
        return f"M2 (B={budget or arm.rsplit('B', 1)[-1]})"
    return ARM_LABELS.get(arm, arm)


def generator_style(generator: str) -> dict[str, Any]:
    return GENERATOR_STYLES.get(
        generator, {"label": generator, "filled": True, "hatch": None}
    )


def style_artist_for_generator(artist, generator: str) -> None:
    spec = generator_style(generator)
    if not spec["filled"]:
        artist.set_facecolor("white")
        artist.set_hatch(spec["hatch"])
        artist.set_edgecolor(PALETTE["highlight"])


def save_figure(fig, stem: str) -> dict[str, Any]:
    pdf_path = FIGURE_DIR / f"{stem}.pdf"
    png_path = FIGURE_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(
        png_path,
        format="png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.03,
        metadata={"Software": "Matplotlib", "dpi": "300"},
    )
    plt.close(fig)
    return {
        "stem": stem,
        "pdf": str(pdf_path.relative_to(ROOT)),
        "png": str(png_path.relative_to(ROOT)),
        "dpi": 300,
    }
