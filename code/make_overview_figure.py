"""Render the CREST method overview from a worked example and frozen results."""

import json
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
INK = "#163047"
MUTED = "#4F6576"
BORDER = "#CAD7DE"
TEAL = "#08786D"
ORANGE = "#AC5100"


def label(ax, x, y, value, size=8, color=INK, weight="normal", ha="left"):
    ax.text(x, y, value, fontsize=size, color=color, fontweight=weight,
            ha=ha, va="center")


def panel(ax, x, y, width, height, letter, title):
    ax.add_patch(FancyBboxPatch((x, y), width, height,
                               boxstyle="round,pad=0,rounding_size=10",
                               linewidth=0.75, facecolor="#F8FAFC", edgecolor=BORDER))
    ax.add_patch(FancyBboxPatch((x + 18, y + 15), 32, 32,
                               boxstyle="round,pad=0,rounding_size=6",
                               linewidth=0, facecolor=INK))
    label(ax, x + 34, y + 31, letter, 8.5, "white", "bold", "center")
    label(ax, x + 64, y + 31, title, 10, INK, "bold")


def cell(ax, x, y, style, width=27, height=23):
    face, edge, hatch = {
        "observed": ("#ECF2F5", "#9BAEBA", None),
        "shared": ("#B2DFD6", TEAL, None),
        "missing": ("white", "#9BAEBA", "///"),
    }[style]
    ax.add_patch(Rectangle((x, y), width, height, facecolor=face,
                           edgecolor=edge, hatch=hatch, linewidth=0.65))


def render():
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.0, 4.67), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1000), ylim=(667, 0))
    ax.axis("off")

    query = {0, 1, 2, 3, 4, 5}
    observed = ({0, 6, 7}, {0, 1, 2, 3, 4, 7})
    distances = (0.005, 0.024)
    counts = [len(query & row) for row in observed]
    dimension, coefficient = 8, 0.1
    penalties = [coefficient * sqrt((dimension - count) / (dimension * count))
                 for count in counts]
    scores = [distance + penalty for distance, penalty in zip(distances, penalties)]

    label(ax, 2, 21, "How CREST ranks incomplete neighbors", 15, INK, "bold")
    panel(ax, 2, 53, 474, 286, "A", "Count shared coordinates")
    label(ax, 22, 111, "Toy example with eight features", 8, MUTED)
    for index in range(dimension):
        label(ax, 132 + 33 * index, 146, str(index + 1), 7.5, MUTED, ha="center")
    for y, name, row in zip((162, 205, 248), ("Query", "A", "B"), (query, *observed)):
        label(ax, 22, y + 11, name, 9, weight="bold")
        for index in range(dimension):
            style = "missing"
            if index in row:
                style = "shared" if name != "Query" and index in query else "observed"
            cell(ax, 118 + 33 * index, y, style)
    for index, count in enumerate(counts):
        label(ax, 403, 216 + 43 * index, f"s = {count}", 9, TEAL, "bold")
    for x, style, text in [(22, "shared", "Shared"), (147, "observed", "Observed"),
                           (286, "missing", "Missing")]:
        cell(ax, x, 302, style, width=21, height=16)
        label(ax, x + 29, 310, text, 7.7, MUTED)

    panel(ax, 494, 53, 504, 286, "B", "Correct the partial distance")
    label(ax, 514, 120, r"$R_i = \widehat{\Delta}_i + \lambda\sqrt{(d-s_i)/(d\,s_i)}$", 12)
    label(ax, 974, 120, r"$\lambda = 0.10$", 8.5, MUTED, ha="right")
    columns = (650, 766, 896)
    for x, name in zip(columns, ("Partial", "Penalty", "CREST")):
        label(ax, x, 165, name, 8, MUTED, "bold", "center")
    ax.hlines((183, 224, 267), 514, 976, colors=BORDER, linewidth=0.65)
    for i, y in enumerate((204, 246)):
        label(ax, 515, y, "AB"[i], 9, weight="bold")
        for x, (value, color, weight) in zip(columns, (
            (distances[i], INK, "bold" if i == 0 else "normal"),
            (penalties[i], ORANGE, "normal"),
            (scores[i], TEAL if i == 1 else INK, "bold" if i == 1 else "normal"),
        )):
            label(ax, x, y, f"{value:.3f}", 9, color, weight, "center")
    label(ax, 514, 303, "Lowest partial distance: A", 7.8, MUTED)
    label(ax, 976, 303, "Lowest CREST score: B", 8, TEAL, "bold", "right")

    panel(ax, 2, 357, 996, 306, "C", "Test accuracy under heterogeneous missingness")
    label(ax, 22, 414, "Six UCI datasets, equally weighted • five mask/scaler seeds per dataset",
          8, MUTED)
    overview = json.loads((ROOT / "results/summary_for_paper.json").read_text(encoding="utf-8"))
    accuracy = overview["macro_mean"]

    def position(percent):
        return 250 + (percent - 60) * 31.5

    for tick in (60, 65, 70, 75, 80):
        x = position(tick)
        ax.vlines(x, 442, 620, colors=BORDER, linewidth=0.68)
        label(ax, x, 639, f"{tick}%", 7.6, MUTED, ha="center")
    methods = [("Partial distance", "partial"), ("FWPD", "fwpd"), ("CREST", "crest"),
               ("HGB", "hgb"), ("CREST + HGB", "crest_hgb")]
    for i, (name, key) in enumerate(methods):
        value = accuracy[key]["accuracy"] * 100
        y = 453 + 37 * i
        highlight = key.startswith("crest")
        color, weight = (TEAL, "bold") if highlight else (MUTED, "normal")
        label(ax, 22, y, name, 9, INK, weight)
        ax.scatter(position(value), y, s=33, facecolor=TEAL if highlight else "white",
                   edgecolor=color, linewidths=1.2, zorder=3)
        ax.text(position(value) + 16, y, f"{value:.2f}", va="center", fontsize=9,
                color=color, fontweight=weight, zorder=4,
                bbox={"facecolor": "#F8FAFC", "edgecolor": "none", "pad": 0.8})

    for suffix in ("pdf", "png"):
        fig.savefig(ROOT / f"figures/crest_overview.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    render()
