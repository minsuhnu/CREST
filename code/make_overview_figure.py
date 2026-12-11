"""Render the CREST overview for the manuscript and GitHub README."""

import json
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullLocator


ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 1000, 609
PAPER = dict(background="#FFFFFF", panel="#F1F5F6", ink="#142D37", muted="#445D65",
             rule="#BCCDD1", accent="#007263", sparse="#994110", shared="#9DDDD0",
             ordinary="#CAD9DA", empty="#FFFFFF")
SCREEN = dict(background="#101D26", panel="#182A35", ink="#F2F8F6", muted="#B7CBD1",
              rule="#42616D", accent="#75E2CF", sparse="#F7AE79", shared="#57BDAE",
              ordinary="#557985", empty="#1B3440")


def label(ax, x, y, value, size=8, color=None, weight="normal", ha="left"):
    ax.text(x, y, value, fontsize=size, color=color, fontweight=weight, ha=ha, va="center")


def box(ax, x, y, width, height, face, edge="none", radius=4, hatch=None):
    ax.add_patch(FancyBboxPatch((x, y), width, height,
                               boxstyle=f"round,pad=0,rounding_size={radius}",
                               facecolor=face, edgecolor=edge, linewidth=0.65, hatch=hatch))


def heading(ax, x, y, letter, title, theme):
    label(ax, x, y, letter, 9.0, theme["accent"], "bold")
    label(ax, x + 32, y, title, 11.0, theme["ink"], "bold")


def feature(ax, x, y, state, theme, size=25):
    face, edge, hatch = {
        "shared": (theme["shared"], "none", None),
        "observed": (theme["ordinary"], "none", None),
        "missing": (theme["empty"], theme["rule"], "///"),
    }[state]
    box(ax, x, y, size, size, face, edge, radius=3, hatch=hatch)


def compare_candidates(ax, theme):
    dimension, coefficient = 8, 0.1
    query = set(range(6))
    observed = ({0, 6, 7}, {0, 1, 2, 3, 4, 7})
    distances = (0.005, 0.024)
    counts = [len(query & row) for row in observed]
    scores = [distance + coefficient * sqrt((dimension - count) / (dimension * count))
              for distance, count in zip(distances, counts)]

    heading(ax, 29, 119, "A", "Shared evidence", theme)
    label(ax, 29, 146, "Worked example · eight features", 8.0, theme["muted"])
    candidate_colors = (theme["sparse"], theme["accent"])
    for y, name, row, color in zip((174, 214, 254), ("Query", "X", "Y"), (query, *observed),
                                   (theme["ink"], *candidate_colors)):
        label(ax, 29, y + 12, name, 9.0, color, "bold")
        for j in range(dimension):
            state = "missing"
            if j in row:
                state = "shared" if name != "Query" and j in query else "observed"
            feature(ax, 112 + 34 * j, y, state, theme)
    for y, count, color in zip((226, 266), counts, candidate_colors):
        label(ax, 458, y, f"{count}/{dimension}", 9.6, color, "bold", "right")
    for x, state, text in ((29, "shared", "Shared"), (158, "observed", "Other observed"),
                           (333, "missing", "Missing")):
        feature(ax, x, 299, state, theme, size=17)
        label(ax, x + 24, 307, text, 7.6, theme["muted"])

    ax.vlines(488, 108, 319, color=theme["rule"], linewidth=0.65)
    heading(ax, 517, 119, "B", "Coverage changes the ranking", theme)
    label(ax, 517, 149, r"$R_i=\widehat{\Delta}_i+\lambda\sqrt{(d-s_i)/(ds_i)}$",
          11.0, theme["ink"])
    label(ax, 969, 149, r"$\lambda=0.10$", 8.0, theme["muted"], ha="right")
    ax.scatter(529, 179, marker="o", s=15, facecolor=theme["background"],
               edgecolor=theme["muted"], linewidth=0.85)
    label(ax, 544, 179, "Partial", 7.6, theme["muted"])
    ax.scatter(652, 179, marker="D", s=15, color=theme["muted"])
    label(ax, 668, 179, "Corrected", 7.6, theme["muted"])
    label(ax, 969, 179, "Lower score ranks first", 7.6, theme["muted"], ha="right")

    rail_start, rail_end = 566, 954
    for name, y, distance, score, color in zip(("X", "Y"), (226, 275), distances, scores,
                                               candidate_colors):
        start = rail_start + (rail_end - rail_start) * distance / 0.1
        end = rail_start + (rail_end - rail_start) * score / 0.1
        label(ax, 521, y, name, 9.0, color, "bold")
        ax.hlines(y, rail_start, rail_end, color=theme["rule"], linewidth=0.6)
        ax.hlines(y, start, end, color=color, linewidth=2.1)
        ax.scatter(start, y, marker="o", s=24, facecolor=theme["background"], edgecolor=color,
                   linewidth=1.25, zorder=4)
        ax.scatter(end, y, marker="D", s=29, color=color, linewidth=0, zorder=4)
        label(ax, start, y - 16, f"{distance:.3f}", 7.5, color, ha="center")
        label(ax, end, y - 16, f"{score:.3f}", 7.5, color, "bold", "center")

    label(ax, 517, 307, "Partial selects X", 8.2, theme["sparse"], "bold")
    label(ax, 969, 307, "CREST selects Y", 8.2, theme["accent"], "bold", "right")


def plot_expansion(fig, overlay, datasets, theme):
    box(overlay, 18, 339, 964, 257, theme["panel"], radius=10)
    heading(overlay, 32, 361, "C", "Accuracy as sparse rows enter the memory", theme)
    label(overlay, 32, 386, "Frozen at 1,024 rows (dotted line) · mean ± 1 SD over three masks",
          7.7, theme["muted"])
    methods = [("partial", "Partial distance", "--", "s", theme["sparse"]),
               ("crest", "CREST", "-", "o", theme["accent"])]
    for x, (_, name, linestyle, marker, color) in zip((693, 875), methods):
        overlay.plot((x, x + 27), (361, 361), linestyle=linestyle, color=color, linewidth=1.3)
        overlay.scatter(x + 13, 361, marker=marker, s=10, color=color)
        label(overlay, x + 35, 361, name, 7.4, theme["ink"])

    for i, (name, title) in enumerate((("letter", "Letter"), ("pendigits", "Pendigits"),
                                       ("sensorless", "Sensorless"))):
        xpos = 82 + 306 * i
        ax = fig.add_axes([xpos / WIDTH, (HEIGHT - 547) / HEIGHT, 270 / WIDTH, 125 / HEIGHT],
                          facecolor=theme["panel"])
        label(overlay, xpos, 408, title, 8.2, theme["ink"], "bold")
        rows = datasets[name]["sweep_summary"]
        last = max(row["memory_n"] for row in rows)
        for method, _, linestyle, marker, color in methods:
            values = sorted((row for row in rows if row["method"] == method),
                            key=lambda row: row["memory_n"])
            memory = [row["memory_n"] for row in values]
            mean = 100 * np.array([row["test_accuracy_mean"] for row in values])
            sd = 100 * np.array([row["test_accuracy_sd"] for row in values])
            ax.fill_between(memory, mean - sd, mean + sd, color=color, alpha=0.16, linewidth=0)
            ax.plot(memory, mean, linestyle=linestyle, marker=marker, color=color,
                    linewidth=1.25, markersize=2.4)
        ax.axvline(1024, color=theme["muted"], linewidth=0.65, linestyle=":", zorder=0)
        ax.set(xscale="log", xlim=(460, 9900), ylim=(10, 100), yticks=[20, 40, 60, 80])
        ax.set_xticks([512, 2048, last], ["512", "2,048", f"{last:,}"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", color=theme["rule"], linewidth=0.55)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", colors=theme["muted"], length=0, labelsize=7.2, pad=4,
                       labelleft=i == 0)
    overlay.text(35, 483, "Test accuracy (%)", ha="center", va="center", rotation=90,
                 fontsize=7.4, color=theme["muted"])
    label(overlay, 528, 582, "Memory rows (log scale)", 7.8, theme["muted"], ha="center")


def render(path, datasets, theme):
    fig = plt.figure(figsize=(7.25, 4.42), facecolor=theme["background"])
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis("off")
    ax.hlines(20, 29, 93, color=theme["accent"], linewidth=2.1)
    ax.hlines(20, 101, 971, color=theme["rule"], linewidth=0.7)
    label(ax, 28, 56, "Reliable retrieval as memory grows", 18.4, theme["ink"], "bold")
    label(ax, 29, 85, "Coverage-regularized evidence selection", 9.1, theme["muted"])
    label(ax, 969, 57, "CREST", 12.0, theme["accent"], "bold", "right")
    compare_candidates(ax, theme)
    plot_expansion(fig, ax, datasets, theme)
    fig.savefig(path, facecolor=theme["background"], dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "hatch.linewidth": 0.55})
    summary = json.loads((ROOT / "results/expansion_summary.json").read_text(encoding="utf-8"))
    render(ROOT / "figures/crest_overview.pdf", summary["datasets"], PAPER)
    render(ROOT / "figures/crest_overview.png", summary["datasets"], SCREEN)
