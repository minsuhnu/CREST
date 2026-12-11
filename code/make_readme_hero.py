"""Build GitHub light/dark SVGs using the frozen Letter sweep. Python stdlib only."""
import json
from html import escape
from math import log2, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THEMES = {
    "light": dict(bg="#F8FAFC", card="#FFFFFF", ink="#132436", muted="#455B70",
                  rule="#CFD9E3", teal="#007361", orange="#9C411D", shared="#A8E2D5",
                  observed="#CAD8E5", missing="#EBF0F5", hatch="#A0B2C2", soft="#E6F6F0"),
    "dark": dict(bg="#101923", card="#162332", ink="#F1F6FC", muted="#BAC9D9",
                 rule="#344B60", teal="#75E4CB", orange="#FFAD82", shared="#419984",
                 observed="#63809A", missing="#1B2D3E", hatch="#526C84", soft="#193C3A"),
}


def render(rows, p):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="880" height="730" viewBox="0 0 880 730" role="img" aria-labelledby="title desc">',
        '<title id="title">CREST: A close match can be a coincidence</title>',
        '<desc id="desc">In an illustrative example, candidate X shares one of eight possible coordinates and candidate Y shares five. With a coverage correction, the top-ranked candidate changes from X to Y. In the Letter memory-expansion experiment, partial-distance accuracy goes from 43.49 to 19.09 percent; CREST goes from 50.40 to 51.18 percent.</desc>',
        f'<defs><pattern id="missing" width="6" height="6" patternUnits="userSpaceOnUse"><rect width="6" height="6" fill="{p["missing"]}"/><path d="M-1 1L1 -1M0 6L6 0M5 7L7 5" stroke="{p["hatch"]}" stroke-width="1"/></pattern></defs>',
        '<g font-family="system-ui, -apple-system, Segoe UI, DejaVu Sans, sans-serif">',
    ]

    def add(s):
        svg.append(s)

    def txt(x, y, s, size=17, color="ink", weight=400, anchor="start", spacing=None):
        ls = "" if spacing is None else f' letter-spacing="{spacing}"'
        add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{p[color]}"{ls}>{escape(s)}</text>')

    def rect(x, y, w, h, fill, r=0, stroke=None):
        stroke = '' if stroke is None else f' stroke="{p[stroke]}"'
        add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{p.get(fill, fill)}"{stroke}/>')

    def line(x1, y1, x2, y2, color="rule", width=1, dash=None):
        dash = "" if dash is None else f' stroke-dasharray="{dash}"'
        add(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{p[color]}" stroke-width="{width}"{dash}/>')

    def cell(x, y, state, size=24):
        rect(x, y, size, size, state, 4, "rule" if state == "url(#missing)" else None)

    rect(0.5, 0.5, 879, 729, "bg", 17, "rule")
    rect(28, 27, 43, 3, "teal", 1)
    txt(28, 54, "CREST  /  INCOMPLETE TABULAR MEMORY", 14, "teal", 700, spacing=1.45)
    txt(28, 96, "A close match can be a coincidence", 35, weight=750)
    txt(29, 124, "CREST ranks neighbors by distance and shared evidence.", 18, "muted")
    rect(20, 149, 840, 263, "card", 13, "rule")
    txt(40, 181, "01  WORKED EXAMPLE", 14, "teal", 700, spacing=1.2)
    txt(840, 181, "8 total features  ·  illustrative λ = 0.10", 15, "muted", anchor="end")
    line(40, 194, 840, 194)

    d, coefficient = 8, 0.10
    query = set(range(6))
    masks = (query, {0, 6, 7}, {0, 1, 2, 3, 4, 7})
    partial = (0.005, 0.024)
    counts = [len(query & mask) for mask in masks[1:]]
    corrected = [dist + coefficient * sqrt((d - s) / (d * s))
                 for dist, s in zip(partial, counts)]
    assert counts == [1, 5] and partial[0] < partial[1] and corrected[0] > corrected[1]

    txt(40, 221, "Feature availability", 16, weight=650)
    txt(403, 221, "Overlap", 15, "muted", 600, "end")
    line(425, 206, 425, 358)
    for y, label, mask, color in zip((234, 270, 306), ("Query", "X", "Y"), masks, ("ink", "orange", "teal")):
        txt(40, y + 18, label, 17, color, 700)
        for j in range(d):
            state = ("url(#missing)" if j not in mask else
                     "shared" if label != "Query" and j in query else "observed")
            cell(109 + 30 * j, y, state)
        if label != "Query":
            txt(403, y + 18, f"{len(mask & query)}/{d}", 17, color, 700, "end")

    for x, state, label in ((40, "shared", "Shared"), (124, "observed", "Other observed"),
                            (271, "url(#missing)", "Missing")):
        cell(x, 343, state, 15)
        txt(x + 22, 356, label, 14, "muted")

    txt(446, 221, "Partial distance", 16, weight=650)
    txt(644, 221, "CREST score", 16, weight=650)
    txt(840, 243, "Lower ranks first", 14, "muted", anchor="end")
    for i, (y, label, color) in enumerate(zip((288, 324), ("X", "Y"), ("orange", "teal"))):
        txt(446, y, label, 16, color, 700)
        if i == 0:
            rect(473, y - 19, 76, 26, "missing", 5)
        if i == 1:
            rect(642, y - 19, 76, 26, "soft", 5)
        txt(485, y, f"{partial[i]:.3f}", 19, color, 700 if i == 0 else 500)
        txt(590, y, "→", 20, "muted")
        txt(654, y, f"{corrected[i]:.3f}", 19, color, 700 if i == 1 else 500)
        if i == 0:
            txt(557, y, "1st", 14, color, 650)
        else:
            txt(722, y, "1st", 14, color, 650)
    txt(446, 356, "Less overlap → larger correction", 16, "teal", 650)
    line(40, 369, 840, 369)
    txt(40, 394, "CREST score = partial distance + coverage correction", 16, weight=650)
    txt(840, 394, "Correction is zero at full overlap.", 15, "muted", anchor="end")

    rect(20, 425, 840, 285, "card", 13, "rule")
    txt(40, 456, "02  MEASURED RESULT  /  LETTER", 14, "teal", 700, spacing=1.2)
    txt(40, 482, "When sparse rows enter the memory", 18, weight=650)
    txt(840, 482, "Mean ± 1 SD · three masks", 15, "muted", anchor="end")
    txt(40, 509, "Test accuracy (%)", 14, "muted", 600)
    x0, x1, y0, y1 = 93, 624, 643, 519
    last = max(row["memory_n"] for row in rows)

    def xp(n):
        return x0 + (x1 - x0) * log2(n / 512) / log2(last / 512)

    def yp(fraction):
        return y0 - fraction * (y0 - y1) / 0.60

    for yval in (0, 20, 40, 60):
        y = yp(yval / 100)
        line(x0, y, x1, y)
        txt(x0 - 12, round(y + 5, 2), str(yval), 14, "muted", anchor="end")
    xref = xp(1024)
    line(xref, y1, xref, y0, "muted", 1, "2 4")

    for method, label, color in (("crest", "CREST", "teal"), ("partial", "Partial distance", "orange")):
        sweep = sorted((r for r in rows if r["method"] == method), key=lambda r: r["memory_n"])
        assert len(sweep) == 7 and sweep[0]["memory_n"] == 512 and sweep[-1]["memory_n"] == last
        points = [(xp(row["memory_n"]), row["test_accuracy_mean"], row["test_accuracy_sd"]) for row in sweep]
        bands = [(x, yp(m + sd)) for x, m, sd in points] + [(x, yp(m - sd)) for x, m, sd in reversed(points)]
        coords = lambda pts: " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        add(f'<polygon points="{coords(bands)}" fill="{p[color]}" opacity="0.18"/>')
        dash = ' stroke-dasharray="8 5"' if method == "partial" else ""
        add(f'<polyline points="{coords((x, yp(m)) for x, m, _ in points)}" fill="none" stroke="{p[color]}" stroke-width="2.5"{dash}/>')
        for x, mean, _ in points:
            y = yp(mean)
            if method == "crest":
                add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.4" fill="{p[color]}"/>')
            else:
                rect(round(x - 3, 2), round(y - 3, 2), 6, 6, color, 0.6)
        end_y = round(yp(points[-1][1]), 2)
        line(x1 + 5, end_y, x1 + 18, end_y, color, 1.25)
        txt(647, end_y + 5, f"{points[-1][1]:.2%}  {label}", 15, color, 700)
    for n in (512, 1024, 2560, last):
        txt(round(xp(n), 2), 663, f"{n:,}", 14, "muted", anchor="middle")
    txt(40, 690, "Memory rows (log scale) · 512 at 10% missing; added rows at 80% missing.", 14, "muted")
    txt(840, 690, "Tuned once at 1,024 (dotted).", 14, "muted", anchor="end")
    add("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    summary = json.loads((ROOT / "results/expansion_summary.json").read_text(encoding="utf-8"))
    for theme, colors in THEMES.items():
        suffix = "" if theme == "light" else "-dark"
        dest = ROOT / f"figures/crest-readme{suffix}.svg"
        dest.write_text(render(summary["datasets"]["letter"]["sweep_summary"], colors), encoding="utf-8")
