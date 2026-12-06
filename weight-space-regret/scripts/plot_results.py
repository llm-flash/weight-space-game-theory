"""Render standalone SVG charts from a completed or partial experiment run."""
import argparse
import collections
import html
import json
from pathlib import Path
from statistics import mean


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def label(x, y, value, size=13, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">'
            f'{html.escape(str(value))}</text>')


def save(path, width, height, title, marks):
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img"><title>{html.escape(title)}</title>'
        f'<rect width="100%" height="100%" fill="#fff"/><g font-family="sans-serif" fill="#182235">'
        + label(20, 32, title, 19) + "".join(marks) + "</g></svg>\n"
    )


def curves(rows, out):
    selected = {"blind", "history", "weights", "random", "alternating", "greedy"}
    colors = ["#16738a", "#bd5327", "#485ca8", "#1a7946", "#7642a8", "#545a64"]
    values = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in rows:
        if row["opponent"] in selected:
            for point in row["rounds"]:
                values[row["opponent"]][point["round"]].append(point["averageRegret"])
    series = {name: [(r, mean(v)) for r, v in sorted(points.items())]
              for name, points in sorted(values.items())}
    horizon = max(r for points in series.values() for r, _ in points)
    data = [v for points in series.values() for _, v in points]
    low, high = min(0, min(data)), max(0.05, max(data))
    x = lambda r: 75 + 560 * (r - 1) / max(horizon - 1, 1)
    y = lambda v: 320 - 250 * (v - low) / (high - low)
    marks = []
    for i in range(6):
        v = low + (high - low) * i / 5
        marks += [label(68, y(v) + 4, f"{v:.2f}", anchor="end"),
                  f'<path d="M75 {y(v)}H635" stroke="#dde3eb"/>']
    marks += [label(75, 343, "1", anchor="middle"), label(635, 343, horizon, anchor="middle"),
              label(355, 369, "Round", anchor="middle")]
    for i, ((name, points), color) in enumerate(zip(series.items(), colors)):
        coords = " ".join(f"{x(r):.2f},{y(v):.2f}" for r, v in points)
        marks += [f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>',
                  f'<path d="M653 {84 + 24*i}h15" stroke="{color}" stroke-width="3"/>',
                  label(675, 88 + 24*i, name)]
    save(out / "regret-curves.svg", 790, 389, "Average external regret by round", marks)


def heatmap(rows, out):
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[(row["family"], row["opponent"])].append(row["averageRegret"])
    families = sorted({key[0] for key in grouped})
    opponents = sorted({key[1] for key in grouped})
    marks = []
    for j, name in enumerate(opponents):
        marks.append(label(217 + 80*j, 65, name, 11, "middle"))
    scale = max(0.01, *(abs(mean(x)) for x in grouped.values()))
    for i, family in enumerate(families):
        marks.append(label(20, 99 + 39*i, family))
        for j, opponent in enumerate(opponents):
            observations = grouped.get((family, opponent))
            value = mean(observations) if observations else None
            x, y = 179 + 80*j, 75 + 39*i
            tint = "#f3f4f6" if value is None else "#e49c6b" if value < 0 else "#72bad0"
            opacity = 1 if value is None else 0.15 + 0.85 * abs(value) / scale
            marks += [f'<rect x="{x}" y="{y}" width="76" height="35" fill="{tint}" opacity="{opacity}"/>',
                      label(x + 38, y + 23, "–" if value is None else f"{value:.3f}", 12, "middle")]
    save(out / "regret-heatmap.svg", 195 + 80*len(opponents), 94 + 39*len(families),
         "Final average external regret by learner family", marks)


def interpretation(summary, out):
    marks = [label(25, 65, "Condition"), label(190, 65, "Classification accuracy"),
             label(370, 65, "Mean prediction L1 error"), label(565, 65, "Valid interpretation")]
    for i, (name, row) in enumerate(sorted(summary.items())):
        y = 98 + 33*i
        accuracy = row["classificationAccuracy"]
        error = row["predictionL1"]
        marks += [label(25, y, name),
                  label(190, y, "–" if accuracy is None else f"{accuracy:.1%}"),
                  label(370, y, "–" if error is None else f"{error:.3f}"),
                  label(565, y, f'{row["validInterpretationRate"]:.1%}')]
    save(out / "interpretation.svg", 725, 98 + 33*len(summary), "Weight interpretation", marks)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
args = parser.parse_args()
rows = read_rows(args.run / "trajectories.jsonl")
summary = json.loads((args.run / "summary.json").read_text())
output = args.run / "figures"
output.mkdir(exist_ok=True)
curves(rows, output)
heatmap(rows, output)
if summary["interpretation"]:
    interpretation(summary["interpretation"], output)
print(output)
