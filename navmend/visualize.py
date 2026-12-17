"""Render one episode's post-action JSONL trace as an editable SVG.

Each row contains step, action_id, position [x, y, z] in metres, yaw_deg,
persistence and reasons. Use an empty reasons list except on alert steps.
"""

import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from .monitor import DeadlockMonitor

INK, GREY, GRID = "#173049", "#50657a", "#dbe4ed"
BLUE, GREEN, RED = "#1866ac", "#007d72", "#c13238"
ACTIONS = {0: ("Stop", GREY), 1: ("Forward", BLUE),
           2: ("Turn left", "#8050b3"), 3: ("Turn right", "#ca7116")}


def demo_trace():
    """Repeat the synthetic forward-then-rotate case from demo.py."""
    monitor = DeadlockMonitor()
    rows = []
    for step in range(36):
        action = 1 if step < 20 else 3
        pose = {"position": [0, 0, -0.25 * min(step + 1, 20)],
                "yaw_deg": -15 * max(step - 19, 0)}
        event = monitor.update(action, pose)
        rows.append({"step": step, "action_id": action, **pose,
                     "persistence": monitor.persistence,
                     "reasons": event["reasons"] if event else []})
        if event:
            break
    return rows


def load_trace(path):
    """Read consecutive post-action records from a single episode."""
    rows = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                for name in ("step", "action_id", "persistence"):
                    if type(row[name]) is not int or row[name] < 0:
                        raise ValueError(f"invalid {name}")
                if row["action_id"] not in ACTIONS:
                    raise ValueError("unknown action_id")
                if rows and row["step"] != rows[-1]["step"] + 1:
                    raise ValueError("steps must be consecutive within one episode")
                p = row["position"]
                if not isinstance(p, list) or len(p) != 3 or not all(
                    type(v) in (int, float) and math.isfinite(v) for v in [*p, row["yaw_deg"]]
                ):
                    raise ValueError("expected finite position [x, y, z] and yaw_deg")
                if not isinstance(row["reasons"], list) or not all(
                    isinstance(r, str) and r.strip() and r.isprintable() for r in row["reasons"]
                ):
                    raise ValueError("expected a list of alert reason names")
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{path}, line {number}: {exc}") from exc
            rows.append(row)
    if not rows:
        raise ValueError("Empty trace")
    return rows


def relative_yaw(rows):
    """Accumulate shortest signed turns across the +/-180 degree boundary."""
    values = [0.0]
    for a, b in zip(rows, rows[1:]):
        change = (b["yaw_deg"] - a["yaw_deg"] + 180) % 360 - 180
        values.append(values[-1] + change)
    return values


def render_svg(rows, *, synthetic=False):
    """Show the ground track at equal scale and align three time series."""
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1120",
                      height="600", viewBox="0 0 1120 600", role="img")
    title = "NavMend   /   Synthetic rotation example" if synthetic else "NavMend   /   Episode trace"
    ET.SubElement(root, "title").text = title

    def draw(tag, **attrs):
        return ET.SubElement(root, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

    def label(x, y, text, size=15, color=GREY, anchor="start", bold=False):
        draw("text", x=x, y=y, fill=color, text_anchor=anchor, font_size=size,
             font_weight="bold" if bold else "normal",
             font_family="Arial, sans-serif").text = str(text)

    def line(x1, y1, x2, y2, color=GRID):
        draw("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color)

    def curve(points, color):
        draw("polyline", points=" ".join(f"{x:.2f},{y:.2f}" for x, y in points),
             fill="none", stroke=color, stroke_width=3, stroke_linejoin="round")

    alerts = [i for i, row in enumerate(rows) if row["reasons"]]
    draw("rect", x=0, y=0, width=1120, height=600, fill="white")
    label(34, 43, title, 24, INK, bold=True)
    summary = f"{len(rows)} action{'' if len(rows) == 1 else 's'}   /   {len(alerts)} alert{'' if len(alerts) == 1 else 's'}"
    if alerts:
        summary += f"   /   First alert at step {rows[alerts[0]]['step']}"
    label(1086, 43, summary, 16, RED if alerts else INK, "end", True)
    line(34, 65, 1086, 65)

    # A top-down map with equal horizontal and vertical scales. A small
    # heading ray for each turn shows rotation even at a fixed position.
    label(34, 107, "Post-action positions", 19, INK, bold=True)
    xs, zs = ([row["position"][axis] for row in rows] for axis in (0, 2))
    span = max(max(xs) - min(xs), max(zs) - min(zs), 1)
    scale = 310 / span
    cx, cz = (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2
    points = [(231 + (x - cx) * scale, 321 + (z - cz) * scale) for x, z in zip(xs, zs)]
    for tick in range(-2, 3):
        line(231 + tick * 94, 133, 231 + tick * 94, 509)
        line(43, 321 + tick * 94, 419, 321 + tick * 94)
    curve(points, BLUE)
    for (x, y), row in zip(points, rows):
        if row["action_id"] in (2, 3):
            angle = math.radians(row["yaw_deg"])
            draw("line", x1=x, y1=y, x2=x - 22 * math.sin(angle), y2=y - 22 * math.cos(angle),
                 stroke=ACTIONS[row["action_id"]][1], stroke_width=2)
    for i in alerts:
        x, y = points[i]
        draw("circle", cx=x, cy=y, r=12, fill="none", stroke=RED, stroke_width=2)
    draw("circle", cx=points[0][0], cy=points[0][1], r=7, stroke=INK, stroke_width=2, fill="white")
    draw("rect", x=points[-1][0] - 4, y=points[-1][1] - 4, width=8, height=8, fill=INK)
    label(231, 536, f"Grid {94 / scale:.2f} m    /    +x right, +z down", anchor="middle")
    label(231, 572, "First pose (circle)    /    Last pose (square)", anchor="middle")

    # Place each action in a cell centred on the matching post-action sample.
    pitch = 550 / len(rows)
    steps = [530 + pitch * (i + 0.5) for i in range(len(rows))]
    label(474, 107, "Actions", 19, INK, bold=True)
    for i, (name, color) in ACTIONS.items():
        x = 590 + 98 * i
        draw("rect", x=x, y=95, width=11, height=11, fill=color)
        label(x + 17, 106, name, 14)
    draw("circle", cx=1002, cy=100, r=6, fill=RED)
    label(1015, 106, "Alert", 14)
    for x, row in zip(steps, rows):
        name, color = ACTIONS[row["action_id"]]
        bar = draw("rect", x=x - pitch / 2, y=132, width=pitch, height=20, fill=color)
        ET.SubElement(bar, "title").text = f"Step {row['step']}   {name}"

    def plot(values, top, height, low, high, ticks, color):
        def y(value):
            return top + height * (high - value) / (high - low)

        for tick in ticks:
            line(530, y(tick), 1080, y(tick))
            label(518, y(tick) + 5, f"{tick:g}", 14, anchor="end")
        curve(zip(steps, map(y, values)), color)
        for i in sorted({0, len(rows) - 1, *alerts}):
            dot = draw("circle", cx=steps[i], cy=y(values[i]), r=6 if i in alerts else 3,
                       fill=RED if i in alerts else color)
            if i in alerts:
                ET.SubElement(dot, "title").text = ", ".join(rows[i]["reasons"])

    label(474, 194, "Cumulative yaw change (degrees)", 17, INK, bold=True)
    yaw = relative_yaw(rows)
    limit = max(45, 45 * math.ceil(max(map(abs, yaw)) / 45))
    lo = -limit if min(yaw) < 0 else 0
    hi = limit if max(yaw) > 0 or not lo else 0
    plot(yaw, 218, 100, lo, hi, (lo, (lo + hi) / 2, hi), "#8050b3")
    label(474, 369, "Persistence count", 17, INK, bold=True)
    counts = [row["persistence"] for row in rows]
    peak = max(2, max(counts))
    plot(counts, 394, 115, 0, peak, (0, peak // 2, peak), GREEN)
    for i in alerts:
        draw("line", x1=steps[i], y1=132, x2=steps[i], y2=509,
             stroke=RED, stroke_dasharray="4 5", stroke_opacity=0.55)
    for i in sorted({round((len(rows) - 1) * j / 6) for j in range(7)}):
        label(steps[i], 536, rows[i]["step"], 14, anchor="middle")
    label(805, 572, "Action step", anchor="middle")
    return ET.tostring(root, encoding="unicode") + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="One JSON object per action")
    source.add_argument("--demo", action="store_true", help="Render a synthetic rotation example")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".svg":
        parser.error("Use a .svg output file")
    try:
        if args.input and args.input.resolve() == args.output.resolve():
            parser.error("Choose different input and output files")
        rows = demo_trace() if args.demo else load_trace(args.input)
        svg = render_svg(rows, synthetic=args.demo)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(svg, encoding="utf-8", newline="\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
