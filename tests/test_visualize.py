"""Regression checks for synthetic and recorded SVG traces."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from navmend.visualize import demo_trace, load_trace, relative_yaw, render_svg


class TraceTests(unittest.TestCase):
    def test_demo_stops_at_first_alert(self):
        rows = demo_trace()
        self.assertEqual([r["step"] for r in rows if r["reasons"]], [34])
        self.assertEqual(rows[-1]["persistence"], 10)
        self.assertEqual(rows[19]["position"], rows[-1]["position"])
        self.assertEqual(relative_yaw(rows)[-1], -225)
        svg = ET.fromstring(render_svg(rows, synthetic=True))
        self.assertEqual(svg.tag, "{http://www.w3.org/2000/svg}svg")
        text = " ".join(svg.itertext())
        self.assertIn("Synthetic", text)
        self.assertIn("First alert at step 34", text)
        self.assertIn("rotation_stagnation", text)

    def test_heading_wrap_and_single_pose(self):
        rows = [{"yaw_deg": yaw} for yaw in (175, -170, 175)]
        self.assertEqual(relative_yaw(rows), [0, 15, 0])
        svg = ET.fromstring(render_svg(demo_trace()[:1]))
        self.assertIn("1 action", " ".join(svg.itertext()))

    def test_read_trace_and_escape_reason_text(self):
        rows = demo_trace()
        rows[-1]["reasons"] = ["A & B <name>"]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            data = load_trace(path)
        self.assertEqual(data, rows)
        svg = ET.fromstring(render_svg(data))
        self.assertIn("A & B <name>", " ".join(svg.itertext()))

    def test_reject_invalid_trace(self):
        row = demo_trace()[0]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.jsonl"
            for sample in ([], [row, row], [{}], [dict(row, yaw_deg=float("nan"))],
                           [dict(row, position=[1, 2])], [dict(row, reasons="loop")]):
                path.write_text("\n".join(map(json.dumps, sample)), encoding="utf-8")
                with self.subTest(sample=sample), self.assertRaises(ValueError):
                    load_trace(path)


if __name__ == "__main__":
    unittest.main()
