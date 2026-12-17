"""CPU integration checks. No episode metrics in this file are benchmark results."""
import gzip
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from evaluation.metrics import summarize
from evaluation.run import check_data, config, main
from navmend import RecoveryQueue, VisualHistory
from navmend.visualize import load_trace, render_svg


class ComponentTests(unittest.TestCase):
    def test_history_pairing_and_sampling(self):
        for mode, expected in (("uniform", [0, 4, 8, 12, 16, 20, 24, 28]),
                               ("ehrs", [0, 4, 8, 13, 16, 20, 23, 28])):
            history = VisualHistory(mode)
            for i in range(28):
                history.record(Image.new("RGB", (2, 2), (i, 0, 0)), 2 if i in (1, 12, 22) else 1)
            current = Image.new("RGB", (2, 2), (28, 0, 0))
            self.assertEqual([im.getpixel((0, 0))[0] for im in history.context(current)], expected)
            history.clear()
            self.assertEqual(len(history), 0)
            self.assertEqual([im.getpixel((0, 0))[0] for im in history.context(current)], [0] * 7 + [28])

    def test_maneuver_is_caller_supplied_and_bounded_by_episode(self):
        queue = RecoveryQueue()
        for invalid in ([], [0], [1, 4], [False]):
            with self.assertRaises(ValueError):
                queue.load(invalid)
        queue.load([2, 1, 1])
        with self.assertRaises(RuntimeError):
            queue.load([1])
        self.assertEqual(queue.next_action(episode_over=False), 2)
        self.assertIsNone(queue.next_action(episode_over=True))
        self.assertEqual(len(queue), 0)

    def test_metrics_use_episode_denominator(self):
        row = dict(success=1, spl=0.75, ndtw=0.8, oracle_success=1,
                   distance_to_goal=1.0, steps_taken=4, path_length=2)
        result = summarize({"1": row, "2": dict(row, success=0, spl=0)})
        self.assertEqual(result["SR_percent"], 50)
        self.assertEqual(result["SPL_percent"], 37.5)
        for invalid in ({"1": dict(row, success=0.1)}, {"1": dict(row, ndtw=float("nan"))}, {}):
            with self.assertRaises(ValueError):
                summarize(invalid)


class SyntheticEnv:
    def __init__(self):
        self.episode = SimpleNamespace(episode_id="7", instruction=SimpleNamespace(instruction_text="Turn."))
        self.closed = False

    def reset(self):
        self.actions = []
        self.done = False
        return {"rgb": np.zeros((2, 2, 3), dtype=np.uint8)}

    def step(self, action):
        self.actions.append(action)
        self.done = action == 0
        return {"rgb": np.zeros((2, 2, 3), dtype=np.uint8)}

    def pose(self):
        n = len(self.actions)
        return {"position": [0, 0, -0.25 * min(20, n)], "yaw_deg": -15 * max(n - 20, 0)}

    def metrics(self):
        return dict(success=0, spl=0, ndtw=0.2, distance_to_goal=4.2, oracle_success=0, path_length=5)

    def close(self):
        self.closed = True


class EvaluationTests(unittest.TestCase):
    def fixture(self, root, dataset):
        cfg = config(dataset)
        folder = root / "datasets" / cfg["folder"] / cfg["split"]
        folder.mkdir(parents=True)
        instruction = {"language": "en-US"} if dataset == "rxr" else {}
        ep = dict(episode_id="7", scene_id="mp3d/s/s.glb", instruction=instruction)
        with gzip.open(folder / cfg["annotations"], "wt") as f:
            json.dump({"episodes": [ep]}, f)
        with gzip.open(folder / cfg["ground_truth"], "wt") as f:
            json.dump({"7": {"locations": [[0, 0, 0]]}}, f)
        return cfg

    def test_preflight_distinguishes_annotations_and_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self.fixture(root, "rxr")
            rows, missing = check_data(cfg, root, 1)
            self.assertEqual(len(missing), 2)
            self.assertEqual(rows[0]["episode_id"], "7")
            with self.assertRaises(ValueError):
                check_data(cfg, root, None)

    def test_public_runner_logs_without_intervening(self):
        for dataset in ("r2r", "rxr"):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg = self.fixture(root, dataset)
                out = root / "out"
                for name in ("scene_datasets/mp3d/s/s.glb", "scene_datasets/mp3d/s/s.navmesh",
                             "llava/model/builder.py", "evaluation/habitat_extensions/config/" + cfg["task"]):
                    (root / name).parent.mkdir(parents=True, exist_ok=True)
                    (root / name).touch()
                env = SyntheticEnv()
                with patch("evaluation.run.make_environment", return_value=env), \
                     patch("evaluation.run.NaVILAPolicy") as policy, patch("sys.path", list(sys.path)), \
                     redirect_stdout(io.StringIO()):
                    policy.return_value.predict.side_effect = [
                        "The action is move forward 500 cm", "The action is turn right 240 degrees", "stop"
                    ]
                    main(["--dataset", dataset, "--data", tmp, "--upstream", tmp,
                          "--model", tmp, "--limit", "1", "--out", str(out)])
                self.assertTrue(env.closed)
                self.assertEqual(env.actions, [1] * 20 + [3] * 16 + [0])
                rows = load_trace(out / "traces/7.jsonl")
                self.assertEqual([r["step"] for r in rows if r["reasons"]], [34])
                self.assertIn("<svg", render_svg(rows))
                summary = json.loads((out / "summary.json").read_text())
                self.assertEqual(summary["model_calls"], 3)
                self.assertEqual(summary["episodes_with_alerts"], 1)
                self.assertEqual(json.loads((out / "run.json").read_text())["intervention"], "none")


if __name__ == "__main__":
    unittest.main()
