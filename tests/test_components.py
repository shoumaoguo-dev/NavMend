"""Regression tests for history selection and deadlock alerts."""
import unittest

from PIL import Image

from navmend import DeadlockMonitor, select_frames, select_uniform
from navmend.ehrs import find_turn_event_representatives

FORWARD, LEFT, RIGHT = 1, 2, 3


class HistoryTests(unittest.TestCase):
    def test_one_frame_after_each_turn_sequence(self):
        labels = ["turn left", "turn right", "forward", "turn left", "current"]
        self.assertEqual(find_turn_event_representatives(labels), [2, 4])

    def test_only_two_recent_events_replace_uniform_samples(self):
        frames = list(range(29))
        labels = ["forward"] * 28 + ["current"]
        for index in (1, 12, 22):
            labels[index] = "turn right"
        self.assertEqual(select_frames(frames, labels), [0, 4, 8, 13, 16, 20, 23, 28])

    def test_zero_event_budget_keeps_uniform_sample(self):
        frames = list(range(29))
        labels = ["forward"] * 28 + ["current"]
        labels[12] = "turn left"
        self.assertNotEqual(select_frames(frames, labels), select_uniform(frames))
        self.assertEqual(select_frames(frames, labels, max_turn_events=0),
                         select_uniform(frames))

    def test_short_history_is_left_padded_without_mutating_inputs(self):
        frames = [Image.new("RGB", (2, 1), "white")]
        labels = ["current"]
        result = select_frames(frames, labels, width=2, height=1)
        self.assertEqual(len(frames), 1)
        self.assertEqual(labels, ["current"])
        self.assertEqual([im.getpixel((0, 0)) for im in result],
                         [(0, 0, 0)] * 7 + [(255, 255, 255)])

    def test_misaligned_labels_fall_back_to_uniform(self):
        self.assertEqual(select_frames(list(range(15)), ["turn left"]),
                         [0, 2, 4, 6, 8, 10, 12, 14])

    def test_uniform_reference(self):
        self.assertEqual(select_uniform(list(range(29))), [0, 4, 8, 12, 16, 20, 24, 28])

    def test_no_turns_match_uniform(self):
        frames = list(range(30))
        self.assertEqual(select_frames(frames, ["move forward"] * 29 + ["current"]),
                         select_uniform(frames))


def pose(x=0.0, yaw=0.0):
    return {"position": [x, 0.0, 0.0], "yaw_deg": yaw}


class MonitorTests(unittest.TestCase):
    def test_initial_turns_need_a_forward_action(self):
        monitor = DeadlockMonitor()
        for i in range(50):
            self.assertIsNone(monitor.update(LEFT, pose(yaw=15 * i)))
        self.assertEqual(monitor.persistence, 0)

    def test_default_trigger_counts_steps_once_across_windows(self):
        monitor = DeadlockMonitor()
        self.assertEqual(monitor.window_sizes, (8, 12, 30))
        # Zero-based steps. The first eligible update is step 20.
        self.assertIsNone(monitor.update(FORWARD, pose()))
        for i in range(1, 29):
            self.assertIsNone(monitor.update(RIGHT, pose(yaw=-15 * i)))
            self.assertEqual(monitor.persistence, max(0, i - 19))
        event = monitor.update(RIGHT, pose(yaw=-15 * 29))
        self.assertEqual(event["step"], 29)
        self.assertEqual(monitor.persistence, 10)
        self.assertEqual([f["width"] for f in event["features"]], [8, 12, 30])
        self.assertEqual(event["reasons"], ["loop", "rotation_stagnation", "stagnation"])
        self.assertNotIn("loop", event["features"][0]["reasons"])
        self.assertIn("loop", event["features"][1]["reasons"])

    def test_progress_decreases_persistence_and_floors_it_at_zero(self):
        monitor = DeadlockMonitor(window_sizes=(8,), min_step=0)
        monitor.update(FORWARD, pose())
        for i in range(1, 9):
            monitor.update(LEFT, pose(yaw=i * 15))
        self.assertEqual(monitor.persistence, 2)
        for x, expected in [(0.50, 1), (0.75, 0), (1.00, 0)]:
            monitor.update(FORWARD, pose(x, 120))
            self.assertEqual(monitor.persistence, expected)

    def test_oscillation_across_yaw_wrap_has_little_net_rotation(self):
        monitor = DeadlockMonitor(min_step=0, persistence_steps=1)
        monitor.update(FORWARD, pose(yaw=175))
        for action in [LEFT, RIGHT] * 3 + [LEFT]:
            event = monitor.update(action, pose(yaw=-170 if action == LEFT else 175))
        self.assertEqual(event["reasons"], ["oscillation", "stagnation"])

    def test_rotation_threshold_includes_90_degrees(self):
        for angle in (89, 90):
            with self.subTest(angle=angle):
                monitor = DeadlockMonitor(min_step=0, persistence_steps=1)
                monitor.update(FORWARD, pose())
                monitor.update(FORWARD, pose())
                for i in range(1, 6):
                    monitor.update(LEFT, pose(yaw=15 * i))
                event = monitor.update(LEFT, pose(yaw=angle))
                self.assertEqual(event is not None, angle == 90)

    def test_cooldown_and_recovery_limit_survive_reset(self):
        monitor = DeadlockMonitor(min_step=0, persistence_steps=1)
        events = []
        for step in range(100):
            event = monitor.update(FORWARD, pose())
            if event:
                events.append((step, event["recovery_index"]))
                monitor.reset_after_recovery()
                self.assertFalse(monitor.rows)
                self.assertEqual(monitor.persistence, 0)
        # Stationary forward attempts first satisfy both stagnation and loop at 12.
        self.assertEqual(events, [(11, 1), (41, 2)])


if __name__ == "__main__":
    unittest.main()
