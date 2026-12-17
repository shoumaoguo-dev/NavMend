"""Synthetic annotation fixtures for the public manifest builder."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from navmend.datasets import build_manifest


def episode(eid, scene="a", language=None):
    instruction = {"instruction_text": "Synthetic annotation"}
    if language:
        instruction["language"] = language
    return {"episode_id": eid, "scene_id": scene, "trajectory_id": 42,
            "instruction": instruction, "reference_path": [[0, 0, 0]]}


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def annotations(self, episodes):
        path = self.root / "val_unseen.json.gz"
        path.write_bytes(gzip.compress(json.dumps({"episodes": episodes}).encode()))
        return path

    def test_r2r_keeps_source_order_and_only_selected_fields(self):
        path = self.annotations([episode(8), episode(1), episode(5)])
        self.assertEqual(build_manifest("r2r", path, limit=2), [
            {"episode_id": "8", "scene_id": "a", "trajectory_id": 42},
            {"episode_id": "1", "scene_id": "a", "trajectory_id": 42},
        ])

    def test_rxr_zip_filter_round_robin_and_first_episode(self):
        path = self.annotations([
            episode("1", "a", "en-IN"), episode("2", "b", "en-US"),
            episode("3", "a", "en-US"), episode("4", "b", "en-US"),
            episode("5", "a", "en-US"), episode("739", "b", "en-US"),
        ])
        archive = self.root / "RxR.zip"
        with ZipFile(archive, "w") as z:
            z.writestr("dataset/val_unseen/val_unseen_guide.json.gz", path.read_bytes())
            z.writestr("dataset/val_unseen/val_unseen_guide_gt.json.gz", b"ignored")
        rows = build_manifest("rxr", archive, limit=4)
        self.assertEqual([row["episode_id"] for row in rows], ["739", "3", "2", "5"])
        self.assertTrue(all(row["language"] == "en-US" for row in rows))
        self.assertEqual(rows, build_manifest("rxr", path)[:4])

    def test_duplicate_ids_outside_limit_are_detected(self):
        path = self.annotations([episode(2), episode("2")])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_manifest("r2r", path, limit=1)

    def test_invalid_limits_are_rejected(self):
        path = self.annotations([episode(1)])
        for n in (0, -1, 2):
            with self.subTest(limit=n), self.assertRaisesRegex(ValueError, "limit"):
                build_manifest("r2r", path, limit=n)

    def test_incompatible_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "No matching"):
            build_manifest("rxr", self.annotations([episode(1)]))
        with self.assertRaisesRegex(ValueError, "R2R"):
            build_manifest("r2r", self.annotations([episode(1, language="en-US")]))
        archive = self.root / "ambiguous.zip"
        with ZipFile(archive, "w") as z:
            for part in ("one", "two"):
                z.writestr(f"{part}/val_unseen.json.gz", b"ignored")
        with self.assertRaisesRegex(ValueError, "found 2"):
            build_manifest("r2r", archive)


if __name__ == "__main__":
    unittest.main()
