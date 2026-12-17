"""Build ordered Val-Unseen episode manifests from VLN-CE annotations."""

import argparse
import gzip
import json
from collections import defaultdict, deque
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile


ANNOTATIONS = {
    "r2r": "val_unseen.json.gz",
    "rxr": "val_unseen_guide.json.gz",
}


def _annotations(path, filename):
    if path.suffix.lower() != ".zip":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)

    # Read only the requested annotation file, without extracting the archive.
    with ZipFile(path) as archive:
        matches = [
            info for info in archive.infolist()
            if PurePosixPath(info.filename).name == filename
            and "__MACOSX" not in PurePosixPath(info.filename).parts
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one {filename} in {path}, found {len(matches)}")
        with archive.open(matches[0]) as member, gzip.open(member, "rt", encoding="utf-8") as stream:
            return json.load(stream)


def _rxr_order(rows):
    """Interleave scenes in sorted order and retain the original launcher's first episode."""
    groups = defaultdict(deque)
    for row in rows:
        groups[row["scene_id"]].append(row)
    scenes = sorted(groups)
    ordered = []
    while any(groups.values()):
        for scene in scenes:
            if groups[scene]:
                ordered.append(groups[scene].popleft())
    ordered.sort(key=lambda row: row["episode_id"] != "739")
    return ordered


def build_manifest(dataset: str, path: str | Path, limit: int | None = None) -> list[dict]:
    """Select ordered episode metadata from a Val-Unseen JSON.gz or release ZIP.

    R2R keeps file order. RxR uses the US English guide subset and interleaves
    scenes. Apply the limit after filtering and ordering, even for small runs.
    """
    if dataset not in ANNOTATIONS:
        raise ValueError(f"Unknown dataset {dataset!r}, expected r2r or rxr")
    payload = _annotations(Path(path).expanduser(), ANNOTATIONS[dataset])
    if not isinstance(payload, dict) or not isinstance(payload.get("episodes"), list):
        raise ValueError("Expected a VLN-CE annotation file with an episodes list")
    rows = []
    seen = set()
    for index, ep in enumerate(payload["episodes"]):
        if not isinstance(ep, dict):
            raise ValueError(f"Invalid episode at index {index}")
        instruction = ep.get("instruction")
        language = instruction.get("language") if isinstance(instruction, dict) else None
        if dataset == "rxr" and language != "en-US":
            continue
        if dataset == "r2r" and language:
            raise ValueError("Expected R2R annotations, found language-tagged instructions")
        eid = str(ep.get("episode_id"))
        if not eid.isdecimal() or eid in seen:
            raise ValueError(f"Invalid or duplicate episode ID {eid!r}")
        seen.add(eid)
        scene = ep.get("scene_id")
        if not isinstance(scene, str) or not scene.strip():
            raise ValueError(f"Missing scene ID for episode {eid}")
        row = {"episode_id": eid, "scene_id": scene}
        if "trajectory_id" in ep:
            row["trajectory_id"] = ep["trajectory_id"]
        if dataset == "rxr":
            row["language"] = language
        rows.append(row)
    if not rows:
        raise ValueError(f"No matching {dataset} episodes found")
    if limit is not None and (type(limit) is not int or not 1 <= limit <= len(rows)):
        raise ValueError(f"limit must be an integer between 1 and {len(rows)}")
    if dataset == "rxr":
        rows = _rxr_order(rows)
    return rows[:limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=ANNOTATIONS)
    parser.add_argument("--input", required=True, type=Path, help="Val-Unseen .json.gz or dataset ZIP")
    parser.add_argument("--output", required=True, type=Path, help="New JSON manifest")
    parser.add_argument("--limit", type=int, help="Select the first N eligible episodes")
    args = parser.parse_args()
    try:
        rows = build_manifest(args.dataset, args.input, args.limit)
        output = args.output.expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(rows, stream, indent=2)
            stream.write("\n")
    except (OSError, ValueError, EOFError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(rows)} {args.dataset} episodes to {output}")


if __name__ == "__main__":
    main()
