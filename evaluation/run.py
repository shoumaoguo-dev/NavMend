"""Evaluate uniform or event-aware sampling with passive deadlock monitoring."""
import argparse
import gzip
import json
from pathlib import Path
import sys

from navmend.datasets import build_manifest
from navmend.navila import NaVILAPolicy
from .episode import run_episode
from .metrics import summarize
from .simulator import make_environment

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def config(name):
    return json.loads((CONFIG_DIR / f"{name}.json").read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def check_data(settings, data, limit):
    folder = data / "datasets" / settings["folder"] / settings["split"]
    rows = build_manifest(settings["dataset"], folder / settings["annotations"], limit)
    if limit is None and len(rows) != settings["episode_count"]:
        raise ValueError(f"Expected {settings['episode_count']} episodes, got {len(rows)}")
    with gzip.open(folder / settings["ground_truth"], "rt", encoding="utf-8") as stream:
        gt = json.load(stream)
    missing = set()
    for row in rows:
        eid = row["episode_id"]
        if eid not in gt or not gt[eid].get("locations"):
            raise ValueError(f"Missing reference locations for {eid}")
        scene = Path(row["scene_id"].removeprefix("data/scene_datasets/"))
        if scene.is_absolute() or ".." in scene.parts or scene.suffix != ".glb":
            raise ValueError(f"Invalid scene path in episode {eid}")
        for filename in (scene, scene.with_suffix(".navmesh")):
            if not (data / "scene_datasets" / filename).is_file():
                missing.add(filename)
    return rows, sorted(missing)


def evaluate(env, policy, manifest, settings, mode, monitor, out):
    (out / "traces").mkdir()
    (out / "episodes").mkdir()
    results = {}
    for index, row in enumerate(manifest, 1):
        eid = row["episode_id"]
        with (out / "traces" / f"{eid}.jsonl").open("x", encoding="utf-8") as trace:
            metrics = run_episode(env, policy, eid, mode, monitor, trace, settings["max_steps"])
        write_json(out / "episodes" / f"{eid}.json", metrics)
        results[eid] = metrics
        print(f"[{index}/{len(manifest)}] {eid}  success={metrics['success']}  "
              f"calls={metrics['model_calls']}  alerts={metrics['alerts']}", flush=True)
    summary = summarize(results)
    write_json(out / "results.json", results)
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("r2r", "rxr"))
    parser.add_argument("--data", type=Path, required=True, help="Root of datasets/ and scene_datasets/")
    parser.add_argument("--history", choices=("ehrs", "uniform"), default="ehrs")
    parser.add_argument("--limit", type=int, help="Select the first N episodes of the fixed manifest")
    parser.add_argument("--dry-run", action="store_true", help="Check annotations and list missing scene assets")
    parser.add_argument("--upstream", type=Path, help="Clean NaVILA checkout")
    parser.add_argument("--model", type=Path, help="Local directory for NaVILA 8B")
    parser.add_argument("--adapter", type=Path, help="Optional compatible R2R LoRA directory")
    parser.add_argument("--out", type=Path, help="New run directory")
    args = parser.parse_args(argv)
    if args.adapter and args.dataset != "r2r":
        parser.error("--adapter is only supported for R2R")
    if not args.dry_run and not (args.upstream and args.model and args.out):
        parser.error("Live evaluation needs --upstream, --model and --out")
    settings = config(args.dataset)
    monitor = config("monitor")
    data = args.data.expanduser().resolve()
    manifest, missing = check_data(settings, data, args.limit)
    metadata = dict(settings=settings, history=args.history, monitor=monitor,
                    intervention="none", selected_episodes=len(manifest),
                    missing_scene_files=len(missing), first_episode=manifest[0]["episode_id"])
    print(json.dumps(metadata, indent=2), flush=True)
    if args.dry_run:
        if missing:
            print("Annotations checked. Live run still needs scene files, including", missing[0])
        return
    if missing:
        parser.error(f"Missing {len(missing)} scene files, including {missing[0]}")
    upstream = args.upstream.expanduser().resolve()
    for name in ("llava/model/builder.py", "evaluation/habitat_extensions/config/" + settings["task"]):
        if not (upstream / name).is_file():
            parser.error(f"Missing NaVILA source file {name}")
    out = args.out.expanduser().resolve()
    if out.exists():
        parser.error("Choose a new --out directory to protect existing results")
    sys.path[:0] = [str(upstream), str(upstream / "evaluation")]
    metadata["checkpoint"] = args.model.name
    metadata["adapter"] = args.adapter.name if args.adapter else None
    policy = NaVILAPolicy(args.model, args.adapter)
    env = make_environment(upstream, data, settings, manifest)
    try:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "run.json", metadata)
        write_json(out / "manifest.json", manifest)
        evaluate(env, policy, manifest, settings, args.history, monitor, out)
    finally:
        env.close()


if __name__ == "__main__":
    main()
