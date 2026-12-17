"""Aggregate episode-keyed VLN-CE metrics, with rates reported in percent."""
import argparse
import json
import math
from pathlib import Path


def summarize(results):
    if not isinstance(results, dict) or not results:
        raise ValueError("Expected a non-empty object keyed by episode ID")
    summary = {"episodes": len(results)}
    for key, name in (("success", "SR_percent"), ("spl", "SPL_percent"),
                      ("oracle_success", "OS_percent"), ("ndtw", "nDTW_percent"),
                      ("distance_to_goal", "NE_m"), ("path_length", "path_length_m"),
                      ("steps_taken", "steps"), ("model_calls", "model_calls"),
                      ("alerts", "alerts")):
        if key in ("alerts", "model_calls") and all(key not in r for r in results.values()):
            continue
        values = []
        for eid, row in results.items():
            v = row.get(key)
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"Invalid or missing {key} in episode {eid}")
            if name.endswith("_percent") and v > 1:
                raise ValueError(f"{key} must lie in [0, 1] in episode {eid}")
            if key in ("success", "oracle_success") and v not in (0, 1):
                raise ValueError(f"{key} must be binary in episode {eid}")
            values.append(v)
        if key == "success":
            summary["successes"] = int(sum(values))
        if key == "alerts":
            summary["episodes_with_alerts"] = sum(v > 0 for v in values)
        scale = 100 if name.endswith("_percent") else 1
        summary[name] = math.fsum(values) * scale / len(values)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Episode-keyed results.json")
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.results.read_text(encoding="utf-8"))), indent=2))
