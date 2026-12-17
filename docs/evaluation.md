# R2R-CE and RxR-CE evaluation

[Overview](../README.md) · [中文说明](../README.zh-CN.md) · [Environment](environment.md) · [Run code](../evaluation/run.py)

The public runner compares **uniform** and **event-aware** history selection under the same policy. Both modes record passive alerts. A warning leaves pending actions and visual memory unchanged. The runner saves `intervention: none` in its run metadata. The paper's automatic recovery and memory rebuilding are outside this release.

## 1. Prepare Val-Unseen data

Obtain the [VLN-CE annotations](https://github.com/jacobkrantz/VLN-CE) and licensed [Matterport3D scenes](https://niessner.github.io/Matterport/) separately. Run commands from the NavMend repository root. Set `DATA` to the directory containing the following folders. Only the selected benchmark is required.

```text
datasets/
  R2R_VLNCE_v1-3_preprocessed/val_unseen/
    val_unseen.json.gz
    val_unseen_gt.json.gz
  RxR_VLNCE_v0/val_unseen/
    val_unseen_guide.json.gz
    val_unseen_guide_gt.json.gz
scene_datasets/mp3d/<scene>/
  <scene>.glb
  <scene>.navmesh
```

The manifest tool accepts the original dataset ZIP or the corresponding annotation JSON.gz. It writes ordered episode IDs and scene metadata without instruction text. Keep the output outside the input dataset. It will not overwrite an existing manifest.

```bash
DATA=/path/to/vlnce-data
python -m navmend.datasets --dataset r2r --input /path/to/R2R_VLNCE_v1-3_preprocessed.zip --output runs/r2r.json
python -m navmend.datasets --dataset rxr --input /path/to/RxR_VLNCE_v0.zip --output runs/rxr.json
python -m evaluation.run --dataset r2r --data "$DATA" --dry-run
python -m evaluation.run --dataset rxr --data "$DATA" --dry-run
```

The launcher builds the same list directly from the annotations. R2R keeps file order. RxR selects en-US guide instructions and interleaves scenes using the reference launcher order. `--limit N` takes the first N rows after ordering. Without a limit, preflight checks 1,839 R2R or 1,223 RxR entries. It checks reference locations for each selected ID and reports missing scene files. Live runs require both scene files. Preflight uses the CPU dependencies and skips model and simulator loading.

## 2. Run the public evaluation

Prepare a Linux CUDA environment using the [setup guide](environment.md). Use a local [NaVILA checkpoint](https://huggingface.co/a8cheng/navila-llama3-8b-8f) and a clean checkout of the indicated revision. The runner imports the source from that checkout and leaves it unchanged. Start with a one-episode smoke test.

```bash
git clone https://github.com/AnjieCheng/NaVILA.git ../NaVILA
git -C ../NaVILA checkout 76b98f233dd0fff05dfcd69435eec6740febff9d
BASE=/path/to/navila-llama3-8b-8f
python -m evaluation.run --dataset r2r --upstream ../NaVILA --model "$BASE" \
  --data "$DATA" --history ehrs --limit 1 --out runs/r2r-smoke
python -m evaluation.run --dataset rxr --upstream ../NaVILA --model "$BASE" \
  --data "$DATA" --history ehrs --limit 1 --out runs/rxr-smoke
```

For a paired comparison, repeat each command with `--history uniform` and a fresh `--out` directory. Keep the same source revision, checkpoint, episode limit and dataset. Omit `--limit` for the full selected split. An optional `--adapter` for R2R accepts a compatible local directory with `lora` in its name containing `config.json`, `adapter_config.json`, `adapter_model.safetensors` and `non_lora_trainables.bin`. No adapter weights are distributed.

Both tasks use a 500-action cap, 3 m success distance, 25 cm forward step and 15° turn. The model sees only RGB and instruction text. The monitor reads simulator ground-truth position and heading after each nonterminal action. The upstream simulator also configures depth. Depth and pose do not enter the model prompt. See the [R2R](../configs/r2r.json), [RxR](../configs/rxr.json) and [monitor](../configs/monitor.json) settings.

The public runner uses one environment and one model process per invocation. The historical RxR evaluation launched a fresh process for each episode. The timing of these runs is not directly comparable. CPU tests cover both tasks with simulated policy and environment responses. Full GPU navigation with this standalone runner remains unverified.

## 3. Inspect the output

```bash
python -m evaluation.metrics runs/r2r-smoke/results.json
python -m navmend.visualize --input runs/r2r-smoke/traces/1.jsonl --output runs/r2r-smoke/trace.svg
```

Use an ID from `manifest.json` when selecting a trace. Each JSONL record pairs a primitive action with its **post-action** position and yaw, model-call flag, persistence count and alert reasons. Terminal steps are logged with the previous count and are excluded from detection. Indices start at zero. Default alerts are capped at two per episode with a 30-step cooldown. The heading plot unwraps successive angles.

Each completed episode produces `episodes/<id>.json`. A completed run adds `results.json` and `summary.json`. The summary averages all episodes, including failures. SR, SPL, oracle success and nDTW are percentages. NE and path length use metres. Steps, calls and alerts are means per episode. `episodes_with_alerts` counts distinct flagged episodes. A failed run leaves intermediate files for inspection. Use a fresh output directory for a retry.

## 4. Use the partial recovery interface

```python
from navmend import RecoveryQueue

queue = RecoveryQueue()
queue.load([2, 1])  # Caller-chosen example: turn left once, then move forward.
assert queue.next_action(episode_over=False) == 2
assert queue.next_action(episode_over=False) == 1
assert queue.next_action(episode_over=True) is None
```

The queue validates and dispatches a plan supplied by the caller. An episode boundary cancels pending actions. `VisualHistory.record` stores a pre-action RGB frame and its actual action ID. `context` samples the next model input, and `clear` explicitly discards the buffer. These interfaces leave intervention decisions and post-alert history reconstruction to the caller.
