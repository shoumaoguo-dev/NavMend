# NavMend

**Escaping Deadlocks in Continuous Vision-and-Language Navigation**

[中文说明](README.zh-CN.md) · [Run the demo](#quick-start) · [Evaluation environment](docs/environment.md) · [History selection](navmend/ehrs.py) · [Deadlock detection](navmend/monitor.py)

A turn can reveal the doorway an agent needs to find. Repeated turns in the same spot can also leave it cycling through familiar views. NavMend addresses both cases by choosing which observations to keep and checking whether the agent is still making progress.

The public release supports **R2R-CE and RxR-CE evaluation** with either uniform or event-aware history selection. Both modes record deadlock alerts without overriding the policy's actions. The [evaluation guide](docs/evaluation.md) covers input data, the NaVILA checkout and paired runs.

| Code | What it does |
| --- | --- |
| [History selection](navmend/ehrs.py) · [Visual memory](navmend/memory.py) | Pairs pre-action views with actions and selects eight RGB views including the current frame |
| [Deadlock detection](navmend/monitor.py) · [Recovery queue](navmend/recovery.py) | Combines motion evidence across time scales and provides a separate executor for caller-supplied maneuvers |
| [NaVILA interface](navmend/navila.py) | Loads an external checkpoint, builds the multimodal prompt and decodes primitive actions |
| [Data preparation](navmend/datasets.py) · [Configs](configs/) | Selects ordered Val-Unseen episodes and specifies the experiment settings |
| [Run evaluation](evaluation/run.py) · [Episode loop](evaluation/episode.py) · [Simulator](evaluation/simulator.py) | Executes actions in Habitat and logs post-action pose and alert information |
| [Metrics](evaluation/metrics.py) · [Visualization](navmend/visualize.py) | Summarizes episode results and renders a trajectory, heading and evidence timeline as SVG |

The automatic recovery policy, post-alert memory reconstruction, training code, data and model weights are outside this release. The public runner measures the selected sampling policy with passive monitoring. It cannot reproduce the full recovery results below.

## Quick start

| Goal | Dependencies |
| --- | --- |
| Run the CPU demo, data checks and tests | [requirements-cpu.txt](requirements-cpu.txt) contains NumPy and Pillow. |
| Inspect the Linux environment used for the full experiments | [requirements.txt](requirements.txt) pins 74 packages. The [setup guide](docs/environment.md) covers CUDA, Habitat and compatibility adjustments. |

Use a fresh Python 3.10 environment for the CPU demo. Run these commands from the repository root.

```bash
python -m pip install -r requirements-cpu.txt
python demo.py
python -m navmend.visualize --demo --output outputs/trace.svg
python -m unittest discover -s tests -v
```

The [demo](demo.py) uses synthetic frame IDs and poses. It requires neither Habitat nor benchmark data. The [test suite](tests/) includes 32 checks.

### Which views survive an eight-frame budget?

The first example has 29 observations numbered 0–28. The agent turns at steps 1, 12 and 22. EHRS gives priority to the first view after each of the two most recent turns. In this example, frames **13** and **23** replace nearby uniform samples. Both methods retain the current observation, frame 28.

```text
Uniform    [0, 4, 8, 12, 16, 20, 24, 28]
EHRS       [0, 4, 8, 13, 16, 20, 23, 28]
```

### When does a turn become a deadlock?

The second example starts with 20 forward steps. Both traces then turn right in 15° increments. One resumes moving after four turns. The other keeps rotating in place.

| Step (zero-based) | Short turn, then forward | Continued rotation |
| ---: | ---: | ---: |
| 23 | 0 | 0 |
| 25 | 0 | 1 |
| 30 | 0 | 6 |
| 33 | 0 | 9 |
| 34 | 0 | **10 · alert** |

The numbers are persistence counts. By default, counting starts no earlier than step 20 and requires at least one forward action in the motion buffer. The monitor pools distinct signals across the available 8-, 12- and 30-step windows. On each eligible step, two or more signal types increase the count by one. Otherwise it decreases by one, down to zero. The same signal in multiple windows counts only once. In this trace the count first reaches the alert threshold at step 34. Other trajectories can trigger at different steps.

![Synthetic rotation trace with a deadlock alert](docs/rotation-demo.svg)

## Evaluate on VLN-CE

Use the [evaluation guide](docs/evaluation.md) for licensed assets and the [environment guide](docs/environment.md) for the GPU stack. With extracted annotations and reference trajectories, a CPU preflight can already check episode coverage and report missing scene files.

```bash
python -m evaluation.run --dataset r2r --data /path/to/vlnce-data --dry-run
python -m evaluation.run --dataset rxr --data /path/to/vlnce-data --dry-run
```

## Use the components

```python
from navmend import DeadlockMonitor, select_frames

# Integer IDs stand in for RGB images in this example.
frames = list(range(29))
labels = ["move forward"] * 28 + ["current"]
for step in (1, 12, 22):
    labels[step] = "turn right"
print(select_frames(frames, labels))

monitor = DeadlockMonitor()
pose = {"position": [0.0, 0.0, -0.25], "yaw_deg": 0.0}
event = monitor.update(1, pose)
assert event is None
```

- **Frames.** Pair each historical image with the action taken immediately after observing it. Append the current image and the label `"current"`. Short histories receive black frames on the left. Missing or misaligned labels select the uniform fallback.
- **Turn events.** Use text containing `turn left` or `turn right`, ignoring case. A continuous run of turns forms one event. The candidate is the first view after the run. By default, EHRS considers the two most recent events. Pass `max_turn_events=0` to keep the uniform sample.
- **Poses.** Create one monitor per episode. Call `update` after each nonterminal action with position `[x, y, z]` in metres and yaw in degrees. The horizontal plane is x–z. Action IDs are 1 for forward, 2 for left and 3 for right. Pass a valid pose at every step. Missing positions can look like zero displacement. The full evaluation used Habitat ground-truth poses for the monitor.
- **Alerts.** Inspect `event["reasons"]` and `event["features"]` when the return value is nonempty. If an external controller intervenes, call `reset_after_recovery()` to clear motion evidence while preserving the cooldown and trigger count.

## Full-system results

These archived Val-Unseen scores describe the complete navigation experiments. Running the examples above cannot reproduce these scores.

| Dataset | Successful episodes | SR (%) | SPL (%) | Navigation weights |
| --- | ---: | ---: | ---: | --- |
| R2R-CE | 1,117 / 1,839 | 60.74 | 54.09 | NaVILA 8B with R2R LoRA and an adapted multimodal projector |
| RxR-CE | 650 / 1,223 | 53.15 | 45.67 | Official NaVILA 8B |

SR measures success rate. SPL weights successful episodes by path efficiency. The RxR-CE run covered the 1,223 US English guide instructions. Its baseline used the same weights. The R2R-CE run also changed the weights, so its comparison with the original base cannot isolate the contribution of the inference modules.

See [NOTICE.md](NOTICE.md) for attribution and upstream licensing.
