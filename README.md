# NavMend

**Escaping Deadlocks in Continuous Vision-and-Language Navigation**

[中文说明](README.zh-CN.md) · [Run the demo](#quick-start) · [Evaluation environment](docs/environment.md) · [History selection](navmend/ehrs.py) · [Deadlock detection](navmend/monitor.py)

A turn can reveal the doorway an agent needs to find. Repeated turns in the same spot can also leave it cycling through familiar views. NavMend addresses both cases by choosing which observations to keep and checking whether the agent is still making progress.

This repository provides two **standalone inference-time components**. Both run on a CPU without training or loading a navigation model.

| Component | Input | Output |
| --- | --- | --- |
| Event-aware history retention (EHRS) | RGB observations and executed action labels | Eight ordered frames, including the current view |
| Multi-scale deadlock monitor | Executed actions and post-action poses | An alert with the step, contributing signals and per-window measurements |

The full system integrates these components with [NaVILA](https://github.com/AnjieCheng/NaVILA). The recovery controller, visual history reset, policy integration, training code, checkpoints and benchmark runners are outside this release. The examples reproduce component behavior only.

## Quick start

| Goal | Dependencies |
| --- | --- |
| Run both components, the demo and the tests | [requirements-cpu.txt](requirements-cpu.txt) contains NumPy and Pillow. |
| Inspect the Linux environment used for the full experiments | [requirements.txt](requirements.txt) pins 74 packages. The [setup guide](docs/environment.md) covers CUDA, Habitat and compatibility adjustments. |

Use a fresh Python 3.10 environment for the CPU demo. Run these commands from the repository root.

```bash
python -m pip install -r requirements-cpu.txt
python demo.py
python -m unittest discover -s tests -v
```

The [demo](demo.py) uses synthetic frame IDs and poses. It requires neither Habitat nor benchmark data. The [test suite](tests/test_components.py) includes 13 checks.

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
