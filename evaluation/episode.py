"""Run one instruction. Alerts are logged and never modify the policy queue."""
import json
from collections import deque

from PIL import Image

from navmend import DeadlockMonitor, VisualHistory
from navmend.navila import decode_actions


def run_episode(env, policy, episode_id, mode, monitor_config, trace, max_steps):
    """Use an environment exposing reset(), step(), pose() and metrics()."""
    obs = env.reset()
    if str(env.episode.episode_id) != episode_id:
        raise RuntimeError(f"Expected episode {episode_id}, got {env.episode.episode_id}")
    instruction = env.episode.instruction.instruction_text
    history = VisualHistory(mode)
    monitor = DeadlockMonitor(**monitor_config)
    queue = deque()
    calls = alerts = 0
    for step in range(max_steps):
        frame = Image.fromarray(obs["rgb"]).convert("RGB")
        called = not queue
        if called:
            queue.extend(decode_actions(policy.predict(instruction, history.context(frame))))
            calls += 1
        action = queue.popleft()
        obs = env.step(action)
        history.record(frame, action)
        pose = env.pose()
        terminal = env.done
        event = None if terminal else monitor.update(action, pose)
        if event:
            alerts += 1
        row = {
            "step": step, "action_id": action, **pose, "model_called": called,
            "persistence": monitor.persistence, "terminal": terminal,
            "reasons": event["reasons"] if event else [],
        }
        if event:
            row["features"] = event["features"]
        trace.write(json.dumps(row, allow_nan=False) + "\n")
        if terminal:
            metrics = env.metrics()
            keys = ("success", "spl", "ndtw", "distance_to_goal", "oracle_success", "path_length")
            return {**{key: float(metrics[key]) for key in keys},
                    "steps_taken": step + 1, "model_calls": calls, "alerts": alerts}
    raise RuntimeError("Habitat did not terminate within its configured step limit")
