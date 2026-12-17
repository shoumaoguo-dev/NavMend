"""Two synthetic checks of the public NavMend components."""
from math import cos, radians, sin

from navmend import DeadlockMonitor, select_frames, select_uniform


def history_demo():
    # IDs stand in for RGB frames. The last entry is the current observation.
    frames = list(range(29))
    labels = ["move forward"] * 28 + ["current"]
    for step in (1, 12, 22):
        labels[step] = "turn right"
    print("Uniform   ", select_uniform(frames))
    print("EHRS      ", select_frames(frames, labels))


def monitor_demo():
    # Same 20-step approach, followed by a short turn or a long rotation.
    for n_turns in (4, 16):
        monitor = DeadlockMonitor()
        x, z, yaw = 0.0, 0.0, 0.0
        print(f"\nPlan: 20 forward steps, then {n_turns} right turns")
        for step in range(36):
            turning = 20 <= step < 20 + n_turns
            if turning:
                yaw -= 15.0
            else:
                x -= 0.25 * sin(radians(yaw))
                z -= 0.25 * cos(radians(yaw))
            pose = {"position": [x, 0.0, z], "yaw_deg": yaw}
            event = monitor.update(3 if turning else 1, pose)
            if step in (23, 25, 30, 33, 34) or event:
                print(f"step {step:2d}   evidence count {monitor.persistence:2d}")
            if event:
                print("Alert at step", event["step"], "|", ", ".join(event["reasons"]))
                break
        else:
            print("No alert")


if __name__ == "__main__":
    history_demo()
    monitor_demo()
