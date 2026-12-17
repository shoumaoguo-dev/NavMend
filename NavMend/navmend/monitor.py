"""Multi-scale deadlock detection from executed actions and simulator poses."""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, Iterable, List, Optional


def _distance(a: Iterable[float], b: Iterable[float]) -> float:
    aa, bb = list(a), list(b)
    return math.hypot(float(aa[0]) - float(bb[0]), float(aa[2]) - float(bb[2]))


def _wrap_deg(value: float) -> float:
    return (value + 180.0) % 360.0 - 180.0


class DeadlockMonitor:
    """Emit an event when sustained evidence warrants intervention."""

    def __init__(
        self,
        window_sizes=(8, 12, 30),
        min_step: int = 20,
        persistence_steps: int = 10,
        cooldown_steps: int = 30,
        max_recoveries: int = 2,
    ) -> None:
        self.window_sizes = tuple(int(x) for x in window_sizes)
        self.min_step = int(min_step)
        self.persistence_steps = int(persistence_steps)
        self.cooldown_steps = int(cooldown_steps)
        self.max_recoveries = int(max_recoveries)
        self.rows: Deque[Dict[str, Any]] = deque(maxlen=max(self.window_sizes) + 8)
        self.step = -1
        self.persistence = 0
        self.last_trigger_step = -10**9
        self.recovery_count = 0

    def _features(self, width: int) -> Dict[str, Any]:
        rows = list(self.rows)[-width:]
        actions = [int(row["action_id"]) for row in rows]
        positions = [(i, row["position"]) for i, row in enumerate(rows) if row["position"] is not None]
        displacement = 0.0
        path_length = 0.0
        if len(positions) >= 2:
            displacement = _distance(positions[0][1], positions[-1][1])
            path_length = sum(_distance(a[1], b[1]) for a, b in zip(positions, positions[1:]))

        revisit_count = 0
        for i, current in positions:
            for j, previous in positions:
                if i - j >= 8 and _distance(current, previous) < 0.30:
                    revisit_count += 1
                    break

        turn_signs = [1 if action == 3 else -1 for action in actions if action in (2, 3)]
        sign_changes = sum(a != b for a, b in zip(turn_signs, turn_signs[1:]))
        turn_pairs = max(0, len(turn_signs) - 1)
        alternating_ratio = sign_changes / turn_pairs if turn_pairs else 0.0
        turn_count = sum(action in (2, 3) for action in actions)
        forward_count = sum(action == 1 for action in actions)
        stop_count = sum(action == 0 for action in actions)
        net_yaw = abs(sum(float(row["yaw_delta"]) for row in rows))

        reasons: List[str] = []
        stagnation = (
            displacement < 0.50
            and (path_length < 0.50 or forward_count <= 1)
            and stop_count == 0
        )
        oscillation = (
            turn_count >= 4
            and sign_changes >= 3
            and alternating_ratio >= 0.60
            and displacement < 0.50
        )
        loop = revisit_count >= 2 and displacement < 0.50
        rotation_stagnation = turn_count >= 6 and net_yaw >= 90.0 and displacement < 0.50
        if stagnation:
            reasons.append("stagnation")
        if oscillation:
            reasons.append("oscillation")
        if loop:
            reasons.append("loop")
        if rotation_stagnation:
            reasons.append("rotation_stagnation")
        return {
            "width": width,
            "displacement": displacement,
            "path_length": path_length,
            "turn_count": turn_count,
            "forward_count": forward_count,
            "revisit_count": revisit_count,
            "sign_changes": sign_changes,
            "reasons": reasons,
        }

    def update(self, action_id: int, pose: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Accept a completed action and its post-action pose.

        Use a fresh monitor for each episode. Pass position as [x, y, z]
        in metres and yaw_deg in degrees. The return value is either None
        or an event containing a zero-based step, reasons and window features.
        """
        self.step += 1
        position = None
        yaw = None
        if isinstance(pose, dict):
            position = pose.get("position")
            try:
                yaw = float(pose.get("yaw_deg"))
            except (TypeError, ValueError):
                yaw = None
        previous_yaw = self.rows[-1].get("yaw") if self.rows else None
        yaw_delta = 0.0 if yaw is None or previous_yaw is None else _wrap_deg(yaw - previous_yaw)
        self.rows.append({"action_id": int(action_id), "position": position, "yaw": yaw, "yaw_delta": yaw_delta})

        if self.step < self.min_step or len(self.rows) < 8:
            return None
        if self.step - self.last_trigger_step < self.cooldown_steps:
            return None
        # Ignore a pure initial orientation phase.  A forward action must have
        # occurred before an online recovery is allowed.
        if not any(int(row["action_id"]) == 1 for row in self.rows):
            return None

        features = [self._features(width) for width in self.window_sizes if len(self.rows) >= width]
        reasons = sorted({reason for feature in features for reason in feature["reasons"]})
        multi_factor = len(reasons) >= 2
        self.persistence = self.persistence + 1 if multi_factor else max(0, self.persistence - 1)
        if (
            multi_factor
            and self.persistence >= self.persistence_steps
            and self.recovery_count < self.max_recoveries
        ):
            self.last_trigger_step = self.step
            self.recovery_count += 1
            return {
                "step": self.step,
                "reasons": reasons,
                "features": features,
                "recovery_index": self.recovery_count,
            }
        return None

    def reset_after_recovery(self) -> None:
        """Clear motion evidence while preserving cooldown and trigger count."""
        self.rows.clear()
        self.persistence = 0
