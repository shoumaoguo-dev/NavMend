"""Execution side of a caller-supplied local maneuver.

No direction selection, trigger-to-plan mapping or history rebuilding is
performed here. The public benchmark runner records alerts without intervening.
"""
from collections import deque
from collections.abc import Iterable


class RecoveryQueue:
    """Dispatch validated primitive actions one at a time.

    The caller owns the simulator. Pass its terminal flag before requesting
    another action so a truncated maneuver cannot leak into a new episode.
    """

    def __init__(self):
        self._pending = deque()

    def __len__(self):
        return len(self._pending)

    def load(self, actions: Iterable[int]):
        plan = list(actions)
        if not plan or any(type(a) is not int or a not in (1, 2, 3) for a in plan):
            raise ValueError("Provide forward (1), left (2) or right (3) actions")
        if self._pending:
            raise RuntimeError("Cancel the active maneuver before replacing it")
        self._pending.extend(plan)

    def cancel(self):
        self._pending.clear()

    def next_action(self, *, episode_over: bool) -> int | None:
        if episode_over:
            self.cancel()
        return self._pending.popleft() if self._pending else None
