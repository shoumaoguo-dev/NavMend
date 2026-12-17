"""Per-episode RGB history for the public, observation-only evaluator."""
from PIL import Image

from .ehrs import sample_and_pad_images, sample_and_pad_images_event_balanced

ACTION_LABELS = ("stop", "move forward", "turn left", "turn right")


class VisualHistory:
    """Keep action labels aligned with their pre-action frames.

    The frame budget applies to the model input. All observations remain
    available for sampling until the episode ends or the caller clears them.
    """

    def __init__(self, mode="ehrs", num_frames=8, max_turn_events=2):
        if mode not in ("ehrs", "uniform"):
            raise ValueError("Unknown history mode")
        if num_frames < 1 or max_turn_events < 0:
            raise ValueError("Invalid frame or turn-event budget")
        self.mode = mode
        self.num_frames = num_frames
        self.max_turn_events = max_turn_events
        self._frames = []
        self._labels = []

    def __len__(self):
        return len(self._frames)

    def record(self, frame: Image.Image, action_id: int):
        if action_id not in range(len(ACTION_LABELS)):
            raise ValueError(f"Unknown action {action_id}")
        self._frames.append(frame.convert("RGB"))
        self._labels.append(ACTION_LABELS[action_id])

    def clear(self):
        self._frames.clear()
        self._labels.clear()

    def context(self, current: Image.Image) -> list[Image.Image]:
        """Choose indices first to avoid copying every historical image."""
        current = current.convert("RGB")
        frames = self._frames + [current]
        indices = list(range(len(frames)))
        options = dict(num_frames=self.num_frames, width=current.width, height=current.height)
        if self.mode == "uniform":
            selected = sample_and_pad_images(indices, **options)
        else:
            selected = sample_and_pad_images_event_balanced(
                indices, self._labels + ["current"],
                max_turn_events=self.max_turn_events, **options,
            )
        # The selector returns black PIL images in the left-padding slots.
        return [item if isinstance(item, Image.Image) else frames[item].copy()
                for item in selected]
