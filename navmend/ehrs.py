"""NavMend history selection, adapted from the NaVILA uniform frame sampler.

This standalone version removes the trainer dependencies and adds post-turn
frame selection. See NOTICE.md for upstream attribution.
"""
import copy

import numpy as np
from PIL import Image


def sample_and_pad_images(images, num_frames=8, width=512, height=512):
    """Return a uniform history sample followed by the current observation."""
    frames = copy.deepcopy(images)
    while len(frames) < num_frames:
        frames.insert(0, Image.new("RGB", (width, height), color=(0, 0, 0)))
    latest_frame = frames[-1]
    sampled_indices = np.linspace(
        0, len(frames) - 1,
        num=num_frames - 1,
        endpoint=False,
        dtype=int,
    )
    sampled_frames = [frames[i] for i in sampled_indices] + [latest_frame]
    return sampled_frames


def is_turn_action(action_text):
    action_text = str(action_text).lower()
    return ("turn left" in action_text) or ("turn right" in action_text)


def find_turn_event_representatives(actions):
    reps = []
    in_turn = False
    last_turn_idx = None

    for i, act in enumerate(actions):
        if is_turn_action(act):
            in_turn = True
            last_turn_idx = i
        else:
            if in_turn and last_turn_idx is not None:
                reps.append(min(last_turn_idx + 1, len(actions) - 1))
            in_turn = False
            last_turn_idx = None

    if in_turn and last_turn_idx is not None:
        reps.append(min(last_turn_idx + 1, len(actions) - 1))

    out = []
    for idx in reps:
        if idx not in out:
            out.append(idx)
    return out


def sample_and_pad_images_event_balanced(
    images,
    actions=None,
    num_frames=8,
    width=512,
    height=512,
    max_turn_events=2,
    debug=False,
):
    """Select from a chronological list of images and aligned action labels.

    Each history entry pairs the pre-action RGB view with its action string.
    Append the latest frame and the label "current" before calling. The
    reference setting uses eight input frames and up to two turn events.
    Set max_turn_events=0 to disable event replacement.
    Pass the frame size for black padding when a history is short.
    """
    if actions is None or len(actions) != len(images):
        if debug:
            print("[EventBalancedSampling] fallback to uniform")
        return sample_and_pad_images(images, num_frames=num_frames, width=width, height=height)

    frames = copy.deepcopy(images)
    actions = copy.deepcopy(actions)
    original_len = len(frames)

    while len(frames) < num_frames:
        frames.insert(0, Image.new("RGB", (width, height), color=(0, 0, 0)))
        actions.insert(0, "padding")

    n = len(frames)
    latest_idx = n - 1

    uniform_indices = list(np.linspace(
        0, n - 1,
        num=num_frames - 1,
        endpoint=False,
        dtype=int,
    ))

    selected = set(int(i) for i in uniform_indices)
    selected.add(latest_idx)

    protected = {0, latest_idx}
    if n >= 2:
        protected.add(n - 2)

    turn_reps = find_turn_event_representatives(actions)
    turn_reps = [idx for idx in turn_reps if 0 <= idx < n]
    recent_turn_reps = turn_reps[-max_turn_events:] if max_turn_events > 0 else []

    for rep in recent_turn_reps:
        if rep in selected:
            continue

        replace_candidates = sorted([
            idx for idx in selected
            if idx not in protected and idx not in recent_turn_reps
        ])

        if replace_candidates:
            replace_idx = min(replace_candidates, key=lambda x: abs(x - rep))
            selected.remove(replace_idx)
            selected.add(rep)

    if len(selected) < num_frames:
        for idx in uniform_indices:
            idx = int(idx)
            if idx not in selected:
                selected.add(idx)
            if len(selected) >= num_frames:
                break

    if len(selected) < num_frames:
        for idx in range(n):
            if idx not in selected:
                selected.add(idx)
            if len(selected) >= num_frames:
                break

    if len(selected) > num_frames:
        others = sorted(idx for idx in selected if idx not in protected)
        keep_others = others[-max(num_frames - len(protected), 0):]
        selected = set(protected) | set(keep_others)

    selected_indices = sorted(selected)[:num_frames]
    sampled_frames = [frames[i] for i in selected_indices]

    while len(sampled_frames) < num_frames:
        sampled_frames.insert(0, Image.new("RGB", (width, height), color=(0, 0, 0)))

    if debug:
        print(
            f"[EventBalancedSampling] original_len={original_len}, padded_len={n}, "
            f"uniform_indices={list(map(int, uniform_indices)) + [latest_idx]}, "
            f"turn_reps={turn_reps}, recent_turn_reps={recent_turn_reps}, "
            f"selected_indices={selected_indices}, final_num_frames={len(sampled_frames)}"
        )

    return sampled_frames
