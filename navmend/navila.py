"""Eight-view RGB policy and action decoding for VLN-CE.

Adapted from NaVILA's evaluation/vlnce_baselines/navila_trainer.py at
76b98f233dd0fff05dfcd69435eec6740febff9d. The public interface separates
prompting and action decoding from Habitat and supports a local LoRA adapter.
See NOTICE.md and licenses/NaVILA-Apache-2.0.txt.
"""

from __future__ import annotations

import re
from pathlib import Path

from PIL import Image


def decode_actions(text: str) -> list[int]:
    """Expand a NaVILA answer into primitive actions in execution order.

    The evaluator detects 'is move forward', 'is turn left' and 'is turn
    right'. Unrecognized answers fall back to one forward step. A stop takes
    priority. Each move covers 25 cm and each turn spans 15 degrees.
    """
    if re.search(r"\bstop\b", text, re.IGNORECASE):
        return [0]
    for action, verb, unit, stride in (
        (1, "move forward", "cm", 25),
        (2, "turn left", "degree", 15),
        (3, "turn right", "degree", 15),
    ):
        if not re.search(rf"\bis {verb}\b", text, re.IGNORECASE):
            continue
        # Keep the reference evaluator's case-sensitive magnitude parser.
        match = re.search(rf"{verb} (\d+) {unit}", text)
        amount = int(match.group(1)) if match else stride
        if amount % stride:
            amount = min((stride, 2 * stride, 3 * stride), key=lambda x: abs(x - amount))
        # An action is always executed once. VLN-CE ends after at most 500 steps.
        return [action] * max(1, min(500, amount // stride))
    return [1]


class NaVILAPolicy:
    """Load the local eight-frame checkpoint in a NaVILA CUDA environment."""

    def __init__(self, model: Path, adapter: Path | None = None):
        base = Path(model).expanduser().absolute()
        target = Path(adapter).expanduser().absolute() if adapter is not None else base
        if "lora" in base.name.lower():
            raise ValueError("Pass the base checkpoint as model and the LoRA directory as adapter.")
        needed = [base / "config.json"]
        if adapter is not None:
            if "lora" not in target.name.lower():
                raise ValueError("NaVILA requires 'lora' in the adapter directory name.")
            needed += [target / name for name in (
                "config.json", "adapter_config.json", "adapter_model.safetensors",
                "non_lora_trainables.bin",
            )]
        for path in needed:
            if not path.is_file():
                raise FileNotFoundError(path)

        import torch
        from llava.model.builder import load_pretrained_model

        if not torch.cuda.is_available():
            raise RuntimeError("NaVILA inference requires CUDA.")
        self.tokenizer, self.model, self.processor, _ = load_pretrained_model(
            str(target), target.name, model_base=str(base) if adapter is not None else None
        )
        if self.processor is None or self.model.config.num_video_frames != 8:
            raise ValueError("Expected a multimodal NaVILA checkpoint with eight video frames.")

    def predict(self, instruction: str, frames: list[Image.Image]) -> str:
        """Given seven history slots followed by the current RGB view, return text."""
        if len(frames) != 8:
            raise ValueError("Expected seven history slots plus the current observation.")
        if any(not isinstance(image, Image.Image) or image.mode != "RGB" for image in frames):
            raise ValueError("All frames must be RGB PIL images.")

        import torch
        from llava.constants import IMAGE_TOKEN_INDEX
        from llava.conversation import SeparatorStyle, conv_templates
        from llava.mm_utils import KeywordsStoppingCriteria, process_images, tokenizer_image_token

        history = "<image>\n" * (len(frames) - 1)
        question = (
            "Imagine you are a robot programmed for navigation tasks. You have been given a video "
            f'of historical observations {history}, and current observation <image>\n. Your assigned task is: "{instruction}" '
            "Analyze this series of images to decide your next action, which could be turning left or right by a specific "
            "degree, moving forward a certain distance, or stop if the task is completed."
        )
        conversation = conv_templates["llama_3"].copy()
        conversation.append_message(conversation.roles[0], question)
        conversation.append_message(conversation.roles[1], None)
        stop = conversation.sep2 if conversation.sep_style == SeparatorStyle.TWO else conversation.sep
        with torch.inference_mode():
            images = process_images(frames, self.processor, self.model.config).to(
                self.model.device, dtype=torch.float16
            )
            tokens = tokenizer_image_token(
                conversation.get_prompt(), self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
            ).unsqueeze(0).cuda()
            criteria = KeywordsStoppingCriteria([stop], self.tokenizer, tokens)
            output = self.model.generate(
                tokens, images=images.half().cuda(), do_sample=False, temperature=0.0,
                max_new_tokens=32, use_cache=True, stopping_criteria=[criteria],
                pad_token_id=self.tokenizer.eos_token_id,
            )
        answer = self.tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()
        return answer.removesuffix(stop).strip()
