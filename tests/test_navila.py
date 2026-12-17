"""CPU checks for the NaVILA interface. No model weights or GPU required."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from PIL import Image

from navmend.navila import NaVILAPolicy, decode_actions


class ActionTests(unittest.TestCase):
    def test_units_and_primitive_actions(self):
        for answer, actions in (
            ("move forward 75 cm", [1, 1, 1]),
            ("turn left 30 degrees", [2, 2]),
            ("turn right 90 degrees", [3] * 6),
            ("STOP.", [0]),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(decode_actions("The next action is " + answer), actions)

    def test_rounding_precedence_and_fallbacks(self):
        self.assertEqual(decode_actions("Action is move forward 42 cm"), [1, 1])
        self.assertEqual(decode_actions("Action is turn left 41 degrees"), [2] * 3)
        self.assertEqual(decode_actions("Action is turn left"), [2])
        self.assertEqual(decode_actions("Action is turn right and stop"), [0])
        self.assertEqual(decode_actions("No recognized action"), [1])


class PolicyTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name) / "base"
        self.base.mkdir()
        (self.base / "config.json").touch()
        modules = {name: MagicMock() for name in (
            "torch", "llava.model.builder", "llava.conversation", "llava.mm_utils",
            "llava.constants",
        )}
        patcher = patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.loader = modules["llava.model.builder"].load_pretrained_model
        self.tokenizer = MagicMock(eos_token_id=1)
        self.model = MagicMock()
        self.model.config.num_video_frames = 8
        self.loader.return_value = self.tokenizer, self.model, "processor", 2048
        self.conversation = modules["llava.conversation"].conv_templates["llama_3"].copy()
        self.conversation.roles = ("user", "assistant")
        self.conversation.sep = "<|eot_id|>"
        self.tools = modules["llava.mm_utils"]

    def test_prediction_with_eight_rgb_inputs(self):
        policy = NaVILAPolicy(self.base)
        self.loader.assert_called_once_with(str(self.base), self.base.name, model_base=None)
        frames = [Image.new("RGB", (2, 2), (i, 0, 0)) for i in range(8)]
        self.tokenizer.batch_decode.return_value = [" Action is turn left 30 degrees.<|eot_id|> "]
        text = policy.predict("Go upstairs.", frames)
        self.assertEqual(text, "Action is turn left 30 degrees.")
        self.tools.process_images.assert_called_once_with(frames, "processor", self.model.config)
        prompt = self.conversation.append_message.call_args_list[0].args[1]
        self.assertEqual(prompt.count("<image>"), 8)
        self.assertIn('Your assigned task is: "Go upstairs."', prompt)
        self.assertFalse(self.model.generate.call_args.kwargs["do_sample"])
        self.assertEqual(self.model.generate.call_args.kwargs["max_new_tokens"], 32)

    def test_invalid_frames_do_not_reach_the_model(self):
        policy = NaVILAPolicy(self.base)
        for frames in ([], [Image.new("L", (1, 1))] * 8):
            with self.assertRaises(ValueError):
                policy.predict("Go upstairs.", frames)
        self.model.generate.assert_not_called()

    def test_adapter_is_loaded_with_the_supplied_base(self):
        adapter = self.base.parent / "lora-eval"
        adapter.mkdir()
        with self.assertRaises(FileNotFoundError):
            NaVILAPolicy(self.base, adapter)
        self.loader.assert_not_called()
        for file in ("config.json", "adapter_config.json", "adapter_model.safetensors",
                     "non_lora_trainables.bin"):
            (adapter / file).touch()
        NaVILAPolicy(self.base, adapter)
        self.loader.assert_called_once_with(str(adapter), adapter.name, model_base=str(self.base))
