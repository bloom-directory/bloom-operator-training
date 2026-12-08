import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from quantization import adapter_uses_nf4, save_nf4_config, nf4_load_kwargs, inference_base


class BaseFormat(unittest.TestCase):
    def test_adapter_base_is_inferred_and_mismatch_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter_config.json"
            path.write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-Coder-3B-Instruct"}))
            self.assertEqual(inference_base(None, directory), "Qwen/Qwen2.5-Coder-3B-Instruct")
            with self.assertRaisesRegex(ValueError, "disagrees"):
                inference_base("Qwen/Qwen3-0.6B", directory)
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "does not declare"):
                inference_base(None, directory)

    def test_adapter_roundtrip_and_legacy_default(self):
        self.assertFalse(adapter_uses_nf4(None))
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(adapter_uses_nf4(directory))
            save_nf4_config(directory)
            self.assertTrue(adapter_uses_nf4(directory))
            path = Path(directory) / 'base-quantization.json'
            config = json.loads(path.read_text())
            config['compute_dtype'] = 'float16'
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'Unsupported'):
                adapter_uses_nf4(directory)

    def test_nf4_refuses_silent_cpu_fallback(self):
        with patch('torch.cuda.is_available', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'CUDA'):
                nf4_load_kwargs()

    def test_nf4_keeps_whole_model_on_one_training_device(self):
        import torch
        with patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.is_bf16_supported', return_value=True), \
             patch('torch.cuda.current_device', return_value=0):
            args = nf4_load_kwargs()
        self.assertEqual(args['device_map'], {'': 0})
        self.assertEqual(args['dtype'], torch.bfloat16)
        config = args['quantization_config']
        self.assertTrue(config.load_in_4bit)
        self.assertTrue(config.bnb_4bit_use_double_quant)
        self.assertEqual(config.bnb_4bit_quant_type, 'nf4')
