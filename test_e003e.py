import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from e003e import probe


class ProbeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "config.json"
        self.text = dict(num_hidden_layers=40, num_key_value_heads=2,
                         head_dim=256, max_position_embeddings=1048576)
        self.config = dict(model_type="qwen4_moe", text_config=self.text)
        self.path.write_text(json.dumps(self.config))
        self.parsed = SimpleNamespace(text_config=SimpleNamespace(**self.text))
        self.module = SimpleNamespace(__name__="test", Model=type("NeverConstruct", (), {
            "__init__": lambda self: self.fail_if_called()}),
            ModelConfig=SimpleNamespace(from_dict=Mock(return_value=self.parsed)))
        self.resolve = Mock(return_value=(self.module, "qwen4_moe"))

    def run_probe(self):
        return probe(self.path, lambda: self.resolve)

    def test_config_only(self):
        before = self.path.read_bytes()
        result = self.run_probe()
        self.assertEqual(result["status"], "config_resolved")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(result["weights_loaded"])
        self.resolve.assert_called_once_with(config=self.config)
        self.module.ModelConfig.from_dict.assert_called_once_with(self.config)

    def test_geometry(self):
        self.parsed.text_config.head_dim = 128
        self.assertEqual(self.run_probe()["failed_stage"], "compare_geometry")

    def test_custom_file(self):
        self.config["model_file"] = "skip.py"
        self.path.write_text(json.dumps(self.config))
        self.assertEqual(self.run_probe()["failed_stage"], "validate_config")
        self.resolve.assert_not_called()

    def test_loader_failure(self):
        self.resolve.side_effect = ValueError("unsupported")
        self.assertEqual(self.run_probe()["failed_stage"], "resolve_architecture")

    def test_missing_package(self):
        result = probe(self.path, Mock(side_effect=ImportError("mlx_vlm")))
        self.assertEqual(result["failed_stage"], "import_registry")
