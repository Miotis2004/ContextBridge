import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from e003c import inspect_shards, probe


class ProbeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.file = self.path / "model.safetensors"

    def write(self, end=4):
        header = json.dumps({"model.layers.0.self_attn.q.weight": {
            "dtype": "U8", "shape": [4], "data_offsets": [0, end]}}).encode()
        self.file.write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))

    def test_payload(self):
        self.write()
        result = inspect_shards(self.path)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["estimated_component_bytes"], {"attention": 4})
        self.assertEqual(result["payload_bytes_by_dtype"], {"U8": 4})

    def test_corrupt(self):
        self.write(5)
        self.assertTrue(inspect_shards(self.path)["errors"])
        self.file.write_bytes(struct.pack("<Q", 2**60))
        self.assertTrue(inspect_shards(self.path)["errors"])

    def test_index(self):
        self.write()
        (self.path / "model.safetensors.index.json").write_text(
            '{"weight_map":{"missing":"absent.safetensors"}}')
        self.assertIn("missing", inspect_shards(self.path)["errors"][0])

    def test_loader(self):
        def resolve(config):
            if config["model_type"] == "qwen3":
                return ProbeTests, dict
            raise ValueError("unknown model")
        fake = SimpleNamespace(_get_classes=resolve)
        with patch.dict("sys.modules", {"mlx_lm.utils": fake}):
            self.assertEqual(probe({"model_type": "qwen3"})["status"], "resolved")
            self.assertEqual(probe({"model_type": "qwen4_moe"})["status"], "unresolved")
