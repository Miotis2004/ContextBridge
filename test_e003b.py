import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from e003b import NAME, chunks, preflight, snapshot


class BaselineTests(unittest.TestCase):
    def test_missing_shard(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / NAME
            path.mkdir()
            (path / "config.json").write_text(json.dumps(
                dict(model_type="qwen3", num_hidden_layers=28)))
            (path / "model.safetensors.index.json").write_text(
                '{"weight_map":{"layer":"model.safetensors"}}')
            with self.assertRaises(ValueError):
                preflight(root)
            (path / "model.safetensors").write_bytes(b"fixture")
            self.assertEqual(preflight(root)[1]["safetensors_bytes"], 7)

    def test_chunks(self):
        self.assertEqual(list(map(len, chunks(range(1025)))), [512, 512, 1])

    def test_offsets_and_bytes(self):
        tensor = SimpleNamespace(nbytes=2048, shape=(1, 8, 1, 128), dtype="float16")
        cache = [SimpleNamespace(offset=1, state=(tensor, tensor)) for _ in range(28)]
        self.assertEqual(snapshot(cache, 1)["logical_bytes"], 114688)
        cache[-1].offset = 0
        with self.assertRaises(ValueError):
            snapshot(cache, 1)
