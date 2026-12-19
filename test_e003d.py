import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from e003d import classify, inventory, loaders


class TensorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = "model.ple.ngram_embedding"
        cfg = dict(model_type="qwen4_moe", quantization={
            "mode": "affine", "bits": 8, "group_size": 64,
            self.base: dict(bits=4, group_size=32)})
        (self.root / "config.json").write_text(json.dumps(cfg))
        self.shard("weight", "U32", [3, 8], 96)
        self.shard("scales", "BF16", [3, 2], 12)
        self.shard("biases", "BF16", [3, 2], 12)

    def shard(self, key, dtype, shape, size):
        header = json.dumps({self.base + "." + key: dict(
            dtype=dtype, shape=shape, data_offsets=[0, size])}).encode()
        (self.root / (key + ".safetensors")).write_bytes(
            struct.pack("<Q", len(header)) + header + bytes(range(size)))

    def test_packed(self):
        data = inventory(self.root)
        plan = data["row_plans"][self.base]
        self.assertEqual(plan["logical_columns"], 64)
        self.assertEqual(plan["bytes_per_row"], 40)
        self.assertEqual(data["row_candidate_bytes"], 120)
        for name, stride in plan["strides"].items():
            t = data["tensors"][name]
            with (self.root / t["shard"]).open("rb") as f:
                f.seek(t["offset"] + stride)
                self.assertEqual(f.read(stride), bytes(range(stride, 2*stride)))

    def test_missing_bias(self):
        (self.root / "biases.safetensors").unlink()
        self.assertEqual(inventory(self.root)["row_candidate_bytes"], 0)

    def test_shape(self):
        self.shard("scales", "BF16", [1, 2], 12)
        with self.assertRaises(ValueError):
            inventory(self.root)

    def test_names(self):
        self.assertEqual(classify("model.embed_tokens"), "token")
        self.assertEqual(classify("model.ple.layers.2"), "per_layer")
        self.assertEqual(classify("mtp.embed_tokens"), "auxiliary")
        self.assertEqual(classify("model.layers.1.mlp"), "other")

    def test_optional_probe(self):
        with patch("e003d.metadata.distribution", return_value=SimpleNamespace(
                version="test", files=[])), patch("e003d.import_module") as load:
            loaders(False)
            load.assert_not_called()
            load.return_value = SimpleNamespace(Model=dict)
            self.assertEqual(loaders(True)["mlx-vlm"]["status"], "class_found")
