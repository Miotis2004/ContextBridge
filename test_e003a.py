import json
import tempfile
import unittest
from pathlib import Path

from e003a import inventory


class InventoryTest(unittest.TestCase):
    def test_snapshot_and_missing_shard(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            models = base / "Model Root"
            models.mkdir()
            snap = base / "snapshot"
            snap.mkdir()
            (models / "alias").symlink_to(snap)
            (snap / "config.json").write_text(json.dumps({
                "text_config": {"layer_types": ["linear_attention"]},
                "quantization": {"bits": 4, "head": {"bits": 6}}
            }))
            (snap / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"a": "a.safetensors", "b": "b.safetensors"}
            }))
            (snap / "a.safetensors").write_bytes(b"test")
            row, = inventory(models)["models"]
            self.assertTrue(row["symlink"])
            self.assertEqual(row["missing_shards"], ["b.safetensors"])
            self.assertEqual(row["safetensors_bytes"], 4)
            self.assertEqual(row["overrides"][0]["bits"], 6)
            self.assertEqual(row["declared_layers"]["linear_attention"], 1)

    def test_bad_entries_do_not_hide_valid_config(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "broken").symlink_to(root / "absent")
            for name, data in [("bad", "{"), ("valid", '{"model_type":"qwen3"}')]:
                (root / name).mkdir()
                (root / name / "config.json").write_text(data)
            a, b, c = inventory(root)["models"]
            self.assertIn("error", a)
            self.assertIn("error", b)
            self.assertEqual(c["text_model_type"], "qwen3")
            self.assertEqual(c["loader_status"], "untested")
