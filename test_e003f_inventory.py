import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory
from pathlib import Path
import e003f


class InventoryTest(unittest.TestCase):
    def test_metadata(self):
        tensor = SimpleNamespace(shape=(2, 4), dtype="uint32", nbytes=32)
        data = e003f.inventory([("model.ngram.weight", tensor), ("layer.weight", tensor)])
        self.assertEqual(data["logical_bytes"], 64)
        self.assertEqual(data["by_component_bytes"], {"ngram": 32, "other": 32})
        self.assertEqual(data["ngram_parameters"][0]["shape"], [2, 4])
        with self.assertRaises(ValueError):
            e003f.inventory([])

    def test_no_generation(self):
        mlx, vlm, utils = Mock(), Mock(), Mock()
        vlm.load.return_value = (Mock(), Mock())
        utils.tree_flatten.return_value = [("layer.weight", SimpleNamespace(nbytes=10))]
        with TemporaryDirectory() as tmp, patch.dict("sys.modules", {
                "mlx": mlx, "mlx.core": mlx.core, "mlx.utils": utils,
                "mlx_vlm": vlm, "mlx_vlm.prompt_utils": Mock()}), patch.object(
                e003f, "probe", return_value={"status": "config_resolved"}):
            folder = Path(tmp) / e003f.NAME
            folder.mkdir()
            (folder / "stub.safetensors").touch()
            result = e003f.infer("", root=tmp, inspect_only=True)
            self.assertEqual(result["status"], "inspected", result.get("error"))
            vlm.generate.assert_not_called()
            mlx.core.eval.assert_not_called()
