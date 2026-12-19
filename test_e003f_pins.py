import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import e003f


class Pins(unittest.TestCase):
    def test_pins(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "model"
            folder.mkdir()
            code = folder / "example.py"
            code.write_bytes(b"raise Exception")
            digest = hashlib.sha256(code.read_bytes()).hexdigest()
            (root / "e003f_pins.json").write_text(json.dumps({code.name: digest}))
            with patch.object(e003f, "__file__", str(root / "e003f.py")):
                self.assertEqual(e003f.verify_checkpoint(folder), 1)
                extra = folder / "new.py"
                extra.touch()
                with self.assertRaisesRegex(ValueError, "Unexpected"):
                    e003f.verify_checkpoint(folder)
                extra.unlink()
                code.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    e003f.verify_checkpoint(folder)
                code.unlink()
                with self.assertRaisesRegex(ValueError, "Missing"):
                    e003f.verify_checkpoint(folder)

    def test_fail_before_probe(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(e003f, "probe") as probe:
            (Path(tmp) / e003f.NAME).mkdir()
            result = e003f.infer("sample", root=tmp, allow_pinned_code=True)
            self.assertEqual(result["stage"], "verify_pins")
            self.assertEqual(result["status"], "failed")
            probe.assert_not_called()
