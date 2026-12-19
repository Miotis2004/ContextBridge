import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mini
import studio_workspace as studio
from e003f import infer


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.disk = Path(temp.name)
        self.ws = studio.Workspace(self.disk, "Demo", "default", True)
        self.addCleanup(self.ws.db.close)

    def test_missing_model(self):
        self.assertEqual(infer("hello", root=self.disk)["stage"], "preflight")

    def test_bounds(self):
        (self.ws.root / "link").symlink_to(self.disk)
        for path in ("../foo", ".git/config", "/abs", "link/item", "a//b"):
            with self.assertRaises(ValueError):
                self.ws.read(path)

    def test_smoke_uses_fresh_dir(self):
        with self.assertRaises(FileExistsError):
            studio.Workspace(self.disk, "Demo", "default", True)

    def test_review_and_recall(self):
        path = self.ws.root / "s.py"
        path.write_bytes(b"x=1\r\n")
        def call(op, **params):
            if op == "open":
                return {}
            return self.ws.dispatch(op, params)
        args = SimpleNamespace(project="Demo", session="default", action="edit",
                               task="increment", recall=[], file="s.py")
        answer = dict(status="generated", text="```python\nx=2\n```")
        with patch.object(studio, "infer", return_value=answer):
            review = mini.workflow(call, args)
        self.assertEqual(path.read_bytes(), b"x=1\r\n")
        self.ws.apply(review["proposal"])
        self.assertEqual(path.read_text(), "x=2\n")
        reopened = studio.Workspace(self.disk, "Demo", "default")
        self.addCleanup(reopened.db.close)
        self.assertEqual(reopened.event(review["proposal"])["data"]["before"], "x=1\r\n")
        self.assertTrue(reopened.history("increment"))
        other = studio.Workspace(self.disk, "Demo", "other")
        self.addCleanup(other.db.close)
        self.assertEqual(other.history(""), [])

    def test_stale_and_invalid(self):
        with self.assertRaises(SyntaxError):
            self.ws.propose("s.py", None, "def :")
        proposal = self.ws.propose("s.py", None, "x = 1")
        (self.ws.root / "s.py").write_text("pass")
        with self.assertRaises(ValueError):
            self.ws.apply(proposal["proposal"])

    def test_stdio(self):
        req = [dict(op="open", params=dict(project="Demo", session="s")),
               dict(op="read", params=dict(name="../bad")),
               dict(op="read", params=dict(name="new.py"))]
        stream = io.StringIO("".join(json.dumps(x)+"\n" for x in req))
        with patch("sys.stdin", stream), patch("sys.stdout", new_callable=io.StringIO) as out, \
                patch("studio_workspace.os.umask"):
            studio.serve(self.disk)
        opened, error, reply = map(json.loads, out.getvalue().splitlines())
        self.assertIn("root", opened["value"])
        self.assertIn("error", error)
        self.assertIsNone(reply["value"])

    def test_two_process_smoke_and_reconnect(self):
        import subprocess
        import sys
        # Use the same streams as SSH with a temporary volume.
        def run(args):
            cmd = [sys.executable, "-u", "-c",
                   "from studio_workspace import serve, Path; import sys; serve(Path(sys.argv[1]))",
                   str(self.disk)]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True) as proc:
                try:
                    result = mini.workflow(lambda op, **kw: mini.request(proc, op, **kw), args)
                finally:
                    proc.stdin.close()
                self.assertEqual(proc.wait(timeout=5), 0)
                return result
        args = SimpleNamespace(action="smoke", session="default")
        result = run(args)
        self.assertEqual(result["status"], "passed")
        args.project = result["project"]
        args.action = "history"
        args.query = "sample.py"
        self.assertEqual([item["kind"] for item in run(args)], ["applied", "proposal"])

    def test_native_interface(self):
        import sys
        from e003f import NAME
        folder = self.disk / NAME
        folder.mkdir()
        (folder / "config.json").write_text("{}")
        (folder / "model.safetensors").touch()
        core = SimpleNamespace(reset_peak_memory=lambda: None,
                               get_active_memory=lambda: 12, get_peak_memory=lambda: 17)
        def load(path, lazy, trust_remote_code):
            self.assertEqual(Path(path), folder.resolve())
            self.assertTrue(lazy)
            self.assertFalse(trust_remote_code)
            return object(), object()
        def generate(model, processor, prompt, **kwargs):
            self.assertEqual(kwargs["max_tokens"], 32)
            return SimpleNamespace(text="READY", generation_tokens=1)
        modules = {"mlx": SimpleNamespace(core=core), "mlx.core": core,
                   "mlx_vlm": SimpleNamespace(load=load, generate=generate),
                   "mlx_vlm.prompt_utils": SimpleNamespace(
                       apply_chat_template=lambda proc, cfg, prompt, num_images: prompt)}
        with patch.dict(sys.modules, modules), patch("e003f.probe", return_value={
                "status": "config_resolved"}):
            result = infer("test", root=self.disk)
        self.assertEqual(result["status"], "generated", result)
        self.assertEqual(len(result["memory"]), 3)
