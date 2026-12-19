from pathlib import Path
import subprocess
import tempfile
import unittest
import os
from e003f_audit import inventory


class SetupTests(unittest.TestCase):
    def test_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "config.json").write_text('{"auto_map":{"AutoTokenizer":"a.b"}}')
            (p / "a.py").write_text('raise RuntimeError("never execute")')
            (p / "weights.safetensors").touch()
            files = inventory(p)["files"]
            self.assertEqual(set(files), {"a.py", "config.json"})
            self.assertEqual(files["config.json"]["loader_fields"]["auto_map"]["AutoTokenizer"], "a.b")
            self.assertEqual(len(files["a.py"]["sha256"]), 64)

    def test_setup(self):
        # Simulate both macOS clients, passing remote commands to a private test HOME.
        script = Path(__file__).with_name("bridge-ssh.sh").read_text()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for role, src in (("studio", "10.10.10.1"), ("mini", "10.10.10.2")):
                home = root / role
                peer = root / ("peer-" + role)
                dot = home / ".ssh"
                dot.mkdir(parents=True)
                peer.mkdir()
                (dot / "config").write_text("Host elsewhere\n  User another\n")
                key = dot / ("contextbridge_" + role)
                key.write_text("dummy")
                Path(str(key)+".pub").write_text("ssh-ed25519 abc123 test\n")
                mocks = r"""
ifconfig() { echo "inet $SRC netmask"; }
route() { echo 'interface: bridge0'; }
ssh-keygen() { return 1; }
ssh-add() { if [[ $1 == -L ]]; then echo 'ssh-ed25519 abc123 comment'; fi; }
ssh() {
    if [[ $1 == -G || "$*" == *BatchMode=yes* ]]; then return 0; fi
    HOME="$PEER" SSH_CONNECTION="$SRC 1000 peer 22" /bin/sh -c "${!#}"
}
"""
                mock = mocks + script.replace("/usr/bin/ssh", "ssh").replace("/sbin/", "")
                env = dict(os.environ, HOME=str(home), PEER=str(peer), SRC=src)
                for _ in range(2):
                    subprocess.run(["bash", "-c", mock, "setup", role], env=env,
                                   capture_output=True, check=True)
                cfg = (dot / "config").read_text()
                self.assertEqual(cfg.count("UseKeychain yes"), 1)
                self.assertIn("Host elsewhere", cfg)
                auth = (peer / ".ssh/authorized_keys").read_text()
                self.assertEqual(auth.count(f'from="{src}"'), 1)
                self.assertNotIn("dummy", auth)
