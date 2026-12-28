import subprocess
import tempfile
import unittest
from pathlib import Path
import guard


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.base = self.root / "v3"
        self.base.mkdir()
        for name in guard.FILES:
            (self.base / name).write_bytes(b"fixture")
        self.pin = guard.digest(self.base)
        for name in ("AGENTS.md", "CLAUDE.md"):
            (self.root / name).write_bytes(b"original\r\n")
        subprocess.check_call(["git", "init", "-q", "-b", guard.BRANCH["cpu"]], cwd=self.root)

    def test_install_resume_and_mutation(self):
        with self.assertRaises(ValueError):
            guard.confirm("cpu", self.pin, False, self.base)
        for write in (True, True, False):
            guard.confirm("cpu", self.pin, write, self.base)
        for name in ("AGENTS.md", "CLAUDE.md"):
            content = (self.root / name).read_bytes()
            self.assertEqual(content, guard.header("cpu", self.pin).encode() + b"original\r\n")
        (self.base / "score.py").write_bytes(b"altered")
        with self.assertRaises(ValueError):
            guard.confirm("cpu", self.pin, False, self.base)

    def test_role_swap_and_priority_loss(self):
        with self.assertRaises(ValueError):
            guard.confirm("gpu", self.pin, True, self.base)
        guard.confirm("cpu", self.pin, True, self.base)
        f = self.root / "CLAUDE.md"
        f.write_bytes(b"old priority first\n" + f.read_bytes())
        with self.assertRaises(ValueError):
            guard.confirm("cpu", self.pin, False, self.base)

    def test_shadow_import(self):
        (self.base / "json.py").write_bytes(b"untracked")
        with self.assertRaises(ValueError):
            guard.confirm("cpu", self.pin, True, self.base)

    def test_conflict_preserves_both(self):
        (self.root / "CLAUDE.md").write_text(guard.START)
        with self.assertRaises(ValueError):
            guard.confirm("cpu", self.pin, True, self.base)
        self.assertEqual((self.root / "AGENTS.md").read_bytes(), b"original\r\n")
