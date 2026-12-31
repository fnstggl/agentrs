import tempfile
import unittest
from pathlib import Path
from .train import advance,plain,MODES


class Resume(unittest.TestCase):
    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            full=advance(9014,200,p/'full')
            advance(9014,100,p/'part')
            evidence=(p/'part'/'100.json').read_bytes()
            after=advance(9014,200,p/'part')
            self.assertEqual(evidence,(p/'part'/'100.json').read_bytes())
            for m in MODES:
                self.assertEqual(plain(full[m]),plain(after[m]))
            self.assertNotEqual(plain(full['repeat']),plain(full['true']))
            self.assertNotEqual(plain(full['shift']),plain(full['true']))
