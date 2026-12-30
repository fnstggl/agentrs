from tempfile import TemporaryDirectory
import unittest
from pathlib import Path
from .route import base, commit_once, digest, project, rules, canonical, unit


class Route(unittest.TestCase):
    def test_hold(self):
        self.assertEqual(project([])[1], 'research D09')
        self.assertEqual(project([unit('x', 'fail')])[1], 'research D09')
        self.assertEqual(project([unit('x', 'inconclusive')])[1], 'power D09')

    def test_no_self_approval(self):
        r = unit('x', 'pass')
        self.assertEqual(project([r])[1], 'verify D09')
        with self.assertRaises(ValueError):
            project([dict(r, approved=True)])
        # Test-only trusted review digest, never installed in the actual trust set.
        key = digest(canonical(r))
        with self.assertRaises(ValueError):
            project([r], {key: False})
        with self.assertRaises(ValueError):
            unit('x', 'pass', '../g1.md')
        def fixture(k):
            return dict(evidence=k, tests='passed', reader=digest(b'synthetic test only'),
                        decision='independently accepted')
        trust = {key: fixture(key)}
        self.assertEqual(project([r], trust)[1], 'verify C14')
        k = digest(canonical(base()[32]))
        trust[k] = fixture(k)
        active, route = project([r], trust)
        self.assertEqual(route, 'execute E01')
        self.assertEqual(len(active), len(set(a['id'] for a in active)))
        self.assertEqual(base()[-1]['verdict'], 'fail')
        for patch in [dict(lock=''), dict(controls=[]), dict(status='fail'),
                      dict(raw_sha='x'), dict(parent='stale'), dict(review_sha='x')]:
            with self.assertRaises(ValueError):
                project([dict(r, **patch)], trust)
        with self.assertRaises(ValueError):
            project([r, r])

    def test_crash(self):
        with TemporaryDirectory() as d:
            p = Path(d)/'raw'
            commit_once(p, b'first')
            self.assertFalse(commit_once(p, b'first'))
            with self.assertRaises(ValueError):
                commit_once(p, b'second')
            self.assertEqual(p.read_bytes(), b'first')
