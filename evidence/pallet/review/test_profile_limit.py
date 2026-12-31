import random
import unittest
if __package__:
    from .profile_limit import GAUGE, buyer, solve
    from .profile_evidence import equivalent, history, key_limit, synthetic, trace
else:
    from profile_limit import GAUGE, buyer, solve
    from profile_evidence import equivalent, history, key_limit, synthetic, trace


class TestProfile(unittest.TestCase):
    def test_hidden_pair_on_completed_bridge(self):
        P = [GAUGE]*12
        Q = [p.copy() for p in P]
        Q[3][4] -= 1
        self.assertTrue(equivalent(P,Q))
        Q[6][1] += 1
        a = buyer(lambda row: trace(P,row))
        b = buyer(lambda row: trace(Q,row))
        self.assertEqual(a,b)
        self.assertFalse(solve(b['x'],b['y'])[1]['resolved'])
        self.assertEqual(trace(P,[30,62]),[4,8])
        self.assertEqual(trace(Q,[30,62]),[4,7])
        self.assertEqual(trace(P,[30,62]+[4]*10)[-1]-trace(Q,[30,62]+[4]*10)[-1],1)

    def test_penalties_and_reversal(self):
        rng = random.Random('penalty-proof')
        P = synthetic(rng)
        Q = [GAUGE]+[r[:6]+[3-r[6],3-r[7]] for r in P[1:]]
        self.assertTrue(equivalent(P,Q))
        for _ in range(10):
            row = [rng.randrange(120) for _ in range(50)]
            self.assertEqual(trace(P,row),history(P,row))
            self.assertEqual(trace(Q,row),history(P,row))

    def test_rejection_and_tamper(self):
        self.assertIsNone(solve([[0]*6]*16,[])[0])
        P = synthetic(random.Random('fixture-1'))
        d = buyer(lambda row: trace(P,row,-2))
        model,stats = solve(d['x'],d['y'])
        self.assertTrue(stats['resolved'])
        self.assertTrue(equivalent(P,[GAUGE]+model[1]))
        d['y'][13][1] += 2
        with self.assertRaises(AssertionError):
            solve(d['x'],d['y'])

    def test_key_limit(self):
        info = key_limit()
        self.assertEqual(info['functions'],4096)
        self.assertLess(info['ceiling_keyed_q'],1-1/24)
