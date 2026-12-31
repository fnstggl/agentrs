"""Counterexamples, grammar controls and receiver port challenges."""
import unittest
from lab import patch_flow
if __package__:
    from . import preflight_check as a
else:
    import preflight_check as a


class Preflight(unittest.TestCase):
    def test_port_and_words(self):
        ask = a.host.device(a.LINEAR,0)
        with self.assertRaises(ValueError):
            ask([449])
        self.assertEqual(ask([453]),1)
        with self.assertRaises(ValueError):
            ask([453])
        self.assertEqual(ask([449]),1)
        for word in ([],[True],[447],[512],[3072],[449,448],[449]*5):
            with self.assertRaises(ValueError):
                ask(word)
        for _ in range(30):
            self.assertEqual(ask([449,449]),1)
        with self.assertRaises(ValueError):
            ask([449])

    def test_inputs(self):
        n = 0
        raw = patch_flow.build(a.LINEAR).dump()
        for cmd in range(3136):
            if cmd//448 > cmd//64%7:
                self.assertEqual(a.token(*a.host.unpack(cmd)),cmd)
                n += 1
            else:
                with self.assertRaises(ValueError):
                    a.validate([cmd],4)
                with self.assertRaises(ValueError):
                    a.host.unpack(cmd)
        self.assertEqual(n,1344)
        for w in ([-1],[3136],[449,448],[513],[449]*11):
            with self.assertRaises(ValueError):
                patch_flow.results(raw,[w])

    def test_pending_parent(self):
        root = a.token(1,0,0,0)
        child = a.token(2,1,0,1)
        rejected = a.token(3,0,16,0)
        # This denial has identical metadata except author. Both eligibility and
        # approval fail. Later changing the current metadata cannot revive it.
        forward = a.token(4,2,16,1)
        for name in ('latch','recheck'):
            m = [name,a.A,a.D]
            for word,target in [([child,root,child],[0,0,1]),
                                ([root,child,rejected,forward,rejected],[0,1,1,1,1])]:
                z = a.compare_states(m,a.np.asarray([word]))
                self.assertEqual(z.tolist(),[target])

    def test_alias(self):
        first,second = map(a.aliases.contexts,(a.A,a.D))
        left,right = (a.aliases.forms(first,second,v) for v in (True,False))
        self.assertEqual(left[0],right[0])
        self.assertNotEqual(left[1],right[1])
        self.assertEqual(a.alias()['answers'],[1,0])

    def test_invalid_rule(self):
        for bad in (a.A[::-1],a.A[:2],[[0,1,1,0]]*3,[[0,False,1,0],*a.A[1:]]):
            with self.assertRaises(ValueError):
                patch_flow.build(['latch',bad,a.D])


if __name__=='__main__':
    unittest.main()
