"""Synthetic delivery and counterexample checks."""
from itertools import permutations,product
import json
import unittest

if __package__:
    from . import check as verify
else:
    import check as verify


class Replica(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graphs = {name:json.loads(verify.build(name).dump()) for name in verify.RULES}

    def test_noncausal(self):
        for events in ([(1,0,(2,0,0))], [(0,0,(1,0,0)),(1,0,(1,0,0))],
                       [(1,0,(1,1,0)),(1,1,(1,1,0))],
                       [(1,0,(1,0,0)),(1,1,(1,1,0)),(0,2,(0,1,1))]):
            with self.assertRaises(ValueError):
                verify.closure(events)

    def test_hidden_intermediate(self):
        # Neither duplicate Sets nor hiding the middle operation affect a later Clear.
        events = [(1,0,(1,0,0)),(1,1,(1,1,0)),(0,2,(1,1,1))]
        past = verify.closure(events)
        keys = [verify.token(*e) for e in events]
        for order in permutations((2,0,0)):
            trace = verify.outputs(events,past,order)
            self.assertEqual(trace[-1][1:],(0,0))
            word = [keys[i] for i in order]
            for i,k in enumerate(verify.RULES):
                pred = verify.execute(self.graphs[k],[word])[0].tolist()
                self.assertEqual(pred,[row[i] for row in trace])

    def test_no_joint_set(self):
        verify.false_join(self.graphs)

    def test_probes(self):
        for bits in product(range(2),repeat=3):
            if bits in ((0,0,1),(1,1,0)):
                with self.assertRaises(ValueError):
                    verify.infer(bits)
            else:
                name,sign = verify.infer(bits)
                result = tuple(int(verify.execute(self.graphs[name],[w])[0,-1])^sign
                               for w in verify.fixture.calibration())
                self.assertEqual(bits,result)


if __name__=='__main__':
    unittest.main()
