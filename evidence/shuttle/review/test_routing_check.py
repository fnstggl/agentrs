"""Controlled faults and degeneracies. No measurements enter an acquisition arm."""
from itertools import permutations
import json
import unittest

if __package__:
    from . import routing_check as ref, range_check as horizon
else:
    import routing_check as ref
    import range_check as horizon


class TestRouting(unittest.TestCase):
    def test_corruption(self):
        for kind in ("plain","memory","load"):
            spec = dict(ref.fixtures())[3,kind]
            vm,_ = ref.compile_checked(spec)
            data = json.loads(vm.dump())
            data["out"] = next(i for i,a in enumerate(data["nodes"]) if a==["read",0])
            with self.assertRaisesRegex(ValueError,"transition"):
                ref.verify(spec,ref.Program(data))

    def test_permutation_contradiction(self):
        spec = dict(ref.fixtures())[0,"memory"]
        obstruction,evidence = ref.plain_obstruction(ref.profiles(spec))
        self.assertEqual(obstruction,"permutation")
        self.assertEqual(max(len(w) for u,w in evidence),4)
        get,rows = ref.device.port(spec)
        for u,w in ref.schedule(evidence)[:6]:
            get(u,w)
        ref.proof(rows,obstruction,evidence)
        with self.assertRaisesRegex(ValueError,"permutation"):
            ref.proof(rows,obstruction,evidence[:-1])

    def test_folded_trigger(self):
        edges = [(j,j) for j in range(5)]
        self.assertEqual(list(horizon.fill(edges)),
                         [tuple(range(5))+end for end in permutations(range(5,8))])
        self.assertFalse(list(horizon.fill(edges+[(0,1)])))
        self.assertFalse(list(horizon.fill(edges+[(5,1)])))

    def test_ambiguity(self):
        # In three events the possible suffix sources cover exactly 0..5.
        shift = (1,2,3,4,5,6,7,0)
        involution = (3,1,2,0,4,5,6,7)
        p = (shift,shift,involution)
        rule = ("plain",p,-1,-1,0)
        rows,_ = horizon.support(rule)
        self.assertEqual(len(rows),88)
        self.assertIn(("memory",p,2,0,0),rows)
        self.assertIn(("load",p,2,5,0),rows)
        # Every compatible routing has a final involution and thus ten
        # redundant hidden control choices plus the plain named model.
        self.assertTrue(all(s in (-1,2) and t[2]==horizon.inverse(t[2])
                            for _,t,s,_,_ in rows))
        self.assertEqual(len({r[1] for r in rows}),8)
        other = ("plain",((1,2,3,4,5,6,0,7),shift,involution),-1,-1,0)
        self.assertIn(other,rows)
        for count in (0,7):
            word = (0,)+(2,)*count+(1,1,1,2)
            self.assertNotEqual(ref.device.operate(rule,128,word)[-1],
                                ref.device.operate(other,128,word)[-1])

    def test_invalid_and_tie(self):
        spec = dict(ref.fixtures())["keep"]
        raw = ref.shuttle.compile_rule(spec).dump()
        run = (0,(0,0,0,0),(1,1,0,0))
        self.assertEqual(ref.shuttle.fit(raw,[run]),(0,0))
        buy,rows = ref.device.port(spec)
        for q in ((256,(0,1,2,0)),(0,(0,1,3,0)),(0,(0,))):
            with self.assertRaises(ValueError):
                buy(*q)
        self.assertEqual(rows,[])
        with self.assertRaises(ValueError):
            ref.shuttle.compile_rule(("memory",spec[1],0,0,0))


if __name__=="__main__":
    unittest.main()
