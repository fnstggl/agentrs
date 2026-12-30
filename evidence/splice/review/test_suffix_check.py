"""Synthetic positive, negative and resource fixtures for suffix compilation."""
from dataclasses import replace
import json
import unittest

from lab import continuations as impl
from lab.graph import Program
from lab.polarity import Limit
from splice.review.polarity_check import rotating
if __package__:
    from . import suffix_check as audit, suffix_controls as ctrl
else:
    import suffix_check as audit
    import suffix_controls as ctrl


class TestSuffix(unittest.TestCase):
    def test_literal_ports_without_registers(self):
        # The current event alone determines each column, but two unrelated
        # columns still need different fitted signs.
        family = [([0,1,0,1],[0,1]),([0,0],[0])]
        result,cert,circuit = audit.compare(2,family)
        self.assertEqual((result["registers"],result["slots"]),(0,2))
        c,_,_ = impl.exact(2,family,registers=0,slots=2)
        self.assertEqual(c,circuit)
        self.assertEqual(c.emission,(-1,-3))
        self.assertEqual(len(cert.words),2)

    def test_empty_history_is_visible(self):
        # Only the empty prefix distinguishes future behavior from the
        # stabilized positive prefixes. The decoder at reset itself is unused.
        f = [([1,2,2],[0,1,0])]
        result,_,c = audit.compare(1,f)
        self.assertEqual((result["registers"],result["slots"]),(1,1))
        self.assertEqual([c.run((0,)*i) for i in (1,2,5)],[0,1,1])
        self.assertEqual(c,impl.exact(1,[([1,2,2],[1,1,0])])[0])

    def test_global_complement(self):
        # Individual components may be reoriented uniformly across histories.
        # Complementing a subset of components does not identify two tests.
        family = [([1,0,0,1],[0,1]),([0,1,1,0],[0,1])]
        r,cert,_ = audit.compare(2,family)
        self.assertEqual((r["registers"],r["slots"]),(2,2))
        self.assertEqual(cert.rules[(0,)]^1,cert.rules[(1,)])
        self.assertNotEqual(cert.rules[(0,)]//2,cert.rules[(0,0)]//2)

    def test_boundaries(self):
        family = rotating(3)
        c,_,s = impl.exact(3,family,registers=6,slots=4)
        self.assertEqual(len(c.initial),6)
        for key,cap in (("registers",5),("slots",3),("work_cap",s["work"]-1)):
            with self.assertRaises(Limit) as limited:
                impl.exact(3,family,**{key:cap})
            self.assertEqual(limited.exception.kind,key.split("_")[0])
        self.assertEqual(c,impl.exact(3,family,work_cap=s["work"])[0])
        row = lambda j:tuple((x+j)%16 for x in range(32))
        large = impl.Circuit((0,)*8,row(0),tuple(row(i) for i in range(8)),2)
        with self.assertRaises(Limit) as err:
            large.program()
        self.assertEqual(err.exception.kind,"instructions")

    def test_rotations(self):
        scores = audit.rotations()
        self.assertEqual(len(scores),19)
        for m in range(3,16):
            r = scores[f"addressed-{m}"]
            self.assertEqual((r["direct_cells"],r["direct_nodes"]),(m+1,3*m+17))
            self.assertEqual((r["registers"],r["slots"]),(2*m,m+1))
        self.assertEqual(scores["addressed-16"]["limit"],"slots")
        self.assertEqual(scores["broadcast-7"]["registers"],64)

    def test_reversal(self):
        r = audit.reverse()
        self.assertEqual([r[k] for k in ("flat_states","masks","slots","registers")],[7,128,1,63])
        self.assertEqual((r["limit"],r["flat_registers"]),("registers",1))
        self.assertEqual((r["anchored"]["registers"],r["anchored"]["slots"]),(126,2))

    def test_mutations(self):
        c = impl.exact(3,rotating(5))[0]
        emission = (c.emission[0]^1,*c.emission[1:])
        with self.assertRaisesRegex(ValueError,"instruction"):
            audit.symbolic_check(replace(c,emission=emission),c.program())
        serialized = json.loads(ctrl.addressed(6).dump())
        rot = next(x for x in serialized["nodes"] if x[0]=="gather")
        rot[2][0] = 0
        with self.assertRaisesRegex(ValueError,"transition"):
            ctrl.check_addressed(6,Program(serialized))


if __name__ == "__main__":
    unittest.main()
