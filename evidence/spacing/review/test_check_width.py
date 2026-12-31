"""Boundary, relabeling, rank and malformed-input fixtures."""
from fractions import Fraction as F
from itertools import permutations,product
import json
import unittest
if __package__:
    from . import check_width as c
else:
    import check_width as c


class TestWidth(unittest.TestCase):
    def test_overlap(self):
        table=c.lookup()
        for k in range(1<<15):
            candidates=k
            used=0
            while candidates:
                shift=1+(candidates&-candidates).bit_length()
                used+=1
                candidates>>=shift
            self.assertEqual(int(table[1,k]),used)

    def test_unpack_and_alias(self):
        words=[[0]*48,[1]*48,[0,1,1],[2,0,1],[4,17,35,29]]
        old=list(range(9))*2
        for kind in c.KINDS[3:]:
            direct=c.measurements(words,kind,old)
            self.assertEqual(direct[1],(48,48,47 if kind=='Touch' else 24))
            for p in permutations(range(3)):
                relabeled=[3*p[i//3]+p[i%3] for i in old]
                self.assertEqual(c.execute(c.assemble(kind,relabeled),words),direct)
        for kind in c.KINDS[:2]:
            self.assertTrue(all(row[2]==0 for row in c.execute(c.assemble(kind,old),words)))

    def test_rank_and_sign(self):
        # Nonzero dependent columns. The solution must be orthogonal to the nullspace.
        rank,w=c.fit([(1,1,0),(2,2,1),(3,3,1)],[-13,-24,-37])
        self.assertEqual(rank,2)
        self.assertEqual(w,(F(13,2),F(13,2),F(-2)))
        self.assertEqual(c.predict([(1,0,0)],w,-1),[-7])
        self.assertEqual(c.predict([(1,0,0)],[-2,0,0],1),[0])
        self.assertEqual(c.value((1,1,0),(96,16,24),1),c.value((1,1,0),(88,24,24),1))
        self.assertNotEqual(c.value((1,0,0),(96,16,24),1),c.value((1,0,0),(88,24,24),1))

    def test_head_separators(self):
        # A no-join filler v, followed by a run of u with a self-join.
        e=list(range(9))*2
        lines=[[2]*(24-j)+[0]*j for j in range(1,4)]
        self.assertEqual([r[2] for r in c.measurements(lines,'Touch',e)],[0,1,2])
        self.assertEqual([r[2] for r in c.measurements(lines,'Fuse',e)],[0,1,1])
        for a,k in product(range(80,113),range(16,33)):
            y=[c.value((24,0,j),(a,16,k),1) for j in range(3)]
            self.assertGreaterEqual(min(y[0]-y[1],y[1]-y[2]),2)
            self.assertEqual(c.value((24,0,8),(a,16,k),1),3*a-k)

    def test_input_and_graph_damage(self):
        raw=c.assemble('Fuse',list(range(9))*2)
        for v in [[36],[-1],[],[True],[0]*49]:
            with self.assertRaises(ValueError):
                c.execute(raw,[v])
        obj=json.loads(raw)
        obj['nodes'][1][2]=[]
        with self.assertRaises(ValueError):
            c.execute(c.canonical(obj),[[1]])
        with self.assertRaises(ValueError):
            c.bill([[0]*17])


if __name__=='__main__':
    unittest.main()
