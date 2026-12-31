"""Synthetic invariants and rejection tests for the public plotter readers."""
from collections import Counter
import unittest
import numpy as np
if __package__:
    from . import read_math as m,read_orders as o,read_service as s,read_summary as a
else:
    import read_math as m,read_orders as o,read_service as s,read_summary as a

P=list(range(1,49))


class Replay(unittest.TestCase):
    def test_loops(self):
        for mode in (2,3):
            steps=np.array([[6,0,47],[13,0,47]])
            self.assertEqual(m.simulate([mode,P],steps).tolist(),[[0,0,1],[0,0,0]])
            flags=m.simulate([mode,P],[[0,5]*2,[3,10,44,31]])
            self.assertEqual(flags[0].tolist(),[0,1,1,3-mode])
            self.assertEqual(m.simulate([mode,P],[[0]*14])[0,-1],3-mode)
        self.assertEqual(4,len(m.witness([2,P],[3,P])))

    def test_relabel(self):
        new=[m.conversion(4,31)[v] for v in P]
        self.assertIsNone(m.witness([2,P],[2,new]))
        for u,w in [(1,2),(6,3)]:
            new[u],new[w]=new[w],new[u]
            self.assertEqual(len(m.witness([2,P],[2,new])),2)
            new[u],new[w]=new[w],new[u]
        for u,w in [(0,1),(5,4)]:
            new[u],new[w]=new[w],new[u]
        self.assertEqual(len(m.witness([3,P],[3,new])),3)

    def test_prices(self):
        self.assertTrue(m.eligible(dict(cpu=5.,wall=8,kib=524288)))
        self.assertFalse(m.eligible(dict(cpu=5.01,wall=7,kib=20)))
        with self.assertRaises(ValueError):
            m.total(dict(cpu=-1.,wall=10,kib=12))
        self.assertEqual(a.compare([1.]*8,[0.]*8)[1],100.)

    def test_sixth(self):
        for mode in (2,3):
            p=[7,14,21,42,35,28,1]+sorted(set(P)-{1,7,14,21,42,35,28})
            x=m.OPEN+[m.BASIS]+[m.pair_word(mode,6,*v) for v in o.assignments(6)]
            y=[[1^z for z in w] for w in m.tape([mode,p],x)]
            self.assertEqual(o.decode(x,y)[0],[mode,p])
            self.assertEqual(o.decode(x,y)[1]['basis'],6)
            if mode==3:
                bad=m.simulate([3,p],[m.BASIS[:27]+[5]*5])[0]
                self.assertEqual(m.line_choice(bad),5)
            y[3]=[0]*32
            with self.assertRaises(ValueError):
                o.decode(x,y)

    def test_tamper(self):
        with self.assertRaises(ValueError):
            m.simulate([2,[1]*48],[[1]])
        with self.assertRaises(ValueError):
            m.simulate([2,P],[[48]])
        with self.assertRaises(ValueError):
            m.open_mode([[0]*4,[0,0,0,1]])
        with self.assertRaises(ValueError):
            o.validate(dict(x=m.OPEN,y=[[0]*4]*2),Counter())

    def test_prefix_multiplicity(self):
        for mode in (2,3):
            p=[7,1,2,3,4,48]+sorted(set(P)-{7,1,2,3,4,48})
            y=m.tape([mode,p],m.OPEN+[m.BASIS])
            partial=p[:5]+[0]*43
            spec,visits,count=s.first(mode,partial,y)
            # Key 5 first appears at step 28. Try each legal displacement explicitly.
            used=27
            first=None
            valid=bad=0
            for v in sorted(set(P)-set(p[:5])):
                q=p[:5]+[v]+sorted(set(P)-set(p[:5])-{v})
                f=m.simulate([mode,q],[m.BASIS])[0]
                diff=np.flatnonzero(f!=y[2])
                valid+=int(not len(diff))
                if first is None:
                    if len(diff):
                        used+=int(diff[0])-26
                        bad+=1
                    else:
                        first=q
                        used+=5
            self.assertEqual((spec,visits,count),([mode,first],[used,bad],valid))
            y[2][0]^=1
            with self.assertRaises(ValueError):
                s.first(mode,partial,y)


if __name__=='__main__':
    unittest.main()
