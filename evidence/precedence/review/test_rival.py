"""Small structural and purchase tests of the public challenger."""
from itertools import combinations,permutations,product
import unittest
from precedence.review import rival
from precedence.review.rival_check import PAIR,REVERSE,read


class TestRival(unittest.TestCase):
    def test_controls(self):
        for mode,sign in product((0,1),(0,1)):
            rec=rival.active(lambda w:[z^sign for z in read(mode,[],w)])
            self.assertEqual(rec['work']['moves'],832)
            for n in (16,32):
                spec,log=rival.solve(rec['x'][:n],rec['y'][:n])
                self.assertEqual(spec,[mode,[]])
                self.assertTrue(log['shortcut'])

    def test_aliases(self):
        index=list(range(30))
        for i,j in permutations(index,2):
            expected=int(j==REVERSE[i])
            for m in (2,3):
                self.assertEqual(read(m,index,[i,j,i]),[0,expected,expected*(m==3)])
        for triple in combinations(range(30),3):
            if any(REVERSE[i] in triple for i in triple):
                continue
            edges=[PAIR[k] for k in triple]
            cycle=sorted(u for u,_ in edges)==sorted(v for _,v in edges)
            for m in (2,3):
                self.assertEqual(read(m,index,triple),[0,0,int(cycle)])
        q=[PAIR.index(e) for e in [(0,1),(0,2),(1,0),(2,0)]]
        self.assertEqual(read(2,index,q),read(2,REVERSE,q))
        self.assertEqual(read(3,index,q),[0,0,1,1])
        self.assertEqual(read(3,REVERSE,q),[0,0,1,0])

    def test_head_on_unusual_calibration(self):
        reports=[[1]*24,[0]*24]
        self.assertEqual(rival.flip(reports),0)
        reports[1][0]=1
        self.assertEqual(rival.flip(reports),1)


if __name__=='__main__':
    unittest.main()
