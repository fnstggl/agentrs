import unittest,json
from pathlib import Path
import numpy as np
from lab.rays import Region,compile_affine
from lab.ray_policy import open_probe
from lab.quotient import meet,ROOT
from lab.ray_read import audit
from scipy.optimize import linprog

class Cuts(unittest.TestCase):
    def test_conflict(self):
        r=Region(ROOT)
        self.assertTrue(r.add(3,0))
        self.assertFalse(r.add(5,1))
        self.assertTrue(r.add(7,1))
        self.assertIsNone(open_probe(r))

    def test_each_pivot(self):
        g=(16,40,130,325)
        r=Region(g)
        w=[13,9,8,6,37]
        constraints=[]
        for t in range(36):
            j=open_probe(r)
            if j is None:break
            self.assertTrue(r.forecast()[1][j])
            a=int(r.z[j]@w>0)
            constraints.append((1-2*a)*r.z[j])
            self.assertTrue(r.add(j,a))
            if t not in [4,11,16]:continue
            f,amb=r.forecast()
            for i in range(0,512,5):
                ans=[]
                for b in [0,1]:
                    A=constraints+[(1-2*b)*r.z[i]]
                    ans.append(linprog([0]*5,A_ub=A,b_ub=-np.ones(len(A)),bounds=(1,None)).success)
                self.assertEqual(all(ans),bool(amb[i]))
        self.assertIsNone(open_probe(r))
        p=compile_affine(g,(r.solution(),0))
        for j in range(512):
            self.assertEqual(p.run([j])[0],int(r.z[j]@w>0))

    def test_conditional_only(self):
        h=json.loads(Path('rays/300.json').read_text())
        audit(h)
        j=h['jobs']['rewired']
        self.assertEqual(j['status'],'determined')
        self.assertGreater(j['minimum'],0)
        self.assertGreater(j['scores']['live32'][1],0)
        h['jobs']['stress']['trace'][0][4]=[1]*5
        h['jobs']['stress']['trace'][0][5]=[1]*5
        with self.assertRaises(AssertionError):audit(h)
