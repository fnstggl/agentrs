"""Small checks independent of generated installations except explicit tampering."""
from itertools import product
import os
from pathlib import Path
import unittest
import numpy as np
if __package__:
    from . import geometry_read as g,order_read as o
else:
    import geometry_read as g,order_read as o
m=g.m
b=g.b


class Resolver(unittest.TestCase):
    def test_last_bound(self):
        # Third token changes the same key, fourth a different one.
        w=[0,3,1,2]
        rules=[['Choose',[0,1]],['Revise',[0,1]]]*3
        z,c=m.run(m.build(rules),(tuple(w),tuple(w[:2]),(),(3,2)))
        self.assertEqual(z,[3,0,0,3])
        self.assertLessEqual(c['nodes'],240)
        self.assertEqual(c['cells'],12)
        self.assertRaises(ValueError,m.build,[['Choose',[1,1]]]*6)
        for line in ([20],[True],[-1],[1]*9):
            self.assertRaises(ValueError,m.validate,line,8)

    def test_finite_gram(self):
        # Average over every three-format word, including all flag patterns.
        supports=[{i for i in range(3) if mask>>i&1} for mask in range(8)]
        modes=('Choose','Revise')
        rules=list(product(modes,supports))
        for n in (1,2,3):
            answer=np.array([[m.vote(w,k,s) for k,s in rules] for w in product(range(6),repeat=n)])
            inner=answer.T@answer
            for i,(k,s) in enumerate(rules):
                for j,(q,t) in enumerate(rules):
                    a,c=g.product_count(len(s),len(t),len(s&t),k!=q,[n],3)
                    self.assertEqual(a*len(answer),inner[i,j]*c)

    def test_duplicate_mass(self):
        core=b.library(os.environ['RESOLVER_REVIEW'])
        x=[[],[1],[1]]
        c,info=b.posterior(core,x,[0,1,0])
        d,other=b.posterior(core,x,[1,0,1])
        self.assertEqual(info,other)
        self.assertTrue(np.array_equal(c,d))
        self.assertEqual(info['mass'],[0.,0.,.5,.5])
        # Two opposite replies require exactly one or two supporting
        # routes. Each such triple has likelihood 2/9 under either law.
        self.assertAlmostEqual(info['evidence'],.4*(1-.3**3-.7**3)*2/9)
        self.assertEqual(info['positive'][2],36*84*85//2+84*36*37//2)
        _,z=b.posterior(core,x,[0,1,1])
        self.assertAlmostEqual(z['evidence'],.4+.2*.3+.4*(.3**2+.3*.7/3))

    def test_order_costs(self):
        patterns=o.patterns().astype(int)
        self.assertEqual(len(set(map(bytes,patterns))),2447)
        for line in patterns:
            n=np.flatnonzero(line)[-1]//2+1
            self.assertLessEqual(n+sum(line[::2]!=line[1::2]),8)

    def test_tamper(self):
        folder=Path('resolver')
        row=m.archive(folder,'tapes','passive')[0]
        x,y=m.history(row,'passive')
        row['bill']['16']['actions']+=1
        self.assertRaisesRegex(ValueError,'tariff',m.history,row,'passive')
        row['bill']['16']['actions']-=1
        y[3]^=1
        row['sha']=m.sha([x,y])
        self.assertRaisesRegex(ValueError,'public replies',m.history,row,'passive')
        row=m.archive(folder,'tapes','passive')[0]
        f=m.archive(folder,'search','passive')[0]
        trial=m.archive(folder,'grade-search','passive')[0]
        trial['caps']['frozen']['base']['head']^=1
        self.assertRaisesRegex(ValueError,'evaluation',m.solution,row,f,trial,'passive')


if __name__=='__main__':
    unittest.main()
