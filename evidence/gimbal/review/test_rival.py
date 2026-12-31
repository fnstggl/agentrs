from itertools import permutations
import json
import unittest

import numpy as np

if __package__:
    from . import rival
    from .rival_fixtures import M,sample,render,fit,witness,acquire
else:
    import rival
    from rival_fixtures import M,sample,render,fit,witness,acquire


class RivalTests(unittest.TestCase):
    def test_equivalence(self):
        self.assertEqual(len(M),24)
        plain=[2,[1]*12,[0]*12,[]]
        altered=[3,[1]*12,[1]*12,[1]*12]
        self.assertIsNone(witness(plain,altered))
        a,b=next((i,j) for i in range(1,24)for j in range(1,24)
                 if not np.array_equal(M[i]@M[j],M[j]@M[i]))
        p=[a,b]+[0]*10
        origin=[2,p,[0]*12,[]]
        identity=[2,p,[0,0]+[1]*10,[]]
        switched=[3,p,[0]*12,[0,0,1]+[0]*9]
        self.assertIsNone(witness(origin,identity))
        word=witness(origin,switched)
        self.assertEqual(len(word),3)
        self.assertNotEqual(render(origin,word),render(switched,word))

    def test_single_key(self):
        x=rival.OPEN+[[9+j%9 for j in range(8)] for _ in range(14)]
        p=[2,[6]*12,[0]*12,[]]
        y=[[.97*z-.1 for z in render(p,row)] for row in x]
        _,w=rival.solve(x,y)
        self.assertEqual(w['expansions'],24+47+94)
        self.assertEqual(w['collapsed'],3)
        self.assertEqual(w['pruned'],0)
        self.assertEqual(w['order'][:2],[1,0])
        self.assertAlmostEqual(sum(w['law_mass']),1.)
        self.assertAlmostEqual(w['law_mass'][2],w['law_mass'][3])
        self.assertAlmostEqual(w['output_loss'],0.,places=7)

    def test_prefix_order(self):
        rng=np.random.default_rng(25519)
        x=rival.OPEN+rng.integers(45,size=(14,8)).tolist()
        s,g,b=sample(25519,3)
        y=[[g*v+b for v in render(s,word)] for word in x]
        model,w=rival.solve(x,y)
        def score(order):
            keys={0}
            u=0
            for k in order:
                keys.add(k)
                for word in x:
                    seen=set()
                    for token in word:
                        key,a=divmod(token,9)
                        if key not in keys:
                            break
                        if key:
                            seen.clear()
                        u+=1 if a in seen else 3
                        seen.add(a)
            return u
        self.assertEqual(score(w['order'][:4]),max(map(score,permutations([1,2,3,4]))))
        self.assertEqual(sum(sum(l)for l in w['dropped']),w['pruned'])
        self.assertLessEqual(w['bounded'],w['pruned'])
        scale,bias=fit(model,x,y)
        sse=sum((scale*u+bias-z)**2 for a,d in zip(x,y)for u,z in zip(render(model,a),d))
        self.assertAlmostEqual(sse,w['output_loss'],places=7)

    def test_tape(self):
        s,g,b,x,y,_=acquire(87305,3,'active')
        replay=acquire(87305,3,'active')
        self.assertEqual([x,y],[replay[3],replay[4]])
        result,log=rival.solve(x[:16],y[:16])
        json.dumps(log,allow_nan=False)
        self.assertIsNone(witness(s,result))
        self.assertGreaterEqual(log['projected_gain'],log['medoid_gain'])
        self.assertEqual((result,log),rival.solve(x[:16],y[:16]))

    def test_rejections(self):
        x=rival.OPEN*8
        y=[[0.]*8]*16
        for words,readings in [(x[:-1],y),(x[:-1]+[[117]*8],y),
                               (x,y[:-1]+[[float('nan')]*8]),(x[::-1],y)]:
            with self.assertRaises(ValueError):
                rival.solve(words,readings)
