import json
import unittest
from pathlib import Path
from lab.cofactors import *
from counts.recheck import deck
from counts2.trial import ask,operators

class Operators(unittest.TestCase):
    def test_index(self):
        x=np.array(deck(31,12))
        for g in (0,7,11):
            s,z=projected(x,g)
            for j in (0,100,329):
                for b in range(2):
                    for r in range(12):
                        v=[sum(((i>>a)&1)<<t for t,a in enumerate(s[j])) for i in x[r] if (i>>g)&1==b]
                        self.assertEqual(((z[j,b]>>(r*5))&31).tolist(),np.bincount(v,minlength=16).tolist())
    def test_closure(self):
        self.assertEqual(len(grammar()),2154)
        for ops,n in [([8,14],52),([6,8,14],243)]:
            known=closure(ops)
            self.assertEqual(len(known),n)
            for t in known:self.assertTrue(all(g in ops for _,_,g in preferred(t,ops)))
        maj=sum(int(((i&7).bit_count()>=2)^(i>>3))<<i for i in range(16))
        self.assertFalse(factor(maj))
    def test_cut(self):
        m=(3,(1,2,4,5),28662,(0,2,4,5),31710)
        a,b=[compile_vm(m,c,[8,14],[8,14]) for c in [False,True]]
        self.assertEqual(sum(v!=w for v,w in zip(json.loads(a)['nodes'],json.loads(b)['nodes'])),1)
        z=Program.load(a).run(list(range(4096)))
        self.assertTrue(np.array_equal(predict(m,np.arange(N)),z))
        self.assertNotEqual(z,Program.load(b).run(list(range(N))))
        self.assertEqual(operators(m,[8,14]),[6,14])
    def test_question(self):
        a,b=(0,(),0,(),1),(1,(),0,(),1)
        batches=[[4*i for i in range(31)],[4*i+1 for i in range(31)]]
        self.assertEqual(ask([a,b],batches,Counter()),(1,[31,0],[0,2]))
        self.assertEqual(ask([a],batches,Counter())[0],0)
    def test_recovered_memory(self):
        r=json.loads(Path('counts2/smoke/331_exchange.json').read_text())
        m=r['models']['live']
        self.assertEqual(operators(m,r['ops']),[6,8,14])
        self.assertEqual(r['acquired'],[1,8,9])
