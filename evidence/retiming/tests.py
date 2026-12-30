import unittest
from itertools import product
from panel import circuit,oracle
from splice import splice,sites,bypass
from lab.graph import Program
from edits import fitted

class Mechanics(unittest.TestCase):
    def test_static(self):
        for kind in ('overflow','less','pair'):
            p=circuit(kind)
            for x in range(16):
                self.assertEqual(p.run((x,))[-1],oracle(kind,-1,(x,x)))
            print(kind,len(p.ops),'sites',len(list(sites(p))))
    def test_semantics(self):
        p=Program(dict(nodes=[['input'],['constant',1],['compare',0,1],
             ['select',2,0,1]],initial=[],out=3))
        e=next(e for e in sites(p) if len(e[1])>1)
        q=splice(p,e)
        for w in product([0,1],repeat=3):
            self.assertEqual(q.run(w)[-1],p.run(w[:-1])[-1])
            self.assertEqual(bypass(q,e[1]).run(w),p.run(w))

if __name__=='__main__':unittest.main()
