import json
import unittest
from pathlib import Path
from lab.delayed_residual import infer,emit,reversible
from lab.delayed_challenge import unobserved
from residuals.check import samples,answer
from residuals.proof import compare

class Hidden(unittest.TestCase):
    def test_operator(self):
        self.assertFalse(reversible([8,14]))
        self.assertEqual(reversible(range(16)),[6])

    def test_depth(self):
        for w,n in [([1,0,0],0),([1,1,0],1),([1,1,1],2)]:
            m,_=infer(list(samples(832,w,16,24)),[6,14],8,cap=2)
            self.assertEqual(n,len(m[0])-1)
            self.assertIsNone(compare(emit(m),w)[0])
            for i in range(n):
                self.assertIsNotNone(compare(emit(m,i),w)[0])

    def test_repair(self):
        r=json.loads(Path('residuals/certificates.jsonl').read_text().splitlines()[5])
        w=r['weights']
        m=r['m']
        x,p,i,alt=unobserved(m,list(samples(832,w,16,24)))
        self.assertEqual(x,[7,7,2,0,0])
        self.assertEqual(i,26)
        self.assertEqual(p[1],answer(x,w))
        self.assertIsNone(compare(emit(alt),w)[0])
        self.assertIsNotNone(compare(emit(m),w)[0])
