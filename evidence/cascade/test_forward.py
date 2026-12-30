import unittest
from random import Random
import numpy as np
from lab.graph import Program
from . import host
from .forward import VOCAB,Trial,forward,neighbors,sse,beam
from .compile import build,encode


class Test(unittest.TestCase):
    def test_words(self):
        rng=Random(383352)
        tests=host.stream(99111,'parity',7,17)
        graphs=[[]]+[[list(t)] for t in VOCAB]+[
          [list(rng.choice(VOCAB)) for j in range(8)] for k in range(40)]
        outputs=Trial(tests).predict(graphs)
        for g,v in zip(graphs,outputs):
            h=[s for w in tests for s in host.response(g,3,w)[1:]]
            a=build(g).dump()
            vm=Program.load(a)
            self.assertEqual(vm.dump(),a)
            actual=[q for w in tests for q in vm.run([encode(x) for x in w])]
            self.assertEqual([q+3 for q in actual],h)
            np.testing.assert_array_equal(v,actual)

    def test_twins(self):
        for j in range(20):
            b=j+100000
            g=host.draw(b)
            a,f,o,l=host.stimuli(b)
            self.assertEqual(host.response(*g['delay'],a[0]),host.response(*g['smooth'],a[0]))
            self.assertEqual(len(a+f+l),32)
            self.assertEqual(sum(map(len,o)),256)
        A=[[1,2,0]]
        B=[[1,3,0]]
        z=[0]*5
        tape=[[0,2,0,0,0]]+[z]*5
        self.assertEqual(host.response(A,0,tape),[0,0,4,0,0,0,0])
        self.assertEqual(host.response(B,0,tape),[0,0,2,1,0,0,0])
        self.assertEqual(host.response([],0,tape),host.response([],0,[z]*6))

    def test_invalid(self):
        for g in ([[3,4,0]],[[0,1,0]],[[4,2,4]],[[1,1,0]]*9):
            with self.assertRaises(ValueError):
                build(g)
        with self.assertRaises(ValueError):
            encode([0,0,0,0,3])

    def test_search(self):
        for g in ([],[[2,2,3]],[[1,1,2],[2,3,0],[4,2,2],[3,1,1]]):
            tests=host.stream(93639,'search',12)
            rows=[[w,host.response(g,2,w)] for w in tests]
            graphs,bank,bill=forward(rows)
            self.assertEqual(graphs['local'],bank[0])
            f=Trial(tests)
            y=f.predict([g])[0]
            if g:
                self.assertEqual(bill['loss'],int(sse(f.predict(bank[:1])[0],y)))
                self.assertLessEqual(bill['loss'],sse(f.predict([graphs['beam']])[0],y))
                lib=f.predict([graphs['library']])[0]
                self.assertEqual(bill['library']['cost'],int(sse(lib,y)))
                if len(g)==1:
                    self.assertEqual(bill['loss'],0)
                best,log=beam(f,y+12)
                for row in log:
                    v=f.batch(row['paths'])
                    self.assertEqual(sse(v,y+12).tolist(),row['error'])
            else:
                self.assertEqual(bank,[[]])
        self.assertTrue((0,8,9) in neighbors([0,9,8]))


if __name__=='__main__':
    unittest.main()
