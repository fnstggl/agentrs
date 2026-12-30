import unittest
from lab.graph import Program
from lab.integer_batch import run
import numpy as np
from . import host
from .compile import encode,build


class Routing(unittest.TestCase):
    def test_shared_and_ties(self):
        for h in (17651,17652,17653):
            opening,_,_,_=host.public(h)
            rules=host.draw(h)
            for pair in opening:
                self.assertEqual(host.answer(*rules['direct'],pair),host.answer(*rules['memory'],pair))
            for g,flip in rules.values():
                raw=build(g).dump()
                vm=Program.load(raw)
                for t in [2,4]:
                    queries=host.stream(h,'smoke',32,t)+host.stream(h,'tied',32,t,True)
                    words=[encode(q) for q in queries]
                    result=run(vm,words)[:,-8:]
                    expected=np.asarray([host.answer(g,flip,q) for q in queries])
                    np.testing.assert_equal(7-result if flip else result,expected)
                    for i in [0,3,31,54]:
                        self.assertEqual(result[i].tolist(),vm.run(words[i])[-8:])
                    self.assertEqual(len(words[0]),9*t+7)

    def test_discriminating_trial(self):
        # An earlier change alone can never alter an unconditional sorter.
        graph=[[[0,1,1],[2,3,0],[4,5,0],[6,7,1]]]
        x=list(range(8))
        y=x[::-1]
        g=build(graph)
        self.assertEqual(g.run(encode([x,x]))[-8:],x)
        self.assertEqual(g.run(encode([y,x]))[-8:],[1,0,2,3,4,5,7,6])
        self.assertEqual(g.run(encode([y,x,x]))[-8:],x)
        self.assertEqual(g.run(encode([x,y,x]))[-8:],[1,0,2,3,4,5,7,6])
        self.assertEqual(g.run(encode([[0]*8,x]))[-8:],x)
        self.assertEqual(g.run(encode([y,[0]*8]))[-8:],[0]*8)

    def test_rejects(self):
        with self.assertRaises(ValueError):
            build([[[0,1,0]]*4])
        with self.assertRaises(ValueError):
            encode([[0]*8,[2]*7+[8]])
        with self.assertRaises(ValueError):
            build([[[0,1,1],[2,3,0],[4,5,0],[6,7,0]]]+host.ORIGINAL)


if __name__=='__main__':
    unittest.main()
