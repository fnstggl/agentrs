"""Synthetic retry aliases, cut inversion and data corruption tests."""
import json
import unittest
from copy import deepcopy

if __package__:
    from . import execution_check as e
else:
    import execution_check as e


A=[[2,1,3,1],[4,1,5,1],[6,1,7,1]]
D=[[2,1,3,0],[4,1,5,1],[6,1,7,1]]
L=['latch',A,D]
R=['recheck',A,D]
NOW=(456,901,1412,901)
LATE=(456,901,1408,901,1988,901)
EARLY=(965,456,965)


class Execution(unittest.TestCase):
    def test_alias(self):
        pool=[[7,R],[2,L]]
        self.assertEqual(e.ranks(pool,L),dict(exact=[2],short=[1,2],full=[2]))
        self.assertEqual(e.equivalent(e.wire(['latch',A,A]),e.wire(['recheck',A,A])),(True,True))
        with self.assertRaises(ValueError):
            e.ranks([[7,R],[2,R]],R)
        with self.assertRaises(ValueError):
            e.ranks(list(reversed(pool)),L)

    def test_status(self):
        for model,later in [(L,1),(R,0)]:
            key=e.wire(model)
            for op in ('','sham','restored'):
                self.assertEqual(e.responses(key,op,(NOW,LATE,EARLY)),[1,later,1])
            self.assertEqual(e.responses(key,'cut',(NOW,LATE,EARLY)),[0,0,1])
            raw=e.wire(e.graph(key,'')[0])
            cut,i=e.edit_graph(raw,'cut')
            sham,j=e.edit_graph(raw,'sham')
            self.assertNotEqual(i,j)
            self.assertEqual((len(cut)-len(raw),len(sham)-len(raw)),(1,0))
            self.assertEqual(e.edit_graph(raw,'restored'),(raw,i))
            with self.assertRaises(ValueError):
                e.edit_graph(cut,'cut')
        for mode in ['linear','route']:
            key=e.wire([mode,[],[]])
            for op in e.EDITS:
                self.assertEqual(e.graph(key,op)[4:],e.graph(key,'')[4:])

    def test_new_sign(self):
        # A strong perturbation may change the calibrated reversal.
        words=((453,),(449,))+(NOW,)*30+(LATE,)*256
        key=e.wire(L)
        labels,truth=[1]*16,[1]*256
        before,_=e.assess(key,'',words,16,labels,truth,[])
        after,_=e.assess(key,'cut',words,16,labels,truth,[])
        self.assertEqual((before['sign'],before['paid']),(0,[0,16]))
        self.assertEqual((after['sign'],after['paid']),(1,[14,2]))
        self.assertEqual(after['answers'],before['answers'])
        changed=deepcopy(after)
        changed['answers'][3]^=1
        with self.assertRaises(ValueError):
            e.match(after,changed)


if __name__=='__main__':
    unittest.main()
