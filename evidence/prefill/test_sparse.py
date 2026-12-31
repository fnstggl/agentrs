import unittest
from random import Random
import numpy as np
from lab.sparse_writes import check,build,encode,membership,dispatch,conservative,empty
from lab.integer_batch import run
from lab.prefill import results,probe
from .evaluate import surgery
from .screen import links
from .host import output,reference,KINDS
from .review.partial import score


class Partial(unittest.TestCase):
    def test_full(self):
        rng = Random(199901)
        for k in KINDS:
            model,_ = reference(90800,k)
            converted = empty(model[1]) if k in KINDS[:3] else encode(links(model),np.full(21,k=='total'))
            np.testing.assert_equal(membership(converted),links(model))
            db = [[rng.randrange(7)]+[rng.randrange(175) for _ in range(12)] for _ in range(60)]
            trace = run(build(converted),db)
            for i,q in enumerate(db):
                self.assertEqual(trace[i].tolist(),[output(model,q[:j+1]) for j in range(13)])

    def test_capacity(self):
        model = [0,[1]*21,[(1<<21)-1-(1<<i) for i in range(21)]]
        vm = build(model)
        self.assertEqual(len(vm.initial),22)
        self.assertLessEqual(len(vm.ops)+21,256)
        a = surgery(vm.dump())
        self.assertEqual(a['restore'],vm.dump())
        q = [probe([(0,3),(0,4)],b) for b in range(21)]
        self.assertEqual(results(vm.dump(),q).tolist(),[score(model,z) for z in q])
        np.testing.assert_equal(results(a['cut'],q),results(build(empty()).dump(),q))
        for bad in [[0,[1]*21,[2**21]*21],[0,[True]*21,[1]*21],[1,[1]*21,[2]*21]]:
            with self.assertRaises(ValueError):
                build(bad)

    def test_forced(self):
        active = [0,[1]*21,[1<<r for r in range(21)]]
        words = [[1],[1,12]]+[probe([(0,2),(0,2)],0),probe([(2,4)],4)]
        y = [6-score(active,q) for q in words]
        self.assertIsNone(dispatch(words,y))
        m,details = conservative(words,y)
        self.assertEqual(m[2],[1]+[0]*20)
        self.assertEqual(m[1],[1]*21)
        self.assertEqual(details['viable'],[False,True])
        self.assertEqual(dispatch(words[:2],y[:2]),empty())
