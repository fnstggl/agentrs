import unittest
import numpy as np
from . import train,credit,edits,port
from lab.integer_batch import Program,run


class Contact(unittest.TestCase):
    def test_all_links(self):
        rng=np.random.default_rng(8444)
        v=np.vstack([edits.SINGLES,edits.PAIRS])
        t=rng.integers(-1,2,(1,1,6,7),dtype=np.int8)
        x=rng.integers(8,size=(1,12,6))
        x[0,:,-1]=np.arange(12)
        p=edits.simulate(t,v[None],x)[0]
        self.assertEqual(len(p),451)
        for i,edge in enumerate(v.tolist()):
            g=edits.emit([edge,t[0,0].tolist()])
            vm=Program.load(g['raw'])
            self.assertEqual(vm.run(port.encode(x[0]).tolist()[i%12])[-1],int(p[i,i%12]))
            if i%38==0:
                self.assertEqual(run(vm,port.encode(x[0]))[:,-1].tolist(),p[i].tolist())

    def test_cold_credit(self):
        state=train.empty()
        _,first=train.update(1132,1,state)
        restored=train.decode(dict(state={k:v.tobytes().hex()for k,v in first.items()},stat=train.seal(first)))
        one,a=train.update(1132,2,first)
        two,b=train.update(1132,2,restored)
        self.assertEqual(one,two)
        self.assertEqual(train.seal(a),train.seal(b))

    def test_future(self):
        (f,t,s,links),_=train.batch(1106,3)
        zero=credit.estimates(credit.coefficients(train.empty()),f,links)
        self.assertTrue((credit.choose(zero['learned'])==0).all())
        self.assertTrue((t[:,0]==0).all() and (s[:,0]==0).all())
        self.assertFalse(np.array_equal(t,s))

    def test_invalid(self):
        for pair in ([0,1],[1,2],[31,0],[2,1],[-1,2]):
            with self.assertRaises(ValueError):
                edits.emit([pair,[[0]*7]*6])
