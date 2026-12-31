"""Synthetic controls for independent lowering and mixed local interactions."""
from copy import deepcopy
import unittest
import numpy as np
if __package__:
    from .read_assembly import lower,physical,predictions,plan_state
else:
    from read_assembly import lower,physical,predictions,plan_state


class TestSparse(unittest.TestCase):
    def test_coincident(self):
        # At tick two, all three proposals occupy site 2. The first two
        # cancel. Movers 1 and 2 both acquire a hold and release next tick.
        rows=[[1,1,-1]+[0]*4,[0,0,1]+[0]*4,[-1,-1,1]+[0]*4]+[[0]*7]*3
        spec=[[1,12],rows]
        x=np.array([[1,2,3+8*i] for i in range(13)]*13)
        end=np.full(len(x),2)
        held,mem=physical(spec,x)
        self.assertEqual(mem[0,1].tolist(),[1,2,2,6,8,10,1,1])
        self.assertEqual(mem[0,2].tolist(),[0,2,2,6,8,10,0,0])
        no,disabled=physical(spec,x,True)
        self.assertEqual(disabled[0,1,:3].tolist(),[2,2,2])
        self.assertFalse((held==no).all())
        base=lower(spec)
        for tag in ('intact','cut','sham','restore'):
            q=lower(spec,tag)
            self.assertEqual(q['charge'],base['charge'])
            self.assertEqual(q['raw']==base['raw'],tag in ('intact','restore'))
            out=predictions(dict(q,spec=spec),x,end,tag=='cut')
            self.assertTrue(np.array_equal(out,(no if tag=='cut' else held)[:,-1]))
        with self.assertRaises(ValueError):
            predictions(dict(base,spec=spec),x,end,True)

    def test_domain(self):
        for indices in ([2,1],[1,2],[0],[31],[True],[5,5]):
            with self.assertRaises(ValueError):
                lower([indices,[[0]*7]*6])
        x=[[],[[0]*7]*6]
        self.assertEqual(lower(x,'sham')['raw'],lower(x,'cut')['raw'])

    def test_path(self):
        path=dict(programs=[[]],events=[],cumulative=[0.],agreements=[16],paid=0,best=0)
        self.assertEqual(plan_state(path,[1]*16),1)
        for name,value in (('best',1),('agreements',[17]),('cumulative',[1.])):
            with self.assertRaises(ValueError):
                plan_state(path|{name:value},[1]*16)


if __name__=='__main__':
    unittest.main()
