import unittest
import numpy as np
from . import host,port,grade
from .compile import emit
from .records import RULES


class Source(unittest.TestCase):
    def test_reference(self):
        for g in (1091992,1091993):
            for k in RULES:
                d=host.device(g,k)
                x,y=host.goals(g,k)
                v=emit(host.reference(d))
                raw=v['raw']
                pred=grade.endpoints(raw,x)
                np.testing.assert_array_equal(np.roll(pred,d['shift'],axis=1),y)
                paid=[[1]*3,[2]*3]+x[:14,:3].tolist()
                reply=[host.answer(d,z) for z in paid]
                c,loss=grade.refit(raw,paid,reply)
                self.assertEqual((c,loss[c]),(d['shift'],0))
                self.assertEqual(v['cells'],6 if k=='Sticky' else 0)

    def test_collision(self):
        # Profiles with identical Static responses to all offers.
        a=list(range(8))
        u=[a,[1,0,3,2,4,5,6,7]]+[a]*4
        v=[[0,1,3,2,4,5,6,7],[1,0,2,3,4,5,6,7]]+[a]*4
        xs=np.array([[1,1,i] for i in range(1,256)])
        def bins(profile,m,x):
            return grade.endpoints(emit([m,profile])['raw'],np.array(x))
        np.testing.assert_array_equal(bins(u,0,xs),bins(v,0,xs))
        q=[[12,12,7]]
        self.assertEqual(bins(u,1,q).tolist(),[[0,1,5,0,0,0,0,0]])
        self.assertEqual(bins(v,1,q).tolist(),[[1,0,5,0,0,0,0,0]])
        for m in (0,1):
            law=[[1,1,255],[2,2,255]]
            f=bins(u,m,law)
            self.assertEqual(bool((f[0]!=f[1]).any()),bool(m))
        # No static head separates these identical last offers.
        z=[[1,3,3],[2,3,3]]
        self.assertEqual(bins(u,1,z).tolist(),[[6,0,0,0,0,0,0,0],[0,6,0,0,0,0,0,0]])

    def test_invalid(self):
        for x in ([1,2],[-1,2,3],[1,1,256],[True,1,1]):
            with self.assertRaises(ValueError):
                port.order(2,x)
        for ranks in ([],[[0]*8]*6,[list(range(8))]*7):
            with self.assertRaises(ValueError):
                emit([1,ranks])
