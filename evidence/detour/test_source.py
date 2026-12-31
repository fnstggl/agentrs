import unittest
import numpy as np
from lab.integer_batch import Program,run
from itinerary import port
from . import host
from .records import RULES
from .compile import emit


class Source(unittest.TestCase):
    def test_predecessor(self):
        pages=[[1]+port.IDENTITY,[0,1,0,0,3]+[3]*4+list(range(4))*4]
        for k,z in [('Return',[3,1]),('Stay',[1,1])]:
            d=dict(rule=k,word=[0,0]+[12]*7,offset=0)
            for i in range(2):
                self.assertEqual(host.answer(d,port.info(i)),[i,i+1])
            self.assertEqual(host.answer(d,pages),z)
            p=Program.load(emit(host.reference(d))['raw'])
            np.testing.assert_array_equal(run(p,port.paid([pages]))[:,-1],z)
            for root in (1,2):
                trace=[]
                host.visit(d,root,pages[1],trace)
                self.assertEqual(trace[1],[root,0,1,int(k=='Return' and root==1),z[root-1]])

    def test_host(self):
        for g in (997202,997203,997204):
            for k in RULES:
                d=host.device(g,k)
                x,y=host.goals(g,k)
                v=emit(host.reference(d))
                p=Program.load(v['raw'])
                q=run(p,port.stream(x))[:,-1]
                np.testing.assert_array_equal((q+d['offset'])%4,y)
                z=x[:16,:2,:].tolist()
                targets=np.array([host.answer(d,h) for h in z])
                a=run(p,port.paid(z))[:,-1].reshape(-1,2)
                np.testing.assert_array_equal((a+d['offset'])%4,targets)

    def test_invalid(self):
        for bad in ([1,[1]],[-1,[2]*9],[0,[30]*9],[1,[4]*8],[0,[True]*9]):
            with self.assertRaises(ValueError):
                emit(bad)
