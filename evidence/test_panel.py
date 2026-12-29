import unittest
from lab.panel import compare,prepared,fast,paired_update,archive,tensors
from lab.heads import model,act
from lab.core import update,zero
from unittest.mock import patch
import numpy as np
from lab.cost import Meter
from lab.rollout import panel
from lab.run import episode


class Panel(unittest.TestCase):
    def test_port(self):
        with patch('lab.panel.weights',return_value=model(101)):
            arms,info=prepared('fixture',101,100,8)
        b=panel(8088,1,4)[0]
        for a in arms.values():
            r=episode(b,a)
            q=episode(b,a,scorer=fast)
            for k in ('log','table','quality','state','cost','grading'):
                self.assertEqual(q[k],r[k])
        r=compare(101,100,arms,info,2,(0,2))
        self.assertEqual(len(r['cases']),4)
        self.assertEqual(r['structural'],'untested')
        self.assertEqual({x['cap'] for x in r['cases']},{0,2})
        self.assertTrue(all(x['common']>0 for x in r['cases']))

    def test_full_gradient(self):
        w=model(337)
        m=Meter()
        rows=archive(12219,9,m)
        trace=tensors(rows)
        diff=np.array([r[-1]-r[-2]-.03 for r in rows])
        def objective():
            h=zero(len(rows))
            pol=[]
            prev=None
            for i,f in enumerate(trace.frames):
                h,z,_=update(w,h,f[0],prev)
                legal=np.zeros((len(rows),9),bool)
                legal[:,8]=True
                if i:
                    legal[:,6]=True
                else:
                    legal[:,:6]=True
                pol.append(act(w,h,z,legal)[0])
                prev=f[2]
            u=diff*pol[1][:,6]-.005
            return -(pol[0][::6,:6]*u.reshape(-1,6)).sum()/9
        with patch('lab.panel.Adam.apply') as step:
            paired_update(w,rows,trace,m,1)
            gradients=step.call_args.args[1]
        for name in ('score','candidate','obs','joint'):
            g=gradients[name]
            self.assertGreater(np.linalg.norm(g),0)
            d=g/np.linalg.norm(g)
            old=w[name].copy()
            w[name]=old+.001*d
            a=objective()
            w[name]=old-.001*d
            b=objective()
            w[name]=old
            self.assertAlmostEqual((a-b)/.002,float(np.linalg.norm(g)),delta=.00004)
