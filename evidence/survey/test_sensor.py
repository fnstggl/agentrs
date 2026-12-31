from itertools import product
import unittest
import numpy as np
from .acquire import collect,replay
from .port import OPEN,model,prices
from .host import install,device,goals,measure
from .links import forecast,sites,infer,pairs
from lab.traverse import build,execute,fit


class Sensor(unittest.TestCase):
    def test_graph(self):
        g=9813
        orders=[*OPEN]+[[i]+list(m)*3 for i in (0,23,575) for m in product(range(4),repeat=4)]
        for k in ('Flat','Key','Lag','Run'):
            h,u,s=env=install(g,k)
            args=model(h,field=u.ravel().tolist() if h in ('lag','run') else None,
                       direction=u if h=='key' else None)
            vm=build(**args)
            for words in (orders,goals(g)):
                y=[measure(env,w) for w in words]
                z=execute(vm.dump(),words)
                self.assertEqual(s,fit(z,y))
                np.testing.assert_array_equal(z*s,y)
                np.testing.assert_array_equal(z,forecast(args,words))
                for w,t in zip(words[:12],z):
                    self.assertEqual(vm.run(w)[1:],t.tolist())

    def test_witness(self):
        u=np.zeros((24,24),np.int8)
        u[0,1]=1
        w=[0,0,2]+[1]*10
        for k,target in [('lag',1),('run',2)]:
            env=(k,u,1)
            y=[measure(env,a) for a in [*OPEN,w]]
            self.assertEqual(y[:2],[[1]*12]*2)
            self.assertEqual(y[-1][:2],[2,target])
            self.assertEqual(list(infer([*OPEN,w],y)),[k])

    def test_boundary(self):
        d=device(install(991,'Lag'))
        self.assertRaises(ValueError,d,OPEN[1])
        for w in OPEN:
            d(w)
        self.assertRaises(ValueError,d,OPEN[0])
        for j in range(30):
            d([575]+[0]*12)
        self.assertRaises(ValueError,d,[575]+[0]*12)
        self.assertEqual(prices(32)['actions'],480)
        self.assertEqual(sites([[0,2,3,0,1]]).tolist(),[[0,23,575,552,0]])

    def test_links(self):
        for b in ('strips','scatter','mesh','adapt'):
            for k in ('Lag','Run'):
                t=collect(8371,k,b)
                self.assertEqual(replay(t,b)['sha'],t['sha'])
                rule,f,s=install(8371,k)
                for n in (4,16,32):
                    x,y=t['x'][:n],t['y'][:n]
                    modes=infer(x,y)
                    self.assertIn(rule,modes)
                    z=modes[rule]
                    h=z['label']*(2*f.ravel()-1)
                    for i,size in enumerate(z['sizes']):
                        at=z['comp']==i
                        self.assertEqual(int(at.sum()),size)
                        self.assertEqual(len(np.unique(h[at])),1)
                    for m,a in modes.items():
                        p,q=pairs(x,m)
                        np.testing.assert_array_equal(1+(a['label'][p]!=a['label'][q]),np.abs(y))
