import unittest
import numpy as np
from . import service,recipient,late,host
from .effects import init
from .buy import collect


class Other(unittest.TestCase):
    def test_socket(self):
        g=692359
        for k in ['Through','Staged']:
            u,v=recipient.sockets(g)
            p,h=recipient.equipment(g,k,'shared')
            q,t=host.device(g-100,k)
            a=recipient.fragment(q,u)
            self.assertEqual(a,recipient.fragment(p,v[:15]))
            self.assertEqual(a,recipient.unpack(recipient.packet(a)))
            self.assertEqual(len(recipient.packet(a)),len(recipient.packet(recipient.wrong(a))))
            self.assertNotEqual(h,t)

    def test_reveal(self):
        g=692479
        a,b=[late.orders(g,k) for k in ['Through','Staged']]
        self.assertEqual(a['y'],b['y'])
        self.assertNotEqual(a['branches']['actual']['y'][0][0],b['branches']['actual']['y'][0][0])
        for k in ['Through','Staged']:
            p,h=host.device(g,k)
            z=dict(mode=p[0],offers=[],errors=[])
            x=a['x']+a['branches']['actual']['x']
            late.insert(z,p,x,host.response(p,h,x).tolist())
            self.assertEqual(z['errors'],[0])

    def test_service(self):
        t=collect([2,list(range(30))],1,'uniform',777)
        for rule in ['retain','cache','erase','incremental']:
            state=b'{}'
            for n in service.TIMES:
                x,y=t['x'][:n],t['y'][:n]
                v,state,w=service.decide(x,y,state,init(8),rule)
                if rule!='incremental':
                    self.assertEqual(service.errors(v['spec'],x,y),w['chosen']['error'])
                else:
                    self.assertEqual(v['spec'],service.pool.solve(x,y,'mass')[0])
