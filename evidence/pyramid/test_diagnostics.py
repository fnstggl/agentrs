import unittest
from .service import serve
from .host import world,device,goals
from .buy import sequence
from .receivers import receiver
from .bind import wire
from .solve import forecast
from lab.averaging import execute
import numpy as np


class TestReuse(unittest.TestCase):
    def test_bind(self):
        x=goals(8004)[:2]
        for k in ('Flat','Flip','Tap','Drop','Carry'):
            p,ans=receiver(8004,k)
            s,sign=world(7004,k)
            if 'order' in s:
                s['kind']='drop' if k=='Carry' else 'carry'
            z=execute(wire(s,p),x)
            np.testing.assert_array_equal([ans(u) for u in x],z if sign else 7-z)
            self.assertRaises(ValueError,wire,s,[1]*27)

    def test_service(self):
        for k in ('Flat','Flip','Tap','Drop','Carry'):
            t=sequence('stars',device(world(80876,k)))
            t.update(g=80876,k=k,cost=dict(cpu=0,kib=0))
            for mode in ('stream','once'):
                for m,alt in [('incremental','fresh'),('replay','cache')]:
                    a,b=(serve(t,s,mode)['records'] for s in (m,alt))
                    for n in a:
                        self.assertEqual(a[n]['reply'],b[n]['reply'])
                        self.assertTrue(a[n]['ok'])
