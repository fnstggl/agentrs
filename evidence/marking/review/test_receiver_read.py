import unittest
from types import SimpleNamespace
import numpy as np
if __package__:
    from . import receiver_read as r
else:
    import receiver_read as r


class Transfer(unittest.TestCase):
    def test_nodes(self):
        for pos in range(3):
            for index in (-1,0,12,24,156,288,12167):
                z=r.vm.expression([7,10,pos,index],'track')
                self.assertEqual(r.recover(z),('0'+str(pos+1)) if index>=288 else '')
        self.assertEqual(r.recover(1),'')

    def test_static_stops(self):
        x=r.a.OPEN
        y=[[0]*8,[1]*8]
        data=r.s.Prefix(x,y)
        for packet in ('','01','02','03'):
            self.assertEqual(r.bind(data,None,packet,dict(loss=0,offers=[])),[0,-1,-1,-1])

    def test_force_even_with_tie(self):
        base=np.zeros((11880,2),np.uint8)
        data=SimpleNamespace(u=base,b=base,z=base,v=base[:12],y=base[0],
                            rows=np.column_stack((np.zeros(30,int),np.arange(30))))
        # Every parent and every restriction has zero error on these two orders.
        values=np.zeros((len(data.rows),3),np.float32)
        for pos in range(3):
            code,log=r.forced(data,values,pos)
            self.assertEqual(code,[0,0,pos,288])
            self.assertEqual([v['code'][1] for v in log['offers']],list(range(24)))
            self.assertEqual(log['loss'],0)
