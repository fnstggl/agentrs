import unittest
import numpy as np
from . import receiver,secondary,host,port
from .records import FIRST,read,units,digest,canonical


class Second(unittest.TestCase):
    def test_disclosure(self):
        t=read('buy-delay',secondary.LATE)
        for g,k in units(secondary.LATE):
            a=t[g,k]
            self.assertEqual(a['sha'],digest(canonical([a['x'],a['y']])))
            self.assertEqual(a['bill']['moves'],576)
            self.assertEqual(a['seals'],[digest(canonical([a['x'][:i+1],a['y'][:i]])) for i in range(32)])
            if k=='Window':
                b=t[g,'Motion']
                self.assertEqual(a['y'][:24],b['y'][:24])
                self.assertNotEqual(a['y'][24:],b['y'][24:])
                self.assertEqual(a['x'],b['x'])

    def test_slots(self):
        t=read('buy-recipient',secondary.RECEIVER)
        for g,k in units(secondary.RECEIVER):
            src,p=host.device(FIRST+g-secondary.RECEIVER,k)
            q,h=secondary.target(g,k)
            y=host.response(q,h,t[g,k]['x'])+host.noise(g)[:12]
            self.assertEqual(y.tolist(),t[g,k]['y'])
            self.assertEqual(t[g,k]['bill'],port.price(12))
            if k in ('Keep','Invert'):
                self.assertEqual(receiver.transmit(q),b'')
                self.assertEqual(src,q)
                continue
            self.assertTrue(h[1]*p[1]<0)
            self.assertNotEqual(q,src)
            self.assertEqual(receiver.transmit(q),receiver.transmit(src))
            if k=='Rebind':
                continue
            msg=receiver.transmit(q)
            self.assertEqual(len(msg),2)
            self.assertEqual(receiver.decode(msg),[tuple(z[:2]) for z in q])
            self.assertNotEqual(receiver.wrong(msg),msg)
            self.assertEqual(len(receiver.wrong(msg)),len(msg))
        for m in (bytes([13,0]),bytes(1),bytes(3)):
            with self.assertRaises(ValueError):
                receiver.decode(m)
