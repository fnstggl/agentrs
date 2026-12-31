import unittest
import numpy as np
from lab.transmit import extract,read,rotate,bind
from lab.sparse_writes import empty,membership
from .screen import links
from .host import reference,KINDS
from .recipient import interface,instance,questions,answers


class Transfer(unittest.TestCase):
    def test_correspondence(self):
        for g in (11000,11001):
            w,r = interface(g)
            for k in KINDS:
                old,a = reference(g,k)
                new,b = instance(g,k,'shared')
                self.assertNotEqual(a,b)
                np.testing.assert_equal(links(new)[np.ix_(w,r)],links(old)[:14,:7])
                q = questions(g)
                if k in KINDS[:3]:
                    y = answers(g,k,'shared',q)
                    z,info = bind(None,q,y,[w,r],bytes(14))
                    self.assertTrue(info['direct'])
                    self.assertFalse(membership(z).any())

    def test_payload(self):
        z = empty()
        z[2][3] = (1<<14)|1
        z[1][3] = 1
        z[2][11] = 255
        sent = extract(z)
        self.assertEqual(len(sent),14)
        self.assertEqual(read(sent),(0,0,0,16385,0,0,0))
        self.assertEqual(read(rotate(sent))[3],16386)
        self.assertEqual(rotate(rotate(sent),13),sent)
        for msg in (bytes(13),bytes([255]*14),b'\x00\x40'*7):
            with self.assertRaises(ValueError):
                read(msg)
