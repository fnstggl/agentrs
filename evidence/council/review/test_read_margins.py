"""Checks for the receipt reader on independent, untrained fixtures."""
import unittest
import numpy as np
import torch
from council import network
if __package__:
    from . import read_margins as m
else:
    import read_margins as m


class Margins(unittest.TestCase):
    def test_label_count(self):
        torch.set_num_threads(1)
        torch.manual_seed(512)
        model=network.Preference().eval()
        x,y=m.p.generated(8,5)[0]
        renumber={i:(2*i if i else i) for i in range(13)}
        inputs=[[renumber[i] for i in w] for w in x]
        table={(2,'live'):(model,'fixture')}
        for n in (4,16,32):
            a,b,c=m.forecast(table,2,'fresh',inputs[:n],y[:n])
            self.assertEqual(a.shape,(25,25))
            self.assertEqual(a.dtype,np.int32)
            q,r=m.independent.infer(network.encode(model),inputs[:n],y[:n])
            self.assertLessEqual(np.abs(a-m.quantize(q)).max(),1)
            self.assertAlmostEqual(r,b,places=5)
            self.assertEqual(len(c),64)
            self.assertTrue(np.array_equal(a,-a.T))
        dummy=m.forecast(table,2,'flat',inputs,y)
        self.assertFalse(dummy[0].any())
        self.assertEqual(dummy[1:],(0.,None))

    def test_ballot_direction(self):
        first=''.join(chr(97+i) for i in range(1,25))
        weights=np.sign(np.arange(25)[:,None]-np.arange(25)[None,:]).astype(np.int32)
        self.assertEqual(m.utility('-'+first,weights),276)
        self.assertEqual(m.utility('+'+first*2+first[::-1],weights),276)
        self.assertEqual(m.utility('-'+first[::-1],weights),-276)
        self.assertRaises(ValueError,m.utility,'-'+'b'*24,weights)
        self.assertRaises(ValueError,m.source,{},1,'unknown')


if __name__=='__main__':
    unittest.main()
