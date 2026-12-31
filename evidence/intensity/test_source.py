"""Falsifiers for delayed mixing, deployment, public framing and billing."""
import unittest
import numpy as np
from . import host,port,compile
from .records import units,canonical,digest
from lab.integer_batch import run
from lab.graph import Program


class Source(unittest.TestCase):
    def test_loader(self):
        for g,k in units():
            sp,b=host.device(g,k)
            inp=host.goals(g)
            gold=host.response(sp,b,inp)
            obj=compile.emit(sp)
            pr=Program.load(obj['raw'])
            self.assertEqual(pr.dump(),obj['raw'])
            self.assertEqual(obj['sha'],digest(obj['raw'].encode()))
            xt=port.pack(inp)
            out=run(pr,xt)[:,1::2]
            self.assertTrue(np.array_equal(pr.run(xt[0].tolist())[1::2],out[0]))
            f=port.unpack(out)
            self.assertTrue(np.allclose(gold,b[0]+f@b[1:]))
            self.assertTrue(np.all(abs(gold-(gold+161))>160))
            self.assertLessEqual(obj['work'],65536)
            self.assertLess(len(obj['raw']),1000000)

    def test_twins(self):
        for g,_ in units()[::5]:
            a,c=(host.device(g,k) for k in ('Window','Motion'))
            self.assertTrue(np.array_equal(host.response(*a,port.OPEN),
                                           host.response(*c,port.OPEN)))
            # An isolated excitation starting from rest has the same entire trace.
            x=[[1]+[0]*7]
            self.assertTrue(np.allclose(host.response(*a,x),host.response(*c,x)))
            z=np.arange(1,4097)[:,None]*np.ones((1,8),int)
            self.assertTrue(np.any(abs(host.response(*a,z)-host.response(*c,z))>320))
            self.assertTrue(np.any(abs(host.response(*a,x+[[0]*8])[0,1:]
                                      -host.response(*a,x+[[0]*8])[1,1:])>1e-6))

    def test_guard(self):
        for v in (-1,4097,False,2.0):
            with self.assertRaises(ValueError):
                port.word([v]*8)
        for v in ([3,0,[1]*12],[1,1,[9]*12],[4,1,[1]*12],[1,1,[1]*13]):
            with self.assertRaises(ValueError):
                compile.emit([v,v])
        self.assertEqual(port.price(32)['moves'],576)
        self.assertEqual(port.price(16)['readings'],128)
        with self.assertRaises(ValueError):
            port.unpack(np.array([39999]))
        for z in (0,1,4096):
            self.assertEqual(port.pack([[z]])[0].tolist(),
                             {0:[0,65],1:[1,66],4096:[64,129]}[z])
