import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
from lab.graph import Program
from lab.integer_batch import run
from . import port,host,grade,records,exposure
from .compile import emit


class TestSource(unittest.TestCase):
    def test_contract(self):
        x=port.OPEN+[[4]*35]
        port.check(x,[[0]*4]*3)
        for bad in ([3]*34,[True]*35,[8]*35,[0]*36):
            with self.assertRaises(ValueError):
                port.order(3,bad)
        with self.assertRaises(ValueError):
            port.order(1,[0]*35)
        for s in ([],[[0,1]],[[32]],[[0],[0],[1]],[[1],[0],[2]],[[False]]):
            with self.assertRaises(ValueError):
                emit(s)

    def test_old_and_new(self):
        r=np.random.default_rng(77)
        x=r.integers(8,size=(9,51)).tolist()
        for s in ([[0]],[[31]],[[1],[2,3,4],[7,8,11,21,27]],
                  host.device(37,'Deep')[0],host.device(201,'Wide')[0]):
            v=emit(s)
            z=grade.bits(v['raw'],x)
            y=np.asarray([host.answer((s,0),w)for w in x])
            self.assertTrue(np.array_equal(z,y))
            self.assertTrue(np.array_equal(run(Program.load(v['raw']),x)[:,31:],z))
            self.assertEqual(v['cells'],max(sum(s,[])))

    def test_refit(self):
        raw=emit([[0]])['raw']
        self.assertEqual(grade.refit(raw,port.OPEN,[[2]*4,[5]*4]),0)
        self.assertEqual(grade.refit(raw,port.OPEN,[[7]*4,[0]*4]),1)
        self.assertEqual(grade.refit(raw,port.OPEN,[[0]*4,[7]*4]),0)
        self.assertEqual(grade.polarity(np.array([0,1,2]),[[7,5,0]]),1)

    def test_vm_driver(self):
        p=Program(dict(initial=[0],nodes=[['read',0],['write',0,0]],out=0))
        with self.assertRaisesRegex(ValueError,'delay'):
            grade.bits(p.dump(),port.OPEN)

    def test_pair(self):
        a,b=[host.device(21,k) for k in ('Wide','Deep')]
        self.assertEqual([host.answer(a,w)for w in port.OPEN],[host.answer(b,w)for w in port.OPEN])
        for first,other in ((a,b),(b,a)):
            u=exposure.witness(first[0],other[0])
            self.assertEqual(len(u['marks']),6)
            self.assertEqual(sorted(u['mass']),[270,300])
            self.assertEqual(len(set(u['x'][i][31] for i in (0,1))),1)
            self.assertNotEqual(host.answer(first,u['x'][1])[0],host.answer(other,u['x'][1])[0])
            self.assertEqual(host.answer(first,u['x'][0])[0],host.answer(other,u['x'][0])[0])

    def test_noise(self):
        f=host.meter(([[0]],0),[[1,2,3,4]])
        self.assertEqual(f(port.OPEN[1],0),[0,1,2,3])
        self.assertEqual(host.noise(70),host.noise(70))
        self.assertNotEqual(host.noise(71),host.noise(70))

    def test_archive(self):
        with TemporaryDirectory()as tmp,patch.object(records,'ROOT',Path(tmp)),patch.object(
                records,'CACHE',Path(tmp)/'cache'):
            spent=[]
            def work(g,k):
                spent.append((g,k))
                return dict(g=g,k=k)
            records.archive('trial',work,5)
            records.archive('trial',work)
            self.assertEqual(spent,records.units())
            records.archive('fresh',work)
            self.assertEqual(records.path('trial').read_bytes(),records.path('fresh').read_bytes())
