import tempfile
import unittest
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np
from lab.graph import Program
from lab.telemetry import build, execute, fit
from . import host,records
from .design import design
from .interface import OPEN, PAIRS, history, prices, valid
from .collect import acquire


class Checks(unittest.TestCase):
    def test_validation(self):
        for w in [[True]*8,[65536]*8,[-1]*8,[0]*9,[0]*7,(1,)*8]:
            with self.assertRaises(ValueError):
                valid(w)
        for p,e in [(0,[3]),(False,[3,3]),(False,[1]),(False,[]),
                    (True,[9,3]),(False,sorted(PAIRS[:33]))]:
            with self.assertRaises(ValueError):
                build(p,e)

    def test_meter(self):
        for buyer in records.BUYERS[:3]:
            x = design(buyer)
            history(x,[[0]*8]*32,32)
            self.assertEqual(prices(len(x))['actions'],832)
        ask = host.meter(host.world(922,'Posted'),855,2)
        ask([0]*8)
        ask([0]*8)
        with self.assertRaises(ValueError):
            ask([0]*8)

    def test_pair_separation(self):
        # One singleton does not suffice. The second distinguishes the write law.
        for e in PAIRS[1:]:
            i = e&-e
            pair = [i,e^i]+[0]*6
            self.assertEqual(host.events(False,[e],pair)[:2],[0,1])
            self.assertEqual(host.events(True,[e],pair)[:2],[0,0])
            self.assertEqual(host.events(False,[3],[e]),[0])
            self.assertEqual(host.events(True,[e],[e]),[1])
        for k in host.CASES:
            env = host.world(18551,k)
            self.assertEqual([host.events(*env[:2],w) for w in OPEN],[[0]*8,[1]*8])

    def test_blind_spot(self):
        for gid in (88,112,332):
            a,b = [acquire('cover',gid,k) for k in host.CASES[-2:]]
            self.assertEqual(a['sha'],b['sha'])
            self.assertEqual(set(v for w in a['x'][2:] for v in w[::2]),set(PAIRS))

    def test_vm(self):
        r = Random(315)
        x = [[r.randrange(65536) for _ in range(8)] for _ in range(8)]
        x += design('mixed')
        for n in (1,16,32):
            edges = sorted(r.sample(PAIRS,n))
            for posted in (True,False):
                expected = [host.events(posted,edges,w) for w in x]
                raw = build(posted,edges).dump()
                p = Program.load(raw)
                self.assertEqual(len(p.initial),17)
                self.assertEqual(len(p.ops),107+3*n)
                self.assertEqual(execute(raw,x).tolist(),expected)
                for w,target in zip(x,expected):
                    stream = [b for t in w for b in (t>>8,256+(t&255))]
                    self.assertEqual(p.run(stream)[1::2],target)
                sham = build(posted,edges,'sham')
                self.assertEqual(len(sham.ops),len(p.ops))
                self.assertEqual(execute(sham.dump(),x).tolist(),expected)
                cut = build(posted,edges,'cut')
                self.assertEqual(len(cut.ops),len(p.ops))
                self.assertEqual(execute(cut.dump(),x).tolist(),
                                 [host.events(posted,[3],w) for w in x])
                self.assertEqual(raw,build(posted,edges).dump())

    def test_neighbors(self):
        raw = build(True,[5,9]).dump()
        w = [1,5,9,3,0,256,0,5]
        a = [65535]*8
        self.assertEqual(execute(raw,[w])[0].tolist(),execute(raw,[a,w,a])[1].tolist())
        y = [[0,1,0,0]]
        self.assertFalse(np.allclose(fit([[0,1,1,0]],y),fit([[0,1,1,0]],[[1,1,1,1]])))

    def test_interrupted(self):
        with tempfile.TemporaryDirectory() as d, patch.object(records,'CACHE',Path(d)), \
                patch.object(records,'ROOT',Path(d)):
            seen = []
            def get(g,k):
                seen.append((g,k))
                return dict(g=g,k=k,v=Random(g).getrandbits(64))
            records.archive('partial',get,stop=7,first=123)
            records.archive('partial',get,first=123)
            records.archive('partial',get,first=123)
            self.assertEqual(seen,records.cases(123))
            records.archive('direct',get,first=123)
            self.assertEqual(records.path('partial').read_bytes(),records.path('direct').read_bytes())
