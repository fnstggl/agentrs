"""Behavioral and framing checks for the arbiter and graph compiler."""
from random import Random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from . import host, records
from .interface import OPEN, NATURAL, history, invert, valid
from .collect import acquire
from lab.council import build,execute,fit


class Arbiter(unittest.TestCase):
    def test_port(self):
        for w in [[1]*8,[2]*10,[False]*9,[-1]*9,[25]*9]:
            with self.assertRaises(ValueError):
                valid(w)
        for a,b in [(1,[NATURAL]),(True,[]),(True,[NATURAL]*2),
                    (False,[NATURAL[::-1]]),(True,[[0]+[1]*24])]:
            with self.assertRaises(ValueError):
                build(a,b)
        ask = host.meter(host.world(177,'Leader'),999,limit=2)
        for w in OPEN:
            ask(list(w))
        with self.assertRaises(ValueError):
            ask([0]*9)

    def test_anchor(self):
        for k in host.CASES:
            a,b = host.world(598,k)[:2]
            z = [host.events(a,b,w) for w in OPEN]
            self.assertEqual(z,[[0]*8,[1]+[0]*7])
            self.assertEqual(invert(z),0)
            self.assertEqual(invert([[1-v for v in row] for row in z]),1)

    def test_interpreter(self):
        r = Random(810022)
        words = [[r.randrange(25) for _ in range(25)] for _ in range(53)]
        for k in host.CASES:
            a,b = host.world(1902,k)[:2]
            for edit in ('intact','sham','vote','history'):
                p = build(a,b,edit)
                self.assertEqual(len(p.initial),3)
                self.assertEqual(len(p.ops),31 if len(b)==1 else 49)
                ranks = b[:1] if edit=='vote' else b
                expected = [host.events(a and edit!='history',ranks,w) for w in words]
                self.assertEqual(execute(p.dump(),words).tolist(),expected)
                self.assertEqual([p.run(w)[1:] for w in words],expected)

    def test_cycle(self):
        ranks = [[0]+p+list(range(4,25)) for p in ([1,2,3],[2,3,1],[3,1,2])]
        p = build(False,ranks)
        self.assertEqual([p.run([a,b])[1] for a,b in [(1,2),(2,3),(3,1)]],[1,1,1])
        self.assertEqual(p.run([3,1])[1],1)
        self.assertEqual(build(False,ranks,'vote').run([3,1])[1],0)

    def test_temporal_collision(self):
        # Both ordinary states hold 3. The same final item tests the other route.
        a,b = [3,1,2],[3,2,2]
        for active in (False,True):
            p = build(active,[NATURAL])
            self.assertEqual(p.run(a)[-1],int(active))
            self.assertEqual(p.run(b)[-1],0)

    def test_order_and_cut(self):
        pair = acquire('climb',711,'Appeal')
        history(pair['x'],pair['y'],32)
        self.assertEqual(pair['prices']['32']['actions'],352)
        a,b = host.world(711,'Appeal')[:2]
        raw = build(a,b).dump()
        w = pair['x'][:16]
        z = execute(raw,w)
        self.assertEqual(z.tolist(),execute(raw,w[::-1])[::-1].tolist())
        self.assertNotEqual(z.tolist(),execute(build(a,b,'history').dump(),w).tolist())
        self.assertEqual(z.tolist(),execute(build(a,b).dump(),w).tolist())
        self.assertNotEqual(fit(z,pair['y'][:16]).tolist(),
                            fit(z,[[1-t for t in row] for row in pair['y'][:16]]).tolist())

    def test_restart(self):
        with tempfile.TemporaryDirectory() as d, patch.object(records,'CACHE',Path(d)), \
                patch.object(records,'ROOT',Path(d)):
            calls = []
            def fixture(g,k):
                calls.append((g,k))
                t = acquire('climb',g,k)
                return dict(g=g,k=k,sha=t['sha'])
            records.archive('resume',fixture,stop=6,first=845)
            records.archive('resume',fixture,first=845)
            records.archive('resume',fixture,first=845)
            self.assertEqual(calls,records.cases(845))
            records.archive('fresh',fixture,first=845)
            self.assertEqual(records.path('resume').read_bytes(),records.path('fresh').read_bytes())
