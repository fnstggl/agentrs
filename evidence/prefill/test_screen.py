"""Synthetic controls, information accounting and executable assignment search."""
import unittest
import numpy as np
from lab.bindings import (infer,unpack,fields,sample_readers,sample_writers,identify,relation)
from lab.infix import orientation
from lab.prefill import build,results,probe
from .inquiry import acquire,select,questions,charges
from .host import port,OPENINGS,KINDS,device
from .screen import canonical,freeze,price,fit,measure


class Decisions(unittest.TestCase):
    def test_legal(self):
        rng = np.random.default_rng(4432156)
        table = rng.normal(size=(21,21))
        r = sample_readers(relation(table,7),rng,40)
        w,count = sample_writers(r,table,rng)
        self.assertTrue((np.sort(r,axis=1)==np.repeat(np.arange(7),3)).all())
        self.assertTrue(all(set(a)==set(range(7)) for a in w))
        before = identify(w,r)
        np.testing.assert_array_equal(before,identify((w+1)%7,(r+1)%7))

    def test_price(self):
        for k in KINDS:
            tape,_ = acquire(port(212112,k),'fixed')
            x,y = tape['x'],tape['y']
            for mode in ('local','random'):
                p,receipt = infer(x,y,mode)
                v = results(build(p).dump(),x)
                self.assertEqual(min(orientation(v,y)[1]),receipt['cost'])
                self.assertEqual(receipt['prefix'],infer(x,y,mode)[1]['prefix'])

    def test_contradiction(self):
        x = [*OPENINGS,probe([(0,2),(0,2)],0)]
        rev,shift,*items = unpack(x,[1,1,4])
        a = fields(*items)
        self.assertFalse(rev or shift)
        self.assertEqual(a[0,0,0,4],1)
        self.assertEqual(a[1,0,0,2],1)
        self.assertEqual(np.count_nonzero(a[...,1]),2)

    def test_questions(self):
        slate = questions(8)
        self.assertEqual(len(slate),336)
        x = np.array([[0,0,0],[0,0,1],[1,1,0],[1,1,1]])
        a,h = select(x,[.25]*4,slate[:3],2)
        self.assertEqual(a,[0,2])
        self.assertAlmostEqual(h[1]['entropy'],np.log(4.))
        self.assertEqual(charges([*OPENINGS,probe([(1,2),(2,1)],4)]),
            dict(resets=3,replies=3,buttons=4,tokens=8,ratings=7,defaults=1,breaks=1))

    def test_active_control(self):
        t,_ = acquire(port(212114,'route'),'information')
        locks = {}
        for n in ('16','32'):
            locks[n],_ = fit(t['x'][:int(n)],t['y'][:int(n)])
        out,_ = measure(212114,'route',t,locks,32)
        self.assertEqual(out['scores']['prior-16']['hits'],128)
        locks['16']['graphs']['local']['sha'] = 'hidden'
        with self.assertRaises(ValueError):
            measure(212114,'route',t,locks,32)
