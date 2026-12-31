"""Off-panel calibration, partial compatibility and sign fitting."""
import unittest
from random import Random
import numpy as np
from .host import device,parse,KINDS
from .screen import acquire,judge,fixed,freeze,grade
from .condition import bank,primitive,STYLE,M,reduce_word
from .review.calibrate import identify


class Conditional(unittest.TestCase):
    def test_late(self):
        t = Random(5023).sample(range(21),21)
        for style in STYLE:
            for flag in (False,True):
                model,reverse,tape = identify(device(style,t,flag),all_keys=False)
                pool,w,r,detail,_ = bank(tape['x'],tape['y'])
                self.assertEqual(len(pool),1)
                self.assertEqual(tuple(pool[0]),model)
                self.assertEqual(w,[512*M if style=='immediate' else 512])
                self.assertEqual(r,flag)
                self.assertEqual(reverse,r)

    def test_sampler(self):
        q = fixed()[:16]
        t = Random(839272).sample(range(21),21)
        y = [parse('pending',t,w) for w in q]
        a,b,c,s,_ = bank(q,y)
        self.assertEqual(len(a),3*512)
        self.assertEqual(len(set(b)),1)
        for style,d in a:
            self.assertEqual(sorted(d),list(range(21)))
            self.assertEqual([z%7 for z in d[:15]],[v%7 for v in t[:15]])
        self.assertFalse(c)
        with self.assertRaises(ValueError):
            primitive(q,[1]*16)

    def test_word(self):
        z = Random(5653)
        for _ in range(50):
            keys = z.sample(range(21),21)
            digits = [z.randrange(7) for _ in range(6)]
            q = [digits[0]]+[7*(j+1)+v for j,v in enumerate(digits[1:])]
            for style in STYLE[1:]:
                result = reduce_word([i%7 for i in keys[:5]],digits,
                                     [i//7 for i in keys[:5]],style=='pending')
                self.assertEqual(result,parse(style,keys,q))

    def test_locked(self):
        for group,k in enumerate(('invert','route','priority','pending'),16001):
            a,b = acquire(group,k)
            result,_ = judge(group,k,a,'32')
            self.assertEqual(result['scores']['active-late-decoded']['hits'],128)
            self.assertEqual(result['scores']['active-late-conditional']['hits'],128)
            a['early']['graphs']['fixed']['sha'] = 'x'
            with self.assertRaises(ValueError):
                judge(group,k,a,'16')
