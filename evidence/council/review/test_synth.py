"""Small manufacturing checks of the voter optimizer and intervention reader."""
import ctypes as ct
import itertools
import os
from pathlib import Path
from random import Random
import unittest

import numpy as np

if __package__:
    from . import synth_ballots as b,synth_grade as g,synth_local as local
else:
    import synth_ballots as b,synth_grade as g,synth_local as local


class Synthetic(unittest.TestCase):
    def test_insertions(self):
        api = ct.CDLL(os.environ.get('COUNCIL_BALLOTS_LIB','work/.cache/council_ballots.so')).council_edit
        api.argtypes = [ct.c_void_p]*3
        api.restype = ct.c_int
        gen = np.random.default_rng(403)
        for n in range(48):
            upper = gen.integers(-1,2,size=(25,25),dtype=np.int32) if n<24 else gen.integers(
                -1000,1001,size=(25,25),dtype=np.int32)
            if n==0:
                upper[:] = 0
            if n==1:
                upper[:] = 0
                upper[1,3] = 7
            u = np.triu(upper,1)
            m = u-u.T
            x = b.initial(m,n%2==1,4*n,[])
            expected,charges = b.improve(x,m)
            actual,c = b.improve(x,m,api)
            self.assertTrue(np.array_equal(expected,actual))
            self.assertTrue(np.array_equal(charges,c))
            if n==0:
                self.assertTrue(np.array_equal(x,actual))
                self.assertFalse(c[:,3].any())
            self.assertTrue(np.all(c[:,2]<=c[:,1]))

    def test_invalid(self):
        z = np.zeros((25,25),np.int32)
        a = b.initial(z,False,4,[])
        invalid = z.copy()
        invalid[3,6] = 1
        with self.assertRaises(ValueError):
            b.improve(a,invalid)
        a[5,1,12] = a[5,1,14]
        with self.assertRaises(ValueError):
            b.improve(a,z)

    def test_cycles(self):
        from lab.council import build
        rng = Random(66)
        v = tuple((0,*rng.sample(range(1,25),24)) for _ in range(3))
        def wins(i,j):
            return sum(row[i]>row[j] for row in v)>=2
        count = sum(wins(i,j)==wins(j,k)==wins(k,i) for i,j,k in itertools.combinations(range(1,25),3))
        self.assertEqual(count,local.cycles(v))
        for edit in ('intact','sham','vote','history'):
            raw = build(True,list(map(list,v)),edit).dump()
            a,t = g.topology(raw,True,v,edit)
            self.assertEqual(a,edit!='history')
            self.assertEqual(local.cycles(t),0 if edit=='vote' else count)
            with self.assertRaises(ValueError):
                g.topology(raw,True,v,'sham' if edit!='sham' else 'intact')

    def test_identity(self):
        z = np.zeros((25,25),np.int32)
        a,_,first = b.turn('flat',16,z,0,None,[],True)
        self.assertTrue(all(v==0 for v in first[1]))
        self.assertEqual(len(first[0]),16)
        self.assertEqual(a['survival'],[1,2,3,4])
        for code in first[0]:
            self.assertEqual(b.code(b.graph(code)),code)


if __name__=='__main__':
    unittest.main()
