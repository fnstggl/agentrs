from itertools import product
import unittest
import numpy as np
from lab.traverse import execute,build as teacher
from lab.waypoint import CODES,build,representatives,same_reference
from .grammar import operands,derive
from .acquire import collect
from .host import goals


class Grammar(unittest.TestCase):
    def test_alias(self):
        # Independently expand all repeat / turn strings of length through 9.
        def key(c):
            answer=[]
            for turns in product(range(2),repeat=8):
                old=0
                for i,k in enumerate([0,*turns]):
                    answer.append([i,old][c[k]])
                    old=[old,i,i+1][c[k+2]]
            return tuple(answer)
        tags={c:key(c) for c in CODES}
        self.assertEqual(len(set(tags.values())),25)
        for a in CODES:
            for b in CODES:
                self.assertEqual(same_reference(a,b),tags[a]==tags[b])

    def test_machine(self):
        f=np.random.default_rng(1234).integers(2,size=576)
        x=goals(6543)
        for c in CODES:
            a,b=operands(x,c)
            v=build(list(c),f.tolist())
            z=execute(v.dump(),x)
            np.testing.assert_array_equal(z,1+(f[a]!=f[b]))
        for k,c in [('lag',[1,1,1,1]),('run',[0,1,1,0])]:
            left=execute(teacher(k,f.tolist()).dump(),x)
            right=execute(build(c,f.tolist()).dump(),x)
            np.testing.assert_array_equal(left,right)

    def test_cover(self):
        for k,code in [('Lag',[1,1,1,1]),('Run',[0,1,1,0])]:
            t=collect(692,k,'mesh')
            for n in (16,32):
                bank=derive(t['x'][:n],t['y'][:n])
                self.assertIn(code,[a['code'] for a,_,v in bank])
                for a,_,v in bank:
                    raw=build(a['code'],(v>0).astype(int).tolist()).dump()
                    np.testing.assert_array_equal(execute(raw,t['x'][:n]),np.abs(t['y'][:n]))
