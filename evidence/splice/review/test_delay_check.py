"""Adversarial fixtures independent of the projection records."""
from copy import deepcopy
from pathlib import Path
from random import Random
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch
if __package__:
    from . import delay_check as d
else:
    import delay_check as d


def modal(rows,table):
    return d.t.majority([d.t.step(table,w) for w,y in rows],[y for w,y in rows])


def delta(table,code,rows):
    child=d.refine(table,code)
    return d.mismatch(table,modal(rows,table),child,modal(rows,child))


def enumerate_slow(table,rows):
    n=4**len(table)
    all_r=[d.scalar(table,k,rows) for k in range(n)]
    best=[]
    edge=[]
    for col in zip(*all_r,strict=True):
        high=max(col)
        best.append([high,col.index(high),col.count(high)])
        edge.append(max(v for k,v in enumerate(col) if all((k>>(2*i))%4 in (0,3)
                                                         for i in range(len(table)))))
    return dict(count=n,preserve=sum(v[3]>=0 for v in all_r),best=best,edge=edge)


class Tests(unittest.TestCase):
    def test_first_positive_return(self):
        # Alternating parent. Copy through the first state and complement
        # through the second. The refined reset first reappears at depth 4.
        table=[1]*3+[0]*3
        flip=sum(k<<(2*i) for i,k in enumerate([2]*3+[1]*3))
        rows=[((0,),1)]*5+[((0,0),0)]*6+[((0,0,0),1)]*5
        self.assertEqual(delta(table,flip,rows),(0,0,0,0))

    def test_unseen_positive_path(self):
        table=[0,0,1,1,1,1]
        rows=[((0,),0)]*7+[((2,),1)]*9
        self.assertEqual(delta(table,1<<2,rows),(1,))
        # Force every incoming edge high. The unreachable low copy at
        # reset has a different label but the empty word cannot be asked.
        code=4**len(table)-1
        self.assertNotEqual(modal(rows,table)[0],modal(rows,d.refine(table,code))[0])
        self.assertIsNone(delta(table,code,rows))
        self.assertEqual(d.scalar(table,1<<2,rows*6)[3],-1)

    def test_full_coverage(self):
        rng=Random("delay audit")
        constant=[0,0,0]
        cases=[(constant,[((1,)*16,b)]*96) for b in (0,1)]
        cases.append((constant,[((0,),0),((0,),1)]*48))
        cases.append(([1,1,1,0,0,0],[((0,),1)]*5+[((0,0),0)]*6+[((0,0,0),1)]*5+
                      [(tuple(rng.randrange(3) for _ in range(rng.randint(1,16))),rng.randrange(2))
                       for _ in range(80)]))
        cases.append(([0,0,1,1,1,1],([((0,),0)]*7+[((2,),1)]*9)*2+
                      [((1,1),0),((1,),1)]*32))
        with d.binary() as program:
            actual=d.sweep(cases,program)
        with tempfile.TemporaryDirectory() as folder:
            lib=Path(folder)/"delay.so"
            subprocess.run(["g++","-O3","-shared","-fPIC","-std=c++17","splice/delay.cpp","-o",lib],
                           check=True,env=dict(os.environ,TMPDIR=folder))
            with patch.dict(os.environ,{"SPLICE_DELAY_LIB":str(lib)}):
                d.audited.native.cache_clear()
                try:
                    for (table,rows),result in zip(cases,actual,strict=True):
                        self.assertEqual(result,enumerate_slow(table,rows))
                        truth=[r[:2] for r in result["best"]]
                        self.assertEqual(d.audited.call(table,rows),truth)
                    for w,b in (([],0),([0]*17,1),([3],0),([1],2)):
                        with self.assertRaises(ValueError):
                            d.audited.call(constant,[((0,),0)]*95+[(w,b)])
                finally:
                    d.audited.native.cache_clear()
        # Every candidate ties on this case. A plausible but nonminimal
        # code, a changed score or a changed coverage count must be rejected.
        first=actual[0]
        doc=dict(count=64,score=dict(zip(d.KEYS,[x[:2] for x in first["best"]],strict=True)))
        d.certify(doc,first,3)
        for i in range(3):
            tampered=deepcopy(doc)
            if i==2:
                tampered["count"]-=1
            else:
                tampered["score"]["early"][i]^=1
            with self.assertRaises(ValueError):
                d.certify(tampered,first,3)


if __name__=="__main__":
    unittest.main()
