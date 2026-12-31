"""Differential checks of the training reconstruction."""
from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
import unittest

import numpy as np
if __package__:
    from . import practice_check as chk
else:
    import practice_check as chk


class PracticeTests(unittest.TestCase):
    def test_integer_state(self):
        rng=np.random.default_rng(6271)
        words=rng.integers(1024,size=(2,3,6))
        candidates=np.zeros((2,4,86),dtype=np.int32)
        expected=[]
        for orders,forms in zip(words.tolist(),candidates):
            panels=[]
            for j,form in enumerate(forms):
                route=rng.permutation(5).tolist()
                speed=rng.integers(1,4,5).tolist()
                tap=[(k+int(rng.integers(1,5)))%5 for k in range(5)]
                form[:11]=[2+j%2]+route+speed
                form[-5:]=tap
                target=[]
                for order in orders:
                    history=[[0]*5,[0]*5]
                    for c in order:
                        fresh=[]
                        for i in range(5):
                            a=speed[i]
                            memory=history[-1][i]
                            if j%2:
                                memory=(memory+history[-2][tap[i]]+1)//2
                            x=8*((c>>(5+route[i]))&1)
                            fresh.append((4*memory+a*(x-memory)+2)//4)
                        history.append(fresh)
                        target.append(sum(v for i,v in enumerate(fresh)if c>>i&1))
                panels.append(target)
            expected.append(panels)
        self.assertEqual(chk.reader()(candidates,words).tolist(),expected)

    def test_reject_damage(self):
        saved=json.loads(gzip.decompress(Path('afterglow/practice-0.json.gz').read_bytes()))
        simulate=chk.reader()
        for key,reason in [('anchor','anchor'),('graphs','block'),('features','feature digest'),
                           ('pre','commitment'),('reply','later readings'),('swap','labels')]:
            log=deepcopy(saved['events'][0])
            log[key]=('0'if log[key][0]!='0'else '1')+log[key][1:]
            with self.assertRaisesRegex(ValueError,reason):
                chk.read_batch(0,0,log,simulate,Counter())

    def test_augmented_ridge(self):
        row=json.loads(gzip.decompress(Path('afterglow/practice-0.json.gz').read_bytes()))
        batch=chk.read_batch(0,0,row['events'][0],chk.reader(),Counter())
        f,z,_,swap=batch
        theta,_=chk.solve(chk.step(chk.zero(),batch))
        for name,pieces in (('joint',[(2,'pair')]),('single',[(0,'one'),(1,'two')])):
            x=np.vstack([f[v].reshape(2400,-1) for _,v in pieces])
            y=np.vstack([np.column_stack([q[i].ravel()for q in (z,swap)])for i,_ in pieces])
            n=x.shape[1]
            a=np.vstack([x,np.sqrt(3.)*np.eye(n)])
            b=np.vstack([y,np.zeros((n,2))])
            check=np.linalg.lstsq(a,b,rcond=None)[0]
            np.testing.assert_allclose(theta[name],check,rtol=1e-8,atol=2e-11)
