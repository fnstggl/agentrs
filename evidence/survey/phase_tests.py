"""Fixed synthetic histories only. The additional fit never invokes acquisition."""
import json
import time
import unittest
import resource
import hashlib
import math
import numpy as np

if __package__:
    from .rival_fixtures import OPEN,field,paths,read
    from . import phase,rival
else:
    from rival_fixtures import OPEN,field,paths,read
    import phase,rival


def commands(style,seed):
    r=np.random.default_rng(87630914+seed)
    if style=='dense':
        # 30 separate, fully occupied 13-site paths on a synthetic fixture.
        sequence=[]
        for row in range(24):
            sequence.extend(range(24*row,24*row+24) if row%2==0 else
                            reversed(range(24*row,24*row+24)))
        return OPEN+[[sequence[13*i]]+[{1:0,24:1,-1:2}[q-p] for p,q in
                     zip(sequence[13*i:13*i+12],sequence[13*i+1:13*i+13])] for i in range(30)]
    if style=='linked':
        return OPEN+[[0,0,2,0]+list(map(int,r.integers(4,size=9))) for _ in range(30)]
    return OPEN+[[int(r.integers(576))]+(list(map(int,r.integers(4,size=12))) if style=='independent'
                 else [int(r.integers(4))]*12) for _ in range(30)]


def exercise(k,style,seed):
    spec={'kind':k,'field':field(seed)}
    x=commands(style,seed)
    y=[read(spec,w,-1 if seed%2==0 else 1) for w in x]
    out=dict(kind=k,style=style,seed=seed,receipt=hashlib.sha256(
        json.dumps([x,y],separators=(',',':')).encode()).hexdigest(),results={})
    for n in (16,32):
        start=time.process_time()
        p,z=phase.solve(x[:n],y[:n])
        cost=time.process_time()-start
        assert all(read(p,w)==list(map(abs,t)) for w,t in zip(x[:n],y[:n]))
        saved=sum(sum(v==d for v,d in zip(read(spec,w),read(p,w))) for w in paths(seed))
        out['results'][n]=dict(held=saved,cpu=cost,chosen=p['kind'],work=z)
    return out


class Check(unittest.TestCase):
    def test_identity(self):
        x=commands('linked',23)
        for k in ('lag','run'):
            y=[read(dict(kind=k,field=field(23)),w) for w in x]
            v,work=phase.solve(x,y)
            self.assertEqual(work['lag_components'],1)
            self.assertEqual(work['lag_possible']+work['run_possible'],1)
            self.assertEqual(v,rival.solve(x,y)[0])

    def test_signed_replay(self):
        x=commands('independent',13)[:16]
        y=[read(dict(kind='lag',field=field(13)),w) for w in x]
        p,z=phase.solve(x,y)
        self.assertTrue(all(math.isfinite(v) for v in z.values()))
        self.assertEqual([read(p,w) for w in x],y)
        self.assertEqual((p,z),phase.solve(x,[[-i for i in w] for w in y]))


if __name__=='__main__':
    rows=[exercise(k,s,13 if s!='dense' else 29) for s in ('independent','straight','dense')
          for k in ('lag','run')]
    print(json.dumps(dict(cases=rows,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                     sort_keys=True,indent=1))
