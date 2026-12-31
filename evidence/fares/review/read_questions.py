"""Rival menu generation and observed forecast checks, conditional on sampled votes."""
from collections import Counter
from functools import lru_cache
import argparse
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import HERE,archive,require,sha
    from .read_challenger import bound
    from .read_tape import verify
else:
    from read_world import HERE,archive,require,sha
    from read_challenger import bound
    from read_tape import verify


MOTIFS='''01234567 01234501 01234502 01012345 01010123 01010234 01012324
01201234 01201203 01201023 01230134 01230214 01230124 01230120
01232401 01230102 01230101 01230223 01201301 01201201 01201230
01230213 01012034 01231401 01234567 01234567 01234567'''
SPEED='''30003000 30030030 31111111 30000000 30110110 30303030 31111300 32222222'''


def sequence(s):
    return np.array([[int(d)for d in row]for row in s.split()])


@lru_cache(None)
def menu(n):
    if n==2:return np.asarray([[1]*6+[7,8]],'u1')
    r=np.random.default_rng(81341+n)
    size=min(24,2*n-1)
    force=2 if n<=12 else int(n==13)
    k=r.random((1200,size))
    k[:,:force]-=2
    keys=(np.argsort(k,axis=1)-force)%size
    position=sequence(MOTIFS)[r.integers(27,size=1200)]%size
    routes=keys[np.arange(1200)[:,None],position]
    gap=sequence(SPEED)[r.integers(8,size=1200)]
    gap[600:]=r.choice(4,size=(600,8),p=[.47,.25,.14,.14])
    gap[:,1]%=3
    routes[-128:]=r.random((128,24)).argsort(axis=1)[:,:8]
    gap[-128:]=r.integers(3,size=(128,8))
    return (4*routes+gap).astype('u1')


def audit(root):
    stats=Counter()
    seen=[]
    for t in archive(root,'buy-rival'):
        verify(t,'rival')
        rows=t['events']
        x,y=t['x'],t['y']
        require(rows[0]['forecast']==0 and rows[1]['forecast']==(-8 if y[0]<0 else 8))
        data=t['work']
        counts=[]
        for n in range(2,32):
            r=rows[n]
            w=menu(n)
            j=r['selected']
            require(r['generation']==sha(w.tobytes())and len(w)==r['candidates'])
            require(0<=j<len(w)and w[j].tolist()==x[n])
            require(r['ticks']==768*w.size and r['control_ticks']==24*8*n and r['bounds']==4*8*n)
            _,_,upper=bound(x[:n],y[:n])
            require((upper<1.e-5)==r['skipped']and abs(sum(r['law'])-1)<1.e-12)
            if r['skipped']:require(not any(r['search']))
            prob=np.array(r['observed_p'])
            mass=768*(prob-.0125)/.8875
            nearest=mass.round().astype('i8')
            require(len(nearest)==9 and nearest.min()>=0 and nearest.sum()==768 and np.max(abs(nearest-mass))<1.e-11)
            require(r['forecast']==int(nearest.argmax())*(-1 if min(y[:n])<0 else 1))
            stats['decisions']+=1
            stats['pruned']+=int(r['skipped'])
            stats['broad']+=int(n>2 and j>=len(w)-128)
            stats['tied']+=int((nearest==max(nearest)).sum()>1)
            counts.append(nearest.tolist())
        require(data['search']==np.sum([r['search']for r in rows[2:]],axis=0).tolist())
        require(data['ticks']==sum(r['ticks']+r['control_ticks']+r['bounds']for r in rows[2:]))
        require(data['candidates']==sum(r['candidates']for r in rows))
        stats['ticks']+=data['ticks']
        stats['candidates']+=data['candidates']
        seen.append([t['sha'],sha(t['events']),sha(counts)])
    return dict(stats=stats,digest=sha(seen))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,indent=2))
