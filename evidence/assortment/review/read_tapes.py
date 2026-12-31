"""Independent D09 assortment transcript reconstruction. Read archived public units only."""
import argparse
import gzip
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

FIRST = 1013200
CASES = [(g,k) for g in range(FIRST,FIRST+8) for k in ('Keep','Code','Single','Static','Sticky')]
FIXED = ('plain','pairs','wide')
OPEN = [[1,1,1],[2,2,2],[1,1,255],[2,2,255]]
FLAGS = (np.arange(256)[:,None] >> np.arange(8)) & 1


def check(v, message='mismatch'):
    if not v:
        raise ValueError(message)


def pack(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(x):
    return hashlib.sha256(x if type(x) is bytes else pack(x)).hexdigest()


def archive(root,name):
    a=json.loads(gzip.decompress((root/(name+'.json.gz')).read_bytes()))
    check([(r['g'],r['k']) for r in a]==CASES, name+' membership')
    return a


def weights(g,k):
    r=np.random.default_rng(g)
    ranks=np.array([r.permutation(8) for _ in range(6)])
    h=int(r.integers(8))
    if k in ('Keep','Code'):
        ranks[:]=np.arange(8)
        h=int(k=='Code')
    if k=='Single':
        ranks[1:]=ranks[0]
    return [int(k=='Sticky'),ranks.tolist()],h


def goals(g):
    r=np.random.default_rng([712350,g])
    masks=[]
    for _ in range(768):
        inds=r.choice(8,int(r.integers(2,5)),replace=False)
        masks.append((1 << inds).sum())
    return np.vstack((np.reshape(masks,(128,6)),r.integers(1,256,(128,6))))


def validate(spec):
    check(type(spec) is list and len(spec)==2 and type(spec[0]) is int and 0<=spec[0]<=1)
    ranks=spec[1]
    check(type(ranks) is list and len(ranks)==6)
    check(all(type(p) is list and sorted(p)==list(range(8))
              and all(type(z) is int for z in p) for p in ranks))


def tally(spec,x):
    """Return the unrotated tally at every tick of every independent experiment."""
    validate(spec)
    mode,ranks=spec
    masks=np.asarray(x)
    check(masks.ndim==2 and masks.dtype.kind in 'iu' and 1<=masks.min() and masks.max()<256)
    inverse=np.argsort(ranks,axis=1)
    lookup=np.argmin(inverse[:,None,:]+(1-FLAGS)*8,axis=-1).T
    best=lookup[masks]
    if mode:
        for t in range(1,masks.shape[1]):
            old=best[:,t-1]
            stay=FLAGS[masks[:,t,None],old]
            best[:,t]=np.where(stay,old,best[:,t])
    n=best.shape[0]*best.shape[1]
    bins=best.reshape(n,-1)+(8*np.arange(n))[:,None]
    return np.bincount(bins.ravel(),minlength=n*8).reshape(*masks.shape,8)


def display(a,h):
    return a[..., (np.arange(8)-h)%8]


def fixed(d,g):
    r=np.random.default_rng([475912+FIXED.index(d),g-FIRST])
    if d=='pairs':
        indices=r.permutation(28)
        cards=[2**a+2**b for a,b in combinations(range(8),2)]
    rows=OPEN.copy()
    for j in range(28):
        a,b=r.integers(1,256,2).tolist()
        if d=='plain':
            c=int(r.integers(1,256))
        elif d=='pairs':
            c=cards[indices[j]]
        else:
            c=int((1 << r.choice(8,int(r.integers(2,6)),replace=False)).sum())
        rows.append([a,b,c])
    return rows


def eligible(*bills):
    for q in bills:
        check(set(q)=={'cpu','wall','kib'} and type(q['kib']) is int and q['kib']>0)
        check(all(math.isfinite(q[i]) and q[i]>=0 for i in ('cpu','wall')))
    return sum(q['cpu'] for q in bills)<=5 and max(q['kib'] for q in bills)<=524288


def verify(d,t):
    x,y=t['x'],t['y']
    check(len(x)==len(y)==len(t['seals'])==32 and x[:2]==OPEN[:2])
    check(all(len(w)==3 and all(type(z) is int and z in range(1,256) for z in w) for w in x))
    check(all(len(o)==8 and all(type(z) is int and 0<=z<=6 for z in o) and sum(o)==6 for o in y))
    check(t['sha']==sha([x,y]))
    for i,w in enumerate(x):
        check(t['seals'][i]==sha([x[:i],y[:i],w]),'pre-reply seal')
    spec,h=weights(t['g'],t['k'])
    check(display(tally(spec,x)[:,-1],h).tolist()==y,'display')
    check(y[0][h]==6 and y[1][(h+1)%8]==6)
    if d in FIXED:
        check(x==fixed(d,t['g']) and not t['events'] and t['work']==dict(draw=d,index=t['g']-FIRST))
        check((y[2]!=y[3])==bool(spec[0]))
    n=len(x)
    check([t[z] for z in ('moves','fields','replies','resets','extra_moves')]==[5*n,24*n,8*n,n,0])
    check(t['ok'] is eligible(t['cost']))
    eligible(t['replay'])


def audit(root,d):
    tapes=archive(root,'buy-'+d)
    for t in tapes:
        verify(d,t)
    return dict(units=len(tapes),passed=sum(t['ok'] for t in tapes),fixed=d in FIXED,
                times={p:sum(t[p]['cpu'] for t in tapes) for p in ('cost','replay')},
                identity=sha([t['sha'] for t in tapes]),
                **{p:sum(t[p] for t in tapes) for p in ('moves','fields','replies','resets','extra_moves')})


def args():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('schedules',nargs='+')
    return p.parse_args()


if __name__=='__main__':
    a=args()
    print(json.dumps({d:audit(a.root,d) for d in a.schedules},indent=2,sort_keys=True))
