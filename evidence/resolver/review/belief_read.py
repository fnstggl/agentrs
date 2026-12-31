"""Exact conditional law and all information-gain menus."""
from functools import lru_cache
from collections import Counter
import ctypes as ct
from itertools import combinations
import numpy as np
from pathlib import Path
from random import Random
import sys
if __package__:
    from . import readback as m
else:
    import readback as m
check=m.check
SUBSETS=[sum(1<<i for i in s) for s in combinations(range(10),3)]
INDEX=np.array([1023]+SUBSETS+[1024+i for i in SUBSETS],np.int64)


def library(path):
    dll=ct.CDLL(str(Path(path).resolve()))
    core=dll.reconstruct
    core.argtypes=[ct.c_int]+[ct.c_void_p]*5
    core.restype=ct.c_int
    return core


@lru_cache(maxsize=16384)
def vote_row(word):
    # Determine first and final values for each distinct format, then
    # process formats in reverse priority. Never simulate state updates.
    bound={}
    for token in word:
        j,z=divmod(token,2)
        if j not in bound:
            bound[j]=[z,z]
        else:
            bound[j][1]=z
    v=np.zeros(241,np.uint8)
    for j,(first,last) in reversed(bound.items()):
        v[(INDEX&(1<<j))!=0]=first
        if first!=last:
            v[121:][(INDEX[121:]&(1<<j))!=0]=last
    return v


def votes(words):
    return np.stack([vote_row(tuple(w)) for w in words])


def posterior(core,x,y):
    check(1<=len(x)==len(y)<=32 and x[0]==[],'range')
    z=votes(x)
    oriented=np.array(y,np.uint8)^y[0]
    bad=np.zeros(241,np.uint32)
    for mismatch in z!=oriented[:,None]:
        bad=(bad<<1)|mismatch
    joint=np.zeros((241,241))
    mass=np.zeros(7)
    counts=np.zeros(5,np.int64)
    best=np.zeros(3,np.uint32)
    check(core(len(y),*(v.ctypes.data for v in (bad,joint,mass,counts,best)))==0,'support')
    check((joint.T==joint).all() and abs(joint.sum()-1)<1e-12,'joint')
    info=dict(mass=mass[:4].tolist(),positive=counts[:4].tolist(),triples=int(counts[4]),
              best=best.tolist(),evidence=float(mass[4]),peak=float(mass[5]),numer=float(mass[6]),
              signature=m.sha(joint.tobytes()))
    return joint,info


@lru_cache(None)
def menu(n):
    r=Random(n+754829)
    w=[[i+1] for i in range(0,20,2)]+[[i,i+1] for i in range(0,20,2)]
    w += [[i+1,i] for i in range(0,20,2)]
    w += [[r.randrange(20) for _ in range(r.randrange(7)+2)] for _ in range(74)]
    w += [[2*i+r.randrange(2) for i in m.draw(r,8)] for _ in range(76)]
    for _ in range(76):
        support=m.draw(r,r.randrange(3)+2)
        w.append([2*support[r.randrange(len(support))]+r.randrange(2) for _ in range(8)])
    check(len(w)==256,'offers')
    return w,votes(w).astype(float)


def entropy(p):
    p=np.clip(p,0,1)
    def h(t):
        return t*np.log2(np.where(t>0,t,1))
    return -h(p)-h(1-p)


def decision(core,x,y,event):
    n=len(x)
    words,mask=menu(n)
    check(event['n']==n and event['offers']==m.sha(words) and event['count']==256 and
          event['unique']==len(set(map(tuple,words))),'menu')
    c,info=posterior(core,x,y)
    check(info==event['state'],'posterior')
    # A split produces 2/9 probability of an independent 1 then 0.
    active=mask@c
    divided=4.5*np.sum(active*(1-mask),axis=1)
    p=active.sum(1)
    signal=1-p if y[0] else p
    d=max(abs(signal-event['forecasts']))
    e=max(abs(divided-event['divided']))
    check(d<1e-12 and e<1e-12,'mixture')
    gain=entropy(p)-divided*entropy(1/3)
    i,j=event['top'],event['second']
    ranking=sorted(range(len(gain)),key=lambda z:-round(float(gain[z]),12))
    check(abs(event['gain']-gain[i])<1e-12 and abs(event['gap']-gain[i]+gain[j])<1e-12,
          'selected prices')
    check(i!=j and all(abs(gain[u]-gain[v])<2e-12 for u,v in zip((i,j),ranking)),'ranks')
    mismatch=int(ranking[:2]!=[i,j])
    if mismatch:
        # Confirm boundary decisions using the original summation order.
        a=mask@c.sum(1)
        split=4.5*(a-np.sum(active*mask,1))
        b=np.clip(a,1e-16,1-1e-16)
        score=-(b*np.log2(b)+(1-b)*np.log2(1-b))-entropy(1/3)*split
        check([i,j]==sorted(range(len(a)),key=lambda t:-np.round(score[t],12))[:2],'ties')
    return words[i],d,e,mismatch,info['triples']


def run(folder,core):
    tapes=m.archive(folder,'tapes','info')
    totals=Counter()
    maxp=maxsplit=0
    near=[]
    for row in tapes:
        x,y=m.history(row,'info')
        events=row['data']['events']
        check(len(events)==32 and events[0]==dict(opening=True),'opening')
        bill=Counter(probes=32)
        for n in range(1,32):
            picked,a,b,overlap,triples=decision(core,x[:n],y[:n],events[n])
            check(picked==x[n],'question')
            maxp=max(maxp,a)
            maxsplit=max(maxsplit,b)
            if overlap:
                near.append([row['g'],row['k'],n])
            bill.update(tested=(n+256)*241,ranked=256,triples=triples)
        check(dict(bill)==row['data']['work'],'work')
        totals.update(bill)
    return dict(raw=m.sha(tapes),actions=1240,bill=totals,max_signal=float(maxp),max_split=float(maxsplit),
                rank_ties=near,first_six=m.sha([[r['sha'],r['data']['events']] for r in tapes[:6]]))


if __name__=='__main__':
    root=Path(sys.argv[2]) if len(sys.argv)>2 else Path('resolver')
    print(m.canonical(run(root,library(sys.argv[1]))).decode())
