"""Conventional permutation recovery by full-word moments and aligned recombination."""
import ctypes as ct
import json
import os
import hashlib
from collections import Counter
from functools import lru_cache

OPEN=[[0]*24,[1]*24]
WORK=('tested','words','keys','starts','inverse_starts','alignments','crossed',
      'exchanges','ordinary','reversed','three','neighbors','hits','clusters',
      'repeated','stored','dropped','trial','sim','synthetic','transitions',
      'candidates','projections')


def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),
                              allow_nan=False).encode()).hexdigest()


@lru_cache(None)
def library():
    a=ct.CDLL(os.environ.get('PRECEDENCE_RIVAL_LIB','work/.cache/precedence/rival.so'))
    i,p=ct.c_int,ct.c_void_p
    a.recover.argtypes=[i,p,p,i,i,p,i,i,p,p,p]
    a.elicit.argtypes=[i,p,p,i,i,p,p,p,p]
    a.recover.restype=a.elicit.restype=i
    return a


def raw(v):
    return (ct.c_int*sum(len(row) for row in v))(*(a for row in v for a in row))


def controls(x,y):
    n=24*len(x)
    results=[]
    for lag in (1,2):
        mistakes=sum(int(j>=lag and word[j]==word[j-lag])!=bit
                 for word,row in zip(x,y,strict=True) for j,bit in enumerate(row))
        results.append(min(mistakes,n-mistakes))
    return results


def flip(y):
    return int(sum(map(sum,y[:2]))>24)


def fit(x,y,warm,cap,live):
    count=(ct.c_uint64*len(WORK))()
    stats=(ct.c_double*4)()
    out=(ct.c_int*(96*32))()
    size=library().recover(len(x),raw(x),raw(y),flip(y),len(warm),raw([p[:31] for p in warm]),
                           cap,int(live),out,count,stats)
    if not 1<=size<=96:
        raise ValueError('search')
    rows=[out[32*j:32*j+32] for j in range(size)]
    rows.sort(key=lambda v:v[-1])
    record=dict(n=len(x),warm=len(warm),size=size,cap=cap,continuation=live,
                work=dict(zip(WORK,count)),duplicate_score=stats[0],protect_share=stats[1],
                moments=None if live else list(stats[2:]),bank=digest(rows),
                leaders=[min((v[-1] for v in rows if v[0]==i),default=None) for i in (2,3)])
    return rows,record


def solve(x,y):
    if len(x)!=len(y) or len(x) not in (16,32) or x[:2]!=OPEN:
        raise ValueError('opening')
    for block,bound in ((x,30),(y,2)):
        if any(len(t)!=24 or any(type(v) is not int or not 0<=v<bound for v in t) for t in block):
            raise ValueError('data')
    prior=controls(x,y)
    log=dict(controls=prior,sign=flip(y),complete=False)
    n=len(x)
    if min(prior)<.18*n*24:
        return [prior.index(min(prior)),[]],dict(log,shortcut=True)
    bank=[]
    stages=[]
    work=Counter()
    for h in range(8,n+1,4):
        bank,r=fit(x[:h],y[:h],bank,50000 if h<n else 160000,h<n)
        stages.append(r)
        work.update(r['work'])
    z=bank[0]
    loss=min(z[-1],n*24-z[-1])
    log.update(shortcut=False,stages=stages,counters=dict(work),
               best=loss,survivors=[v for v in bank[:12]])
    if min(prior)<=loss+10:
        return [prior.index(min(prior)),[]],log
    return [z[0],z[1:31]],log


def active(ask):
    x=[]
    y=[]
    work=Counter()
    events=[]
    def order(word,e):
        e['before']=digest([x,y,word])
        events.append(e)
        row=ask(word.copy())
        if len(row)!=24 or any(type(t) is not int or t not in (0,1) for t in row):
            raise ValueError('report')
        x.append(word)
        y.append(row.copy())
        work.update(moves=26,orders=1,readings=24)
    for w in OPEN:
        order(w.copy(),dict(kind='opening'))
    bank=[]
    for n in range(2,32):
        event=dict(kind='coverage')
        prior=controls(x,y)
        if n>=6 and min(prior)>=.18*n*24:
            bank,r=fit(x,y,bank,15000,True)
            work.update(r['work'])
            event.update(kind='disagreement',fit=r)
        else:
            bank=[]
        counts=(ct.c_uint64*len(WORK))()
        stats=(ct.c_double*25)()
        word=(ct.c_int*24)()
        z=library().elicit(n,raw(x),raw(y),flip(y),len(bank),raw(bank),word,stats,counts)
        if z<0:
            raise ValueError('candidate')
        work.update(dict(zip(WORK,counts)))
        event.update(controls=prior,tried=z,utility=stats[24],
                     conflicts=stats[:24] if bank else None)
        order(list(word),event)
    return dict(x=x,y=y,events=events,work=dict(work))
