"""Paid profile enumeration, posterior sampling and single-graph decisions."""
from functools import lru_cache
import ctypes as ct
import os
import time

import numpy as np

BILL=('cells','expanded_structures','blocks','dot_products','edge_responses','aliases',
      'proposals','cell_replays','normal_proposals','outside_gain','other_rejections',
      'posterior_draws','rounded_cdf_additions','bounded_cells','bound_tests')
NAMES=('Keep','Local','Direct','Transit')


@lru_cache(1)
def library():
    lib=ct.CDLL(os.environ['RUNOFF_ENVELOPE_LIB'])
    p,i=ct.c_void_p,ct.c_int32
    lib.runoff_draw.argtypes=[i,p,p,i,p,p,p]
    lib.runoff_table.argtypes=[i,p,p]
    return lib


def arrays(words,replies):
    if (not 2<=len(words)==len(replies)<=32 or
            any(not 1<=len(w)<=6 or any(type(t) is not int or not 0<=t<144 for t in w)
                for w in words)):
        raise ValueError('expected 2..32 histories with 1..6 integer commands each')
    x=np.zeros((len(words),7),dtype='u1')
    y=np.ascontiguousarray(replies,dtype='f8')
    if y.shape!=(len(x),) or not np.all(np.isfinite(y)):
        raise ValueError('signed real replies required')
    for i,w in enumerate(words):
        x[i,0]=len(w)
        x[i,1:1+len(w)]=w
    return x,y


def decode(v):
    kind=NAMES[int(v[0])]
    if kind=='Keep':
        return ('Keep' if v[1]>=0 else 'Flip'),[],[]
    if kind=='Local':
        return kind,[],[]
    return kind,v[2:10].astype(int).tolist(),v[10:].reshape(4,2).astype(int).tolist()


def infer(x,y,n):
    data=np.zeros((4+n,18),dtype='f8')
    losses=np.zeros(4,dtype='f8')
    counters=np.zeros(len(BILL),dtype='u8')
    status=library().runoff_draw(len(y),x.ctypes.data,y.ctypes.data,n,data.ctypes.data,
                                losses.ctypes.data,counters.ctypes.data)
    work=dict(zip(BILL,counters.tolist()))
    if status not in (0,-2):
        raise ValueError('invalid enumeration or envelope')
    work['sampling_cap']=status==-2
    work['profile_sse']=losses.tolist()
    work['profile_minima']=[decode(v) for v in data[:4]]
    work['profile_coefficients']=data[:4,1].tolist()
    effective=data[:4+work['posterior_draws']]
    work['posterior_counts']=np.bincount(effective[4:,0].astype(int),minlength=4).tolist()
    return effective,work


def table(words):
    x=np.zeros((len(words),15),dtype='u1')
    if not 1<=len(x)<=4096:
        raise ValueError('table length')
    for i,w in enumerate(words):
        if not 1<=len(w)<=14 or any(type(t) is not int or not 0<=t<144 for t in w):
            raise ValueError('illegal practice history')
        x[i,0]=len(w)
        x[i,1:len(w)+1]=w
    out=np.zeros((3203,len(x)),dtype='u1')
    if library().runoff_table(len(x),x.ctypes.data,out.ctypes.data):
        raise ValueError('failed table')
    return out


def practice(seed,n):
    from random import Random
    rng=Random(seed)
    result=[]
    for j in range(n):
        w=[]
        for _ in range(rng.randint(9,14)):
            i=(w[-1]//18 if w and j%2 and rng.random()<.5 else rng.randrange(8))
            w.append(i*18+2*rng.randrange(9)+rng.randrange(2))
        result.append(w)
    return result


def indices(data):
    m=len(data)
    result=np.zeros((m,4),dtype='i4')
    sel=data[:,0]<2
    result[sel,0]=data[sel,0].astype(int)+1
    v=data[~sel].astype('i4')
    c=v[:,2:10]
    u,w=v[:,10::2],v[:,11::2]
    row=np.arange(len(v))[:,None]
    result[~sel]=3+(v[:,0,None]-2)*1600+(8*u+w)*25+(c[row,u]-2)*5+(c[row,w]-2)
    return np.sort(result,axis=1)


def unique(candidates):
    key=indices(candidates)
    seen=np.unique(key,axis=0,return_index=True)[1]
    seen.sort()
    return candidates[seen].copy(),key[seen]


def counts(bank,keys):
    return bank[keys].sum(axis=1,dtype='u1')


def average(answers,bank):
    values=counts(bank,indices(answers)).astype(float)
    values*=answers[:,1,None]
    return np.sort(values.T.copy(),axis=1)


def evaluate(candidates,bank,y,reference,bill):
    rows,keys=unique(candidates)
    values=counts(bank,keys).astype(float)
    n=len(y)
    z=values[:,:n]
    h=(z*z).sum(axis=1)
    slope=np.ones(len(z))
    np.divide(z@y,h,out=slope,where=h>0)
    slope=np.clip(slope,-1.15,1.15)
    pred=(slope[:,None]*values[:,n:]).T.copy()
    score=np.zeros(len(rows),dtype='i8')
    for i,t in enumerate(reference):
        score+=np.searchsorted(t,pred[i]+2,side='right')-np.searchsorted(t,pred[i]-2)
    # Score is the expected number of tolerated errors under the sampled
    # conditional worlds and the fixed set of independent practice histories.
    err=np.square(slope[:,None]*z-y).sum(axis=1)
    order=np.lexsort((err,-score))
    rows[:,1]=slope
    bill['candidates']+=len(candidates)
    bill['duplicates']+=len(candidates)-len(rows)
    bill['unique_evaluations']+=len(rows)
    bill['decision_forecasts']+=values.size
    bill['risk_queries']+=pred.size
    return rows[order],score[order]/reference.size


def edits(candidate):
    out=np.tile(candidate,(130,1))
    out[0,0]=5-candidate[0]
    t=1
    for i in range(8):
        for j in range(i):
            out[t,10+i],out[t,10+j]=out[t,10+j],out[t,10+i]
            t+=1
    for i,j in candidate[10:].astype(int).reshape(4,2):
        out[t:t+25,2+i]=np.repeat(np.arange(2,7),5)
        out[t:t+25,2+j]=np.tile(np.arange(2,7),5)
        t+=25
    return out[:t]


def decide(words,y,data,bill):
    from hashlib import sha256
    bill.update(candidates=0,duplicates=0,unique_evaluations=0,decision_forecasts=0,risk_queries=0)
    bill['draw_sha256']=sha256(data.astype('<f8').tobytes()).hexdigest()
    if len(data)<100:
        bill['profile_fallback']=True
        return decode(data[np.argmin(bill['profile_sse'])])
    n=len(words)
    n1,n2=384,640
    meta=practice(9071167,n1)
    confirm=practice(5506247,n2)
    lookup=table(words+meta+confirm)
    bill['decision_table_lines']=lookup.shape[1]
    bill['decision_table_edges']=lookup.shape[1]*2800
    bill['practice_lines']=[n1,n2]
    q=4+(len(data)-4)//4
    r=4+(len(data)-4)//2
    bill['decision_sets']=[q-4,r-q,len(data)-r]
    ref=average(data[q:r],lookup[:,n:n+n1])
    bill['decision_forecasts']+=ref.size
    stage,scores=evaluate(data[:q],lookup[:,:n+n1],y,ref,bill)
    shortlist=[stage[:32],data[:4]]
    for _ in range(3):
        chosen=stage[stage[:,0]>=2][:5]
        if not len(chosen):
            break
        proposals=np.vstack([stage[:8]]+[edits(p) for p in chosen])
        stage,scores=evaluate(proposals,lookup[:,:n+n1],y,ref,bill)
        shortlist.append(stage[:16])
    bill['draft_estimate']=float(scores[0])
    hold=average(data[r:],lookup[:,n+n1:])
    bill['decision_forecasts']+=hold.size
    finalists=np.vstack(shortlist)
    final,scores=evaluate(finalists,np.hstack([lookup[:,:n],lookup[:,n+n1:]]),y,hold,bill)
    bill['finalists']=len(final)
    bill['selection_estimate']=float(scores[0])
    bill['decision_head']=float(final[0,1])
    return decode(final[0])


def solve_with_stats(words,replies):
    start=time.process_time_ns()
    x,y=arrays(words,replies)
    data,bill=infer(x,y,3072)
    bill['enumeration_cpu_ns']=time.process_time_ns()-start
    result=decide(list(words),y,data,bill)
    bill['cpu_ns']=time.process_time_ns()-start
    return result,bill


def solve(words,replies):
    return solve_with_stats(words,replies)[0]


def batch(records):
    return [solve_with_stats(words,replies) for words,replies in records]
