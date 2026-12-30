"""Exact conditional refit relaxation. No seed, device or hidden goal in a fresh choice."""
import ctypes as ct
from functools import lru_cache
import json
import os
from pathlib import Path
from time import process_time
import numpy as np
from lab.graph import check,Program
from .obscured import draw,artifact,refit
from .project import tape
from work.route import digest,canonical,commit_once

ROOT=Path(__file__).parent
TABLES=((np.arange(3**9)[:,None]//(3**np.arange(9)))%3).astype(np.int16)
DECODER=((np.arange(8)[:,None]>>np.arange(3))&1).astype(np.int8)


@lru_cache(1)
def native():
    f=ct.CDLL(os.environ['SPLICE_THRESHOLD_LIB']).threshold
    f.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    f.restype=ct.c_int
    return f


def optimize(width,future,margin):
    check(type(width) is int and 1<=width<=16)
    check(future.ndim==1 and len(future)>0 and future.dtype.kind in 'iu')
    check(0<=future.min() and future.max()<(1<<width))
    check(margin.shape==(len(future),64) and margin.dtype.kind in 'iu')
    check(margin.min()>=-2000000000 and margin.max()<=2000000000)
    replies=np.ascontiguousarray(future,np.uint16)
    diff=np.ascontiguousarray(margin,np.int32)
    result=np.zeros((3,64),np.int32)
    count=native()(len(future),width,replies.ctypes.data,diff.ctypes.data,result.ctypes.data)
    check(count==1<<width)
    for j,(bonus,subset,cut) in enumerate(result.T.tolist()):
        mask=np.fromiter(((subset&int(x)).bit_count()>=cut for x in future),dtype=bool)
        check(int(margin[mask,j].sum())==bonus)
    return result


def endpoints(t,words):
    m=len(t)
    index=np.arange(m)
    out=np.empty((m,len(words)),np.int8)
    for j,w in enumerate(words):
        v=np.zeros(m,np.int16)
        for x in w:
            v=t[index,3*v+x]
        out[:,j]=v
    return out


def support(rows):
    dest=endpoints(TABLES,[w for w,y in rows])
    labels=np.asarray([y for w,y in rows])
    codes=np.arange(8)
    ok=np.ones((len(TABLES),8),bool)
    for col,y in zip(dest.T,labels,strict=True):
        ok&=DECODER[codes[None,:],col[:,None]]==y
    return np.nonzero(ok)


def answers(ids,dec,words):
    table,pos=np.unique(ids,return_inverse=True)
    last=endpoints(TABLES[table],words)
    return DECODER[dec[:,None],last[pos]]


def choose(rows,ids,dec):
    """Compatible labelled pairs, the same objects obtained by a fresh fit."""
    candidates,inv=np.unique(ids,return_inverse=True)
    op=TABLES[candidates]
    evidence=endpoints(op,[w for w,y in rows])
    y=np.asarray([y for w,y in rows])
    index=np.arange(len(op))
    head=np.full((len(op),3),int(2*y.sum()>len(rows)),np.int8)
    head[index[:,None],evidence]=y
    check((head[index[:,None],evidence]==y[None,:]).all())
    check((DECODER[dec[:,None],evidence[inv]]==y[None,:]).all())
    last=endpoints(op,tape(rows))
    hypothetical=DECODER[dec[:,None],last[inv]]
    predicted=head[index[:,None],last]
    margin=2*hypothetical.sum(0)-len(ids)
    score=predicted@margin
    return candidates[0],candidates[int(np.argmax(score))]


def run(i):
    # All device access ends at the early observations. No later or goal
    # answer from this particular test device participates in the calculation.
    _,raw,goals=draw('test-pair','iid3',i)
    early=raw[:16]
    words=[w for w,y in raw[16:]]
    start=process_time()
    idx,dec=support(early)
    later=answers(idx,dec,words)
    packed=later@(1<<np.arange(16))
    unique,inv,cnt=np.unique(packed,return_inverse=True,return_counts=True)
    elapsed=process_time()-start
    start=process_time()
    chosen=[]
    programs=[]
    for n,code in enumerate(unique):
        rows=early+[(w,int((code>>j)&1)) for j,w in enumerate(words)]
        ids=np.flatnonzero(inv==n)
        programs.append(choose(rows,idx[ids],dec[ids]))
    choice_time=process_time()-start
    start=process_time()
    # Evaluate each later transcript against all its compatible worlds.
    actual=answers(idx,dec,goals)
    margin=np.zeros((len(unique),64),np.int32)
    np.add.at(margin,inv,2*actual-1)
    total=64*len(idx)
    negative=total-int(actual.sum())
    vote=negative+int(margin.clip(min=0).sum())
    selected=[negative,negative]
    for n,code in enumerate(unique):
        rows=early+[(w,int((code>>j)&1)) for j,w in enumerate(words)]
        chosen.append([int(code),int(cnt[n]),*map(int,programs[n])])
        for m,t in enumerate(programs[n]):
            raw=artifact(TABLES[t].tolist())
            check(refit(raw,rows,[w for w,y in rows])==[y for w,y in rows])
            pred=refit(raw,rows,goals)
            selected[m]+=int(margin[n]@np.asarray(pred))
    grade_time=process_time()-start
    start=process_time()
    res=optimize(16,unique,margin)
    ceiling=negative+int(res[0].sum())
    unconstrained=margin.clip(min=0).sum(0)
    check(np.all(res[0]<=unconstrained) and max(selected)<=vote<=total)
    return dict(index=i,worlds=len(idx),groups=len(unique),total=total,
                unrestricted=vote,relax=ceiling,first=selected[0],project=selected[1],
                choices=digest(canonical(chosen)),thresholds=digest(canonical(res.tolist())),
                strict=int((res[0]<unconstrained).sum()),
                cpu=[elapsed,choice_time,grade_time,process_time()-start])


if __name__=='__main__':
    native()
    a=json.loads((ROOT/'votes.json').read_bytes())[:32]
    folder=ROOT/'.cache'/'threshold'
    folder.mkdir(exist_ok=True,parents=True)
    data=[]
    for i in range(32):
        p=folder/f'{i}.json'
        if not p.exists():
            commit_once(p,canonical(run(i)))
        row=json.loads(p.read_bytes())
        check(row['index']==i and row['worlds']==a[i]['by'][0]['3']['count'])
        data.append(row)
        print(i,row['worlds'],row['groups'],row['relax']-row['project'],row['unrestricted']-row['relax'],flush=True)
    print([sum(v[k]/v['total'] for v in data)/len(data) for k in ('first','project','relax','unrestricted')])
    path=ROOT/'threshold.json'
    if not path.exists():
        commit_once(path,canonical(data))
    else:
        saved=json.loads(path.read_bytes())
        for group in (data,saved):
            for rec in group:
                del rec['cpu']
        check(saved==data)
