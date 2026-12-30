"""Solvers and probe logic. No host, camera, group, scorer or late tapes."""
from collections import Counter
from copy import deepcopy
from time import process_time
import numpy as np
from lab.graph import check
from work.route import digest,canonical
from .arm_join import recover
from .projection import AXES,OPTIONS,trace,search,rotations,displacement


def signature(obj):
    return digest(canonical(obj))


def compatible(old,rows):
    R=rotations([r[0] for r in rows])
    y=displacement(rows)
    keep=np.array_equal(trace(R,old),y)
    if keep:
        bank,bill=[old],dict(capped=0,work=0)
    else:
        entries,bill=recover(rows)
        bank=[g for g,t in entries]
        check(all(np.array_equal(trace(R,g),y) for g in bank))
    steps=(len(OPTIONS)+6*(1+int(not keep)*len(bank)))*len(y)
    return bank,dict(keep=keep,count=len(bank),bank=signature(bank),steps=steps,join=bill)


def buy(old,start,fixed,options,buyer,ask):
    tick=process_time()
    rows=[[w,ask(w)] for w in start]
    bank,prefix=compatible(old,rows)
    commits=[]
    work=0
    for i,offer in enumerate(options):
        words=offer if buyer=='feedback' else [fixed[i] if buyer=='fixed' else offer[0]]
        R=rotations(words)
        k=len(bank)
        pred=np.array([trace(R,g).reshape(len(words),6,3) for g in bank or [old]])
        scores=[k*k-sum(c*c for c in Counter(map(bytes,col)).values()) if k else 0
                for col in pred.swapaxes(0,1)]
        pick=scores.index(max(scores))
        w=words[pick]
        work+=(len(OPTIONS)+6*len(pred))*len(words)*6
        entry=dict(rows=signature(rows),bank=signature(bank),n=k,words=signature(words),
                  scores=scores,pick=pick,word=w,forecasts=digest(pred.astype('<i2').tobytes()))
        commits.append(dict(entry,seal=signature(entry)))
        row=[w,ask(w)]
        rows.append(row)
        bank=[g for j,g in enumerate(bank) if np.array_equal(pred[j,pick],displacement([row]))]
    return rows,dict(prefix=prefix,commits=commits,n=len(bank),bank=signature(bank),
                     steps=work,cpu=process_time()-tick)


def local(old):
    yield old
    for j,(axis,v,drives,play) in enumerate(old):
        for a in AXES:
            if a!=axis:
                g=deepcopy(old)
                g[j][0]=a
                yield g
        for m in range(6):
            if m not in drives:
                g=deepcopy(old)
                g[j][2]=sorted([*drives,m])
                yield g
        g=deepcopy(old)
        g[j][3]=1-play
        yield g


def library(old,rows):
    R=rotations([r[0] for r in rows])
    y=displacement(rows)
    choices=list(local(old))
    costs=[int(((trace(R,g)-y)**2).sum()) for g in choices]
    i=costs.index(min(costs))
    return choices[i],dict(loss=costs,selected=i,steps=(len(OPTIONS)+6*len(choices))*len(y))


def vote(bank,design):
    if len(bank)==1:
        return bank[0],dict(i=0,steps=0)
    R=rotations(design)
    out=np.array([trace(R,g).reshape(len(design),-1,3)[:,-1] for g in bank])
    # Sum the number of neighbors within tolerance at each endpoint.
    scores=np.zeros(len(bank),int)
    pairs=0
    for pos in out.swapaxes(0,1):
        x,idx,n=np.unique(pos,axis=0,return_inverse=True,return_counts=True)
        votes=np.zeros(len(x),int)
        for i in range(0,len(x),64):
            votes[i:i+64]=(np.abs(x[i:i+64,None,:]-x).max(-1)<=1)@n
        scores+=votes[idx]
        pairs+=len(x)**2
    i=int(np.argmax(scores))
    return bank[i],dict(i=i,scores=scores.tolist(),steps=(len(OPTIONS)+6*len(out))*R.shape[1],pairs=pairs)


def fit(old,rows,design):
    tick=process_time()
    bank,info=compatible(old,rows)
    graphs=dict(first=(bank or [old])[0])
    graphs['vote'],info['vote']=vote(bank or [old],design)
    info['solve_cpu']=process_time()-tick
    for name in ('library','beam','random'):
        tick=process_time()
        if info['keep']:
            graphs[name],log=old,dict(steps=0)
        elif name=='library':
            graphs[name],log=library(old,rows)
        else:
            graphs[name],log=search(rows,random=name=='random')
            log.pop('final')
        info[name]=dict(log,cpu=process_time()-tick)
    return graphs,info
