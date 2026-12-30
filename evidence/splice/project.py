"""Retrospective, label-free projection inside a fixed synthesis bank."""
import json
from pathlib import Path
from random import Random
from time import process_time
import numpy as np
from lab.graph import check
from lab.future_fit import values
from work.route import canonical,commit_once,digest
from .paired import ROOT,FOLDER,cases
from .obscured import A,draw
from . import cold_latent

SIZES=(3,4)
ARM=('true','prior')
N=256


def tape(rows,count=N):
    check(count%2==0)
    random=Random('project/101')
    seen={tuple(w) for w,y in rows}
    qs=[]
    for i in range(count):
        while True:
            length=random.randint(2,8) if i<count//2 else random.randint(9,14)
            w=tuple(random.randrange(A) for j in range(length))
            if w not in seen:
                break
        qs.append(w)
        seen.add(w)
    return qs


def mixture(rows,words):
    counts=[]
    records=[]
    for s in SIZES:
        t=process_time()
        q=cold_latent.solve(s,A,rows,words,limit=30_000_000)
        records.append(dict(cpu=process_time()-t,visits=q['stats']['visits'],count=q['count'],
                       sha=digest(canonical(q['forecasts']))))
        if q['complete']:
            counts.append(q['forecasts'])
    if len(counts)!=2:
        return None,records
    def volume(k):
        return (2**k)*k**(k*A)
    out=volume(4)*np.array(counts[0],np.int64)+volume(3)*np.array(counts[1],np.int64)
    check(out[0].sum()>0 and np.all(out.sum(1)==out[0].sum()))
    check(2*volume(3)*volume(4)*len(words)<2**63)
    return out,records


def predict(rows,qs,codes):
    tables=[[int(x,16) for x in t] for t in codes]
    op,h,_=values(A,rows,tables)
    b=len(tables)
    index=np.arange(b)
    result=np.zeros((b,len(qs)),np.int8)
    for j,w in enumerate(qs):
        s=np.zeros(b,np.int32)
        for x in w:
            s=op[index,A*s+x]
        result[:,j]=h[index,s]
    return result


def choose(codes,forecast,wt):
    if not codes:
        return None
    signed=wt[:,1]-wt[:,0]
    hits=forecast@signed+wt[:,0].sum()
    ix=np.lexsort((list(map(len,codes)),-hits))[0]
    return [codes[ix],int(hits[ix]),int(len(signed)*sum(wt[0]))]


def select(rows,pool):
    qs=tape(rows)
    wt,profiles=mixture(rows,qs)
    t=process_time()
    picks={}
    extra=pool['merge']['pool']
    for arm in ARM:
        codes=pool[arm]['pool']
        labels=predict(rows,qs,codes+extra)
        observed=labels[:len(codes)]
        unique=np.unique(observed,axis=0)
        b=unique.sum(0)
        tally=np.column_stack((len(unique)-b,b))
        picks[arm+'-medoid']=choose(codes,observed,tally)
        picks[arm+'-project']=choose(codes,observed,wt) if wt is not None else None
        picks[arm+'-add']=choose(codes+extra,labels,wt) if wt is not None else None
    return dict(picks=picks,mass=profiles,cpu=process_time()-t,words=digest(canonical(qs)))


if __name__=='__main__':
    cold_latent.prepare()
    base=ROOT/'.cache'/'projection'
    base.mkdir(parents=True,exist_ok=True)
    inputs=json.loads((ROOT/'selection.json').read_bytes())
    out=[]
    for (law,i),(k,index,*cert) in zip(cases(),inputs,strict=True):
        check((law,i)==(k,index))
        _,rows,_=draw('test-pair',law,i)
        chunk=[]
        for j,n in enumerate((16,32)):
            p=base/f'{law}-{i}-{n}.json'
            if not p.exists():
                data=json.loads((FOLDER/p.name).read_bytes())['results']
                check(digest(canonical(data))==cert[j] and data['input']==digest(canonical(rows[:n])))
                commit_once(p,canonical(select(rows[:n],data['bank'])))
            chunk.append(json.loads(p.read_bytes()))
        out.append(dict(law=law,index=i,results=chunk))
        if i%8==7:
            print(law,i+1,flush=True)
    path=ROOT/'projected.json'
    if path.exists():
        saved=json.loads(path.read_bytes())
        for report in (out,saved):
            for case in report:
                for rec in case['results']:
                    del rec['cpu']
                    for cost in rec['mass']:
                        del cost['cpu']
        check(saved==out)
    else:
        commit_once(path,canonical(out))
