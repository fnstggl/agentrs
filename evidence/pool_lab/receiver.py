"""Prospective mechanistic check. No donor-specific wiring or head."""
from time import process_time_ns
import json
from random import Random
import numpy as np
from .device import trial,setup,goals
from .slots import discover,separate,check,digest,Program
from .route import CANDIDATES,BASE,offers,matrix,pick,rebuild,artifact
from .screen import LRU,deploy

def learn():
    def practice(without):
        def ask(w):
            if without and len(w)>6:
                # Counterfactual response to just the disproof (not real practice).
                return 1
            return trial(w,(0,),False,0,'memo')
        return discover(ask)
    post,report=practice(False)
    prior,alt=practice(True)
    check(report['receipts'][:-1]==alt['receipts'][:-1] and
          report['receipts'][-1]['word']==alt['receipts'][-1]['word'] and
          report['receipts'][-1]['y']!=alt['receipts'][-1]['y'])
    check(separate(post,LRU) is None and separate(prior,post))
    return post,prior

def permute(law):
    # Reverse the physical addresses with the same source and destination renaming.
    k=len(law[0])
    def rename(i):return k if i==k else k-1-i
    return tuple(tuple(rename(i) for i in row[::-1]) for row in (law[0],)+law[:0:-1])

def foil(w,layout,alias,invert):
    # On touching the oldest entry, only move it ahead by one position.
    banks={}
    for x in w:
        s=banks.setdefault(layout[x//64],[])
        k=x%64 if alias else x
        hit=k in s
        if not hit:
            s.append(k)
            if len(s)>3:s.pop(0)
        else:
            j=s.index(k)
            if j<len(s)-1:s[j],s[j+1]=s[j+1],s[j]
    return int(hit)^invert

def inputs(laws):
    sep=separate(*laws)
    # Earliest balanced question breaks ties. No target identity.
    words=(offers()[0],sep)+offers()[8:]
    A,B=[matrix(words,l)[0] for l in laws]
    return words,A,B,np.hstack([A,B])

def spend(words,V,ask):
    seen=[];log=[]
    ids=np.arange(V.shape[1])
    for n in range(8):
        votes=V[:,ids].sum(1)
        split=np.minimum(votes,len(ids)-votes)
        for i,y in seen:split[i]=-1
        i=int(split.argmax()) if n else 0
        yes=int(votes[i]) if not n or seen[0][1] else len(ids)-int(votes[i])
        info=dict(id=i,live=len(ids),yes=yes if n else None,word=words[i],
                  available=8-n,ids=digest(ids.tolist()))
        info['commit']=digest([info,seen])
        y=ask(words[i])
        seen.append((i,y))
        log.append(dict(info,y=y))
        ids=ids[(V[i,ids]^(1-seen[0][1]))==y]
        check(len(ids)>0)
    return seen,log

def select(V,paid):
    mismatch=np.zeros(V.shape[1],int)
    for i,y in paid:mismatch+=V[i]^(1-paid[0][1])^y
    return pick(V,np.flatnonzero(mismatch==mismatch.min())),int(mismatch.min())

def receiver(laws,mat,ask,goals):
    words,A,B,V=mat
    paid,logs=spend(words,V,ask)
    post,prior=laws
    ix,err=select(A,paid)
    jx,bad=select(B,paid)
    ref=pick(V,rebuild(V,paid))
    code=artifact(ref%len(CANDIDATES),laws[ref//len(CANDIDATES)])
    graphs=dict(intact=artifact(ix,post),wrong=artifact(jx,prior),deleted=artifact(BASE,post),
                cut=artifact(ix,prior),sham=artifact(ix,permute(post)),restored=artifact(ix,post),
                independent=code,consistent=code if err else artifact(ix,post),stack=artifact(ix,LRU))
    cold=deploy(graphs,[(words[i],y) for i,y in paid],goals)
    check(cold['intact']==cold['restored'] and cold['intact'][1:]==cold['sham'][1:]==cold['stack'][1:])
    return dict(logs=logs,after=ix,before=jx,independent=ref,disproofs=[err,bad],cold=cold)

def run(seed,kind,misled,laws,mat):
    params=(*setup(seed,kind)[:2],seed%2)
    def ask(w):
        return (foil if misled else trial)(w,*params)
    rng=Random(89001+seed)
    qs=goals(seed)
    for i in range(8):
        token=rng.sample(range(8,64),4)
        qs.append(tuple(64*i+token[j] for j in separate(*laws)))
    t=process_time_ns()
    result=receiver(laws,mat,ask,qs)
    elapsed=process_time_ns()-t
    gold=sum(ask(w)<<j for j,w in enumerate(qs))
    def scores(p):
        d=p[2]^gold
        return [128-(d&((1<<128)-1)).bit_count(),8-(d>>128).bit_count()]
    return dict(seed=seed,kind=kind,misled=misled,truth=gold,inputs=digest(qs),
        cpu_ns=elapsed,correct={k:scores(v) for k,v in result['cold'].items()},**result)

if __name__=='__main__':
    laws=learn()
    mat=inputs(laws)
    for seed in range(301,333):
        for kind in ('alias','evict'):
            for misled in (False,True):
                print(json.dumps(run(seed,kind,misled,laws,mat),separators=(',',':')),flush=True)
