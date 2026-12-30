"""Standalone receiver replay using public hosts and independent AST semantics.

Reconstruct bindings, legal probes, consistency veto, logged gate selection,
restoration, bills and scores. A probe is valid if it attains the maximum
within floating-point tie tolerance. Does not retrain the nets, prove
provenance of donors or fresh solver, or observe hidden runtime access.
The mutant gate margin is absent. Check both feasible outcomes if needed.
"""
from collections import Counter
from functools import lru_cache
from itertools import permutations
import json
import numpy as np
from .host import episode, permutation
from .verify import (require, integer, parse, _ports, _bind, _choices, _votes,
                     evaluate_ast, novel_masks)


def replacements(t):
    if type(t) is int:
        return
    if len(t)==3:
        for op in '&|^':
            if op!=t[0]:
                yield [op,*t[1:]]
    for i in range(1,len(t)):
        for branch in replacements(t[i]):
            yield t[:i]+[branch]+t[i+1:]


@lru_cache(maxsize=256)
def mutation(raw):
    """First primitive change outside every relabelled or flipped behavior."""
    t=parse(raw)
    cols=sorted(_ports(t))
    k=len(cols)
    require(1<=k<=4,'sender support')
    grid=(np.arange(1<<k)[:,None]>>np.arange(k)) & 1
    orbit=set()
    for perm in permutations(range(k)):
        y=evaluate_ast(_bind(t,dict(zip(cols,perm))),grid)
        orbit.update((tuple(y),tuple(~y)))
    for alt in replacements(t):
        v=evaluate_ast(_bind(alt,dict(zip(cols,range(k)))),grid)
        if tuple(v) not in orbit:
            return alt
    return None


def binding(tree,x,ids,y,perm,probes=None):
    cols=sorted(_ports(tree))
    assignments=_choices(len(cols))
    distance=(np.asarray(perm)[assignments]!=cols).sum(1)
    local=_bind(tree,dict(zip(cols,range(len(cols)))))
    def outputs(obs,bindings):
        mat=obs[:,bindings].reshape(-1,len(cols))
        return evaluate_ast(local,mat).reshape(len(obs),len(bindings))
    mistakes=np.cumsum(outputs(x[ids],assignments)!=y[:,None],axis=0)
    for i in range(1 if probes else 8,9):
        d=mistakes[i-1]
        err=np.minimum(d,i-d)
        ok=np.flatnonzero(err==err.min())
        order=ok[np.argsort(distance[ok],kind='stable')]
        if i==8:
            return _bind(tree,dict(zip(cols,assignments[order[0]]))),int(err.min())
        top=order[:96]
        outcomes=outputs(x,assignments[top])^(2*d[top]>i)
        weights=np.exp(-2.*distance[top])
        p=(weights*outcomes).sum(1)/weights.sum()
        prefix=x[ids[:i]]
        counts=(prefix==y[:i,None]).sum(0)
        j=int(np.abs(2*counts-i).argmax())
        base=x[:,j]^int(2*counts[j]<i)
        novelty=np.count_nonzero(x[:,None]!=prefix,axis=2).min(1)/10.
        priority=p*(1-p)+.04*np.abs(p-base)+.005*novelty
        priority[ids[:i]]=-1
        index,forecast=probes[i-1]
        require(integer(index)==ids[i] and abs(p[index]-forecast)<5.01e-9 and
                abs(priority[index]-priority.max())<1e-12,'probe or forecast')


def selection(r,w,err,bad,baderr):
    t=r['trees']
    require(t['always']==w and integer(r['errors'])==err,'recipient binding')
    b=t['fresh']
    require(t['consistent']==(b if err else w),'consistency veto')
    gate=r['gate']
    require(type(gate) in (float,int) and np.isfinite(gate),'invalid margin')
    require(t['live']==(w if gate>0 and not err else b),'gate selection')
    require(t['restored']==t['live'],'restoration')
    require(t['wrong']==b or (not baderr and t['wrong']==bad),'infeasible alternate')
    if r['mutant'] is None:
        require(t['wrong']==t['live'],'null mutation')


def audit_live(rows,seeds=range(300,332)):
    send=('scope','rollback')
    receive=send+('unchanged','relabel')
    arms={'always','fresh','live','wrong','restored','consistent'}
    want={(s,k,j,n,a) for s in seeds for k in send for j in receive
          for n in (16,32) for a in (False,True)}
    seen,donors,prefixes,sums=set(),{},{},{}
    @lru_cache(maxsize=16)
    def host(k,s,target):
        return episode(k,s,recipient='fresh' if target else False)
    for r in rows:
        s,k,j,n,a=integer(r['seed']),r['source'],r['target'],integer(r['donor_cap']),r['active']
        key=s,k,j,n,a
        require(key in want and key not in seen and type(a) is bool,'bad live grid')
        seen.add(key)
        require(integer(r['units'])==96,'receiver cost')
        raw=json.dumps(r['donor'])
        for kind,tag,cap in ((k,'donor_',n),(j,'',8)):
            x,truth,first=host(kind,s,not tag)
            ids=list(map(integer,r[tag+'ids']))
            require(len(ids)==len(set(ids))==cap and min(ids)>=0 and max(ids)<len(x),'invalid purchases')
            require((ids[:8]==first) if tag or not a else (ids[0]==0),'wrong start')
            require(list(map(integer,r[tag+'y']))==truth[ids].tolist(),'bad replies')
            group=(s,'sender') if tag else (s,raw,a)
            for i in range(8 if tag else 0,cap):
                token=group,tuple(ids[:i]),tuple(truth[ids[:i]])
                require(prefixes.setdefault(token,ids[i])==ids[i],'prefix divergence')
        signature=raw,r['donor_ids'],r['donor_y']
        require(donors.setdefault((s,k,n),signature)==signature,'sender changed')
        require(len(r['probes'])==(7 if a else 0),'probe count')
        require(set(r['trees'])==set(r['scores'])==arms,'live arms')
        require(mutation(raw)==r['mutant'],'alternate semantics')
        y=truth[ids].astype(int)
        w,err=binding(r['donor'],x,ids,y,permutation(s),r['probes'])
        bad,e=(w,err) if r['mutant'] is None else binding(r['mutant'],x,ids,y,permutation(s))
        selection(r,w,err,bad,e)
        hold=np.ones(len(x),dtype=bool)
        hold[ids]=False
        novel=novel_masks(truth,ids)[16]  # ids[:16] contains exactly the eight buys.
        for arm,tree in r['trees'].items():
            good=_votes(tree,x,ids,y)==truth
            right=int(good[hold].sum())
            require(integer(r['scores'][arm])==right,'live score')
            sums.setdefault((k,j,n,a,arm),Counter()).update(
                total=int(hold.sum()),right=right,novel=int(good[novel].sum()),novel_total=int(novel.sum()))
    require(seen and seen==want,'incomplete live grid')
    return dict(records=len(seen),donor_purchases=16*len(donors),recipient_purchases=8*len(seen),
                groups=[dict(source=k,target=j,donor_cap=n,active=a,arm=b,**v)
                        for (k,j,n,a,b),v in sorted(sums.items())])
