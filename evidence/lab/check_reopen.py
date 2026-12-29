"""Reconstruct each refit and grade without using witness or the study runner."""
import json,sys
from pathlib import Path
from random import Random
from .check_field import _require,_graph,_answer,_decode,_measure,_labels,_digest,_edits,device

def audit(z,r):
    _require(z['original']==_digest(r) and z['seed']==r['seed'] and z['kind']==r['kind'],'source')
    seed=z['seed']
    base,h=device(seed,z['kind'])
    def block(k,n):
        return [_answer(h,_decode(v,k)) for v in Random((seed+5)*100+k).sample(range(4**k),n)]
    data=block(5,8)
    offers=Random(seed).sample(range(4096),192)
    for j in range(8):
        choice=(r['path']+[0]*8)[j] or 0
        data.append(_answer(h,_decode(offers[j*24+choice],6)))
    _require(_digest(data)==r['observed'],'observations')
    tail=block(7,16)
    g=z['graphs']
    _require(g['locked']==r['graphs']['live'],'freeze')
    _require(set(g)==set(z['scores'])==set('locked first repeat warm cold long merge guarded restored cut'.split()),'arms')
    _edits(base,dict(edits=z['edits'],graphs=dict(fixed=base['graph'],live=g['guarded'],restore=g['restored'],edge=g['cut'])))
    for name,t in g.items():
        d=data if name=='first' else data+tail
        labels=_labels(_graph(t),d)
        q,e=_measure(t,labels,h)
        ok=all(_answer(dict(graph=t,labels=labels),w)==[w,y] for w,y in d)
        _require(z['scores'][name]==dict(q=q,exact=e,consistent=ok),name)
    scores=z['scores']
    _require(z['contradiction']==(not scores['locked']['consistent']),'guard')
    take=z['contradiction'] and scores['warm']['consistent']
    _require(g['guarded']==g['warm' if take else 'locked'],'gate')
    return 1

def verify(root,dest):
    n=0
    for i in range(8):
        raw=iter(map(json.loads,(Path(dest)/f'reopen_{i}.jsonl').open()))
        for k in ('compound','nested','keep','relabel'):
            for r in map(json.loads,(Path(root)/f'pg2_{i}_{k}.jsonl').open()):
                n+=audit(next(raw),r)
        _require(next(raw,None) is None,'extra rows')
    _require(n==512,'coverage')
    return n

if __name__=='__main__':
    print(verify(*sys.argv[1:]))
