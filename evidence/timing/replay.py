"""Fresh process replay on paid traces. Diagnostics run only after the graph
and every receipt have been checked. No change to training or decisions."""
import hashlib,json,sys
from collections import Counter
import numpy as np
from .regrade import load,truth,X,digest
from . import fork as actor
from .run import split
from lab.merge_live import train,practice,emit,rank,predict,fit
from lab.alias_graph import nodes

def plain(o):return json.loads(json.dumps(o))
def replay(r,net,buyers):
    # Instrument the exact caller, without reimplementing its search.
    pre=list(map(tuple,r['start']))
    b=r['buy']['live']
    offers,_,ask=split(r['seed'],pre)
    queue=list(zip(b['receipts'],b['rows']))
    def paid(f):
        g,(idx,y)=queue.pop(0)
        assert plain(f)==g and f['row']==idx
        return y
    archive=[]
    def capture(pool,data,bill):
        if len(data) in (8,12,16):archive.append((len(data),tuple(pool)))
        return rank(pool,data,bill)
    assert actor.rank is rank
    actor.rank=capture
    try:seen,t,stages,bill=actor.fork(pre,offers,net,buyers,'live',paid)
    finally:actor.rank=rank
    assert not queue and plain(stages)==b['stages'] and bill==r['cost']['live'][1]
    assert plain(t)==r['graphs']['live']
    for n in ['16','32']:
        assert digest(emit(t))==r[n]['live']['vm']
    return seen,dict(archive),t

def diagnose(r,seen,history,t):
    y=truth(r['seed'])[0][r['kind']]
    programs=history[16]
    ids,z=np.asarray(seen).T
    A=predict(programs,X[ids])
    signs,shift,err=fit(A,z)
    # Exact match on every public state requires zero residuals on paid rows.
    # Cull by a small diagnostic panel, then check every surviving function.
    rows=np.random.default_rng(77).choice(len(y),96,replace=False)
    matches=np.where(err==0)[0]
    def test(ix,rows):
        v=predict([programs[i] for i in ix],X[rows])
        return ix[((signs[ix,None]*v+shift[ix,None])==y[rows]).all(1)]
    if len(matches):matches=test(matches,rows)
    if len(matches):matches=test(matches,np.arange(len(y)))
    first=next((n for n in (8,12,16) if len(matches) and min(matches)<len(history[n])),None)
    # A held answer that all stored explanations get wrong identifies
    # a missing explanation or premature pruning in the buyer.
    trace=r['buy']['live']
    outside=sum(y not in f['rivals'] for f,(_,y) in zip(trace['receipts'],trace['rows']))
    unanimous=sum(len(set(f['rivals']))==1 and y not in f['rivals'] for f,(_,y) in zip(trace['receipts'],trace['rows']))
    leaves=[v for v in nodes(t) if isinstance(v,int)]
    return dict(seed=r['seed'],kind=r['kind'],checked=8,bank=len(programs),
                repeated=len(leaves)>len(set(leaves)),perfect=int(sum(err==0)),
                covered=len(matches),first=first,miss=outside,unanimous=unanimous,
                exact=r['16']['live']['all']==4096)
def run(p):
    head,*rows=load(p)
    h=head['history']
    net,_=train(h)
    assert hashlib.sha256(b''.join(x.tobytes() for x in net)).hexdigest()==head['practice_sha']
    buyers=practice(h+22222)
    for r in rows:
        print(json.dumps(diagnose(r,*replay(r,net,buyers))),flush=True)
if __name__=='__main__':
    for p in sys.argv[1:]:run(p)
