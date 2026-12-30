from .distinguish import Learner,short_first,circuit,digest
from .exhaust import author,compare,check
from itertools import islice
from random import Random
from collections import Counter
import json
from pathlib import Path

def case(e,o,cap):
    ask=author(e,o)
    pre=[(w,ask((w,))) for w in islice(short_first(),8)]
    a=Learner(2,cap,ask,pre)
    status=a.run(short_first())
    assert len(a.data)==cap and len(a.attempts)==cap-8
    cold=Learner(2,cap,lambda _:(_ for _ in ()).throw(AssertionError()),list(a.data.items()))
    cold.run(())
    bad=compare(a.graph,e,o)
    if not bad:check(a,e,o)
    for u,v,t,p,q,_ in a.changes:
        assert a.data[u+t]==p and a.data[v+t]==q and p!=q
    err=compare(cold.graph,e,o)
    return dict(state_count=len(a.prefix),axes=a.axes,charged=sum(map(len,a.data)),status=status,
                verdict=('exact' if not bad else 'unresolved' if a.valid() else 'contradicted'),
                cold=('exact' if not err else 'unresolved' if cold.valid() else 'contradicted'),
                same=digest(cold.graph)==digest(a.graph),counterexample=bad,
                graph=json.loads(a.graph),paid=list(a.data.items()),changes=a.changes)

def collect(path):
    with open(path,'x') as stream:
        for n in range(3,7):
            for seed in range(39001,39033):
                rng=Random(100000*n+seed)
                edges=[[rng.randrange(n),rng.randrange(n)] for _ in range(n)]
                responses=[[rng.randrange(2),rng.randrange(2)] for _ in range(n)]
                r=dict(n=n,seed=seed,edges=edges,responses=responses)
                for cap in [16,32]:r[str(cap)]=case(edges,responses,cap)
                assert r['16']['paid']==r['32']['paid'][:16]
                print(json.dumps(r,separators=(',',':')),file=stream,flush=True)

def report(path):
    data=list(map(json.loads,Path(path).read_text().splitlines()))
    assert len(data)==len(set((q['n'],q['seed']) for q in data))==128
    def summary(group):
        return dict(live=Counter(q['verdict'] for q in group),rebuild=Counter(q['cold'] for q in group),
                    same=sum(q['same'] for q in group),symbols=sum(q['charged'] for q in group),
                    states=Counter(q['state_count'] for q in group),witnesses=sum(len(q['changes']) for q in group))
    return {str(n):{p:summary([q[p] for q in data if n==q['n'] or n=='all']) for p in ['16','32']}
            for n in [3,4,5,6,'all']}

if __name__=='__main__':
    path='residual_lab/states.jsonl'
    if not Path(path).exists():collect(path)
    print(json.dumps(report(path),indent=1))
