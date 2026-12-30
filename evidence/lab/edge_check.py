"""Recompute the decision from public graph data and independently score the deployment."""
from collections import Counter
import sys,json
from pathlib import Path
from random import Random
from .distinction_check import stamp,different
from .stream_verify import _valid,_walk,_verify_export,_verify_cut,_fit,_score
from .worlds.edit_window import device,truth
from .propose import apply

def view(m,w):
    g,y=m
    return [y[s] for s in _walk(g,w)]

def check_event(e,d,seed,i,arm):
    t=e['before']
    assert e['stamp']==stamp(t) and t['observed']==stamp(d)
    pool=t['pool']
    assert len(t['witness'])==len(pool)-1<=40 and all(_valid(g) for g,y in pool)
    assert all(view(m,w)==y for m in pool for w,y in d)
    rng=Random(f'new/continuations/{seed}/{i}')
    options=[rng.choices(range(4),k=10) for _ in range(128)]
    base=pool[0]
    for m,w in zip(pool[1:],t['witness'],strict=True):
        assert w==different(*base,dict(graph=m[0],labels=m[1]))
        options.append(w+rng.choices(range(4),k=10-len(w)))
    assert stamp(options)==t['options']
    def edges(w):return list(zip(_walk(base[0],w),w))
    visits=Counter(v for w,y in d for v in edges(w))
    scores=[]
    for w in options:
        cover=sum(1/(1+visits[v]) for v in sorted(set(edges(w))))
        votes=Counter(tuple(view(m,w)) for m in pool)
        spread=sum(n*(len(pool)-n) for n in votes.values())
        scores.append((spread if arm=='challenge' else 0,cover))
    assert scores==list(zip(t['disagreement'],t['coverage'],strict=True))
    j=scores.index(max(scores))
    assert j==t['index'] and options[j]==t['word']
    assert t['pred']==[view(m,t['word']) for m in pool]
    return t['pred']

def audit(r):
    seed,k=r['seed'],r['kind']
    setup,ask=device(seed,k)
    hidden=truth(seed,k)
    rng=Random(f'window/{seed}/later')
    assert len(r['later'])==16
    for w,y in r['later']:assert w==rng.choices(range(4),k=12) and y==ask(w)
    out={}
    for a,z in r['arms'].items():
        d=z['data']
        assert len(d)==16 and len(z['events'])==8
        assert [tuple(w) for w,y in d[:8]]==setup
        assert all(ask(w)==y for w,y in d)
        counts=Counter()
        for i,e in enumerate(z['events']):
            w,y=d[8+i]
            assert w==e['before']['word']
            preds=check_event(e,d[:8+i],seed,i,a)
            counts['distinct']+=int(len(set(map(tuple,preds)))>1)
            counts['miss']+=int(y not in preds)
            counts['rescued']+=int(y!=preds[0] and y in preds)
        m=dict(graph=[[0]*4],labels=[0])
        for tok in z['edits']:m=apply(m,tok)
        graphs=z['graphs']
        assert m['graph']==graphs['live']
        _verify_cut(graphs,z['edge'])
        if a=='challenge':assert graphs['live']==graphs['rebuild16']
        rows=d+r['later']
        scores={}
        for name,g in graphs.items():
            assert _valid(g)
            scores[name]={}
            for n in ((32,) if name.endswith('32') else (16,32)):
                labels=_fit(g,rows[:n])
                if name=='live':
                    _verify_export(z['program' if n==16 else 'late'],g,labels,[w for w,y in rows],True)
                    if n==16:assert all(view((g,labels),w)==y for w,y in d)
                acc,exact=_score(g,labels,hidden)
                w=different(g,labels,hidden)
                assert (w is None)==exact
                if w is not None:assert view((g,labels),w)!=ask(w)
                scores[name][str(n)]=[acc,exact,w]
        out[a]=dict(counts=dict(counts),scores=scores,bill=z['bill'])
    return dict(seed=seed,kind=k,arms=out)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    rows=list(map(json.loads,Path(sys.argv[1]).read_text().splitlines()))
    assert len(rows)==40
    for i,r in enumerate(rows):
        assert r['seed']==82001+i//5 and r['kind']==('overwrite','insert','erase','keep','relabel')[i%5]
        print(json.dumps(audit(r),separators=(',',':')),flush=True)
