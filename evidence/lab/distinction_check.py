"""Independent grading of observed continuation constraints and deployments."""
from collections import deque,Counter
from pathlib import Path
import sys,json,hashlib
from random import Random
from .stream_verify import _score,_valid,_fit,_verify_export,_walk
from .worlds.edit_window import device,truth
from .propose import apply

def stamp(obj):
    return hashlib.sha256(json.dumps(obj,separators=(',',':')).encode()).hexdigest()

def different(g,y,target):
    todo=deque([(0,0,[])])
    seen=set()
    while todo:
        s,t,w=todo.popleft()
        if (s,t) in seen:continue
        seen.add((s,t))
        if y[s]!=target['labels'][t]:return w
        for a in range(4):todo.append((g[s][a],target['graph'][t][a],w+[a]))
    return None

def end(g,w):
    i=0
    for a in w:i=g[i][a]
    return i

def validate(z,setup,ask,active=True):
    d,g=z['data'],z['graph']
    assert len(d)==16 and [tuple(w) for w,y in d[:8]]==setup
    assert _valid(g)
    assert len(z['events'])==8
    for w,y in d:assert y==ask(w)
    differing=surprise=0
    for j,event in enumerate(z['events'],8):
        e=event['before']
        w,y=d[j]
        assert len(w)==10 and w==e['word'] and stamp(e)==event['stamp'] and stamp(d[:j])==e['observed']
        p=[[v[s] for s in _walk(a,w)] for a,v in e['pool']]
        assert p==e['pred']
        counts=Counter(map(tuple,p))
        i=e['index']
        assert len(p)**2-sum(v*v for v in counts.values())==e['scores'][i]
        assert i==(e['scores'].index(max(e['scores'])) if active else 0)
        differing+=len(counts)>1
        surprise+=y not in p
    known={}
    for w,y in d:
        for i,v in enumerate(y):assert known.setdefault(tuple(w[:i]),v)==v
    proofs={}
    for u,v,a in z['witnesses']:
        u,v,a=map(tuple,(u,v,a))
        assert u<v and known[u]==known[v] and a and known[u+a]!=known[v+a]
        assert end(g,u)!=end(g,v)
        proofs[u,v]=a
    assert len(proofs)==len(z['witnesses'])
    # A second construction from suffix intersections checks completeness.
    futures={u:{v[len(u):]:y for v,y in known.items() if v[:len(u)]==u} for u in known}
    assert set(proofs)=={(u,v) for u in known for v in known if u<v and known[u]==known[v]
        and any(futures[v].get(a,x)!=x for a,x in futures[u].items())}
    m=dict(graph=[[0]*4],labels=[0])
    for tok in z['edits']:m=apply(m,tok)
    assert m['graph']==g
    labels=_fit(g,d)
    assert all([labels[i] for i in _walk(g,w)]==y for w,y in d)
    _verify_export(z['program'],g,labels,[w for w,y in d],True)
    return dict(disagree=differing,surprise=surprise,proofs=len(proofs),states=len(g))

def audit(r):
    h,k=r['seed'],r['kind']
    setup,ask=device(h,k)
    truth_graph=truth(h,k)
    rows=r['rows']
    assert r['active']['data']==rows[:16] and len(rows)==32
    rng=Random(f'window/{h}/later')
    for w,y in rows[16:]:assert w==rng.choices(range(4),k=12) and y==ask(w)
    g=r['models']
    assert g['live']==r['active']['graph']==g['rebuild16']
    assert g['blocked']==r['blocked']['graph']
    cut=[u[:] for u in g['live']]
    edge=r['active']['edge']
    if edge:
        i,a,u,v=edge
        assert cut[i][a]==u!=v
        cut[i][a]=v
    assert cut==g['cut']
    info={key:validate(r[key],setup,ask,key=='active') for key in ('active','blocked')}
    _verify_export(r['extra'],g['live'],_fit(g['live'],rows),[w for w,y in rows],True)
    scores={}
    for a,t in g.items():
        assert _valid(t)
        data=rows if a!='blocked' else r['blocked']['data']+rows[16:]
        scores[a]={}
        for n in ((32,) if a.endswith('32') else (16,32)):
            labels=_fit(t,data[:n])
            acc,exact=_score(t,labels,truth_graph)
            w=different(t,labels,truth_graph)
            assert exact==(w is None)
            if w is not None:assert ask(w)[-1]!=labels[end(t,w)]
            scores[a][str(n)]=[acc,exact,w]
    return dict(seed=h,kind=k,info=info,scores=scores)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    rows=list(map(json.loads,Path(sys.argv[1]).read_text().splitlines()))
    assert len(rows)==40
    for i,r in enumerate(rows):
        assert r['seed']==81001+i//5 and r['kind']==('overwrite','insert','erase','keep','relabel')[i%5]
        print(json.dumps(audit(r),separators=(',',':')),flush=True)
