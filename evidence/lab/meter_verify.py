"""Public-record verifier. Only the host and program interpreter are shared."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from collections import Counter
from random import Random
from .stream_verify import _valid
from .worlds.format_meter import instrument,setup,questions,words
from .stream_verify import _walk,_fit,_verify_export,_verify_cut
from .propose import apply

def digest(v):
    return hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest()

def expand(m,t,x):
    nodes=[(0,x)]
    out=[]
    for i,u in nodes:
        row=[]
        for s,y in m[i]:
            v=(s,t[u].index(y))
            if v not in nodes:nodes.append(v)
            row.append(nodes.index(v))
        out.append(row)
    return out,[u for i,u in nodes]

def audit(r,h,j,clean=True):
    seed,k,d=r['seed'],r['kind'],r['data']
    assert k==('csv','lines','runs','keep','relabel')[j%5] and seed==66300000+h*100+j//5
    assert [tuple(x) for x,y in d[:8]]==setup(seed)
    assert [tuple(x) for x,y in d[16:]]==words(f'later/{seed}',16,12)
    assert [len(x) for x,y in d]==[6]*8+[10]*8+[12]*16
    host=instrument(h,seed,k)
    for data in [d,*r['alternatives'].values()]:
        for x,y in data:assert host(x)==y
    g=r['graphs']
    assert all(_valid(x) for x in (*g.values(),*r['late'].values()))
    assert not g.keys() & r['late'].keys()
    assert set(r['alternatives'])=={'blocked','blind'}
    assert all(len(z)==8 and all(len(w)==10 for w,y in z) for z in r['alternatives'].values())
    assert all(sorted(row)==list(range(4)) for t in r['codes'].values() for row in t)
    assert r['codes']['active'] in (r['codes']['raw'],r['codes']['prior'])
    b=dict(graph=[[0]*4],labels=[0])
    for t in r['tokens']:b=apply(b,t)
    assert b['graph']==g['live']==r['agent']['graph']
    _verify_cut(g,r['edge'])
    for n in (16,32):
        _verify_export(r['programs'][str(n)],g['live'],_fit(g['live'],d[:n]),[x for x,y in d],clean)
    table=r['codes']['active']
    init=d[0][1][0]
    for z,traces in [(r['agent'],d[:16]),(r['blocked'],d[:8]+r['alternatives']['blocked'])]:
        assert len(z['events'])==8 and len(traces)==16
        for i,q in enumerate(z['events'],8):
            e=q['before']
            assert digest(e)==q['stamp'] and e['word']==traces[i][0] and e['prior']==digest(traces[:i])
            rng=Random(f'meter/{seed}/{i-8}')
            offers=[rng.choices(range(4),k=10) for _ in range(32)]
            graphs=[expand(m,table,init) for m in e['models']]
            forecasts=[[[l[t] for t in _walk(mg,w)] for mg,l in graphs] for w in offers]
            assert digest([offers,forecasts])==e['alternatives']
            def split(v):
                return 1-sum(n*n for n in Counter(v).values())/len(v)**2 if v else 0.
            scores=[.01+(split(list(map(tuple,v)))+.5*sum(map(split,zip(*v)))/10 if z is r['agent'] else 0)-.001 for v in forecasts]
            assert len(e['scores'])==33 and np.allclose(scores+[0.],e['scores'],rtol=0,atol=1e-12)
            j0=max(range(32),key=e['scores'].__getitem__)
            assert j0==e['index'] and offers[j0]==e['word']
            preds=forecasts[j0]
            assert preds==e['predictions'] and q['survived']==sum(v==traces[i][1] for v in preds)
        if z['finalists']:assert expand(z['finalists'][0],table,init)[0]==z['graph']
        else:assert z['graph']==[list(range(4))]*4
    q=questions(seed)
    targets=np.array([host(x)[-1] for x in q])
    panels=[np.array(q[:2048]).T,np.array(q[2048:]).T]
    cache={}
    def score(graph,data):
        labels=_fit(graph,data)
        key=digest([graph,labels])
        if key not in cache:
            a=np.array(graph)
            outputs=[]
            for panel in panels:
                state=np.zeros(panel.shape[1],dtype=int)
                for x in panel:state=a[state,x]
                outputs.extend(np.array(labels)[state].tolist())
            assert all(outputs[i]==labels[list(_walk(graph,q[i]))[-1]] for i in (0,1,2047,2048,2303))
            hit=targets==outputs
            cache[key]=[int(hit[:2048].sum()),int(hit[2048:].sum())]
        return cache[key]
    scores={}
    for name,graph in g.items():
        rows=d if name not in r['alternatives'] else d[:8]+r['alternatives'][name]+d[16:]
        scores[name]={str(n):score(graph,rows[:n]) for n in (16,32)}
    for name,graph in r['late'].items():scores[name]={'32':score(graph,d)}
    support={}
    for a,variants in r['archive'].items():
        assert len(variants)<=16
        records=[]
        for m in variants:
            graph,l=expand(m,r['codes'][a],init)
            assert all([l[t] for t in _walk(graph,x)]==y for x,y in d[:16])
            records.append(score(graph,d[:16]))
        if variants:assert records[0]==scores[a]['16']
        support[a]=records
    assert scores['live']==scores['restored']
    return dict(seed=seed,kind=k,scores=scores,support=support,questions=digest(q),targets=digest(targets.tolist()))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    root,h=Path(sys.argv[1]),int(sys.argv[2])
    header,*rows=map(json.loads,(root/f'trial{h}.jsonl').read_text().splitlines())
    assert header['history']==h and len(rows)==20
    assert all(r['codes']['prior']==header['learned']['table'] and r['codes']['wrong']==header['unrelated']['table'] for r in rows)
    with (root/f'scores{h}.jsonl').open('x') as f:
        for i,r in enumerate(rows):
            print(json.dumps(audit(r,h,i),separators=(',',':')),file=f,flush=True)

