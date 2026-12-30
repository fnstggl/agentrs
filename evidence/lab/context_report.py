"""python -m lab.context_report CONTEXT_FOLDER REFINE_FOLDER > report.json
No outcome filtering. All costs exclude timing. Scores use the two independent
forward and backward counts. The original grading pass isolates live exports.
"""
from collections import Counter
from pathlib import Path
import json, sys
import numpy as np
from .context_graph import cold
from .context_study import terminal, remapping, align, trace
from .stream_session import randoms, deploy
from .stream_verify import _verify_export, _verify_cut, _fit, _score
from .stream_crosscheck import count
from .propose import apply
from .run import digest


def read(path,n):
    x=list(map(json.loads,path.read_text().splitlines()))
    if len(x)!=n:
        raise ValueError(f'incomplete {path}: expected {n}, got {len(x)}')
    return x


def basic(r,seed,kind):
    assert (r['seed'],r['kind'])==(seed,kind)
    b,t,w=(terminal if kind=='terminal' else remapping)(seed)
    d=r['data']
    assert [tuple(x) for x,y in d[:8]]==w
    assert [len(x) for x,y in d]==[6]*8+[10]*8+[12]*16
    assert all(trace(t,x)==y for x,y in d)
    return b,t,d


def measure(g,d,t,ns=(16,32),programs=None):
    out={}
    for n in ns:
        z=count(g,d[:n],t)
        y=_fit(g,d[:n])
        assert _score(g,y,t)==z[:2]
        if programs is not None:
            _verify_export(programs[str(n)],g,y,[w for w,_ in d],False)
        out[str(n)]=z
    return out


def verify(r,v,seed,kind):
    b,t,d=basic(r,seed,kind)
    assert [tuple(x) for x,y in d[16:]]==randoms(f'context-post/{seed}',16,12)
    g=r['graphs']
    assert set(g)=={'live','cut','restored','fresh','source','library','no_prior','wide'}
    assert set(r['late'])=={'wide32','fresh32'} and set(r['other'])=={'no_reuse','random'}
    m=b
    for tok in r['tokens']:
        m=apply(m,tok)
    assert m['graph']==g['live']==g['restored'] and g['source']==b['graph']
    _verify_cut(g,r['edge'])
    raw,_,hyp=cold(b,d[:16])
    assert raw==g['fresh'] and align(b,raw,d[:8])==g['live']
    assert json.loads(json.dumps(hyp))==r['hyp']
    raw32,_,hyp32=cold(b,d)
    assert raw32==r['late']['fresh32'] and json.loads(json.dumps(hyp32))==r['hyp32']
    assert cold(b,d[:16],False)[0]==g['no_prior']
    scores={'prefix':measure(g['source'],d,t,(8,))}
    for a,x in g.items():
        scores[a]=measure(x,d,t,programs=r['programs'] if a=='live' else None)
    for a,x in r['late'].items():
        scores[a]=measure(x,d,t,(32,))
    for a in ('live','random','no_reuse'):
        obj=r if a=='live' else r['other'][a]
        z=d if a=='live' else d[:8]+obj['extra']+d[16:]
        assert len(z)==32 and len(obj['events'])==8
        assert all(len(x)==10 and trace(t,x)==y for x,y in z[8:16])
        for i,event in enumerate(obj['events'],8):
            assert event['prior']==digest(z[:i])
            assert bool(event['models'])==bool(event['forecasts'])
        if a!='live':
            x,_,pool=cold(b,z[:16],a!='no_reuse')
            assert x==obj['graph'] and json.loads(json.dumps(pool))==obj['hyp']
            scores[a]=measure(x,z,t)
    assert scores['live']==scores['fresh']==scores['restored']
    assert v==dict(scores=scores,seed=seed,kind=kind,required=len(t['graph']))
    return scores


def archived(r,seed):
    b,t,d=basic(r,seed,'terminal')
    graphs={};work={};pool={}
    for n in (16,32):
        g,c,h=cold(b,d[:n])
        graphs[str(n)]=g
        work[str(n)]=c
        pool[str(n)]=h
    x=graphs['16']; y=graphs['32']
    scores=dict(live=measure(x,d,t,programs={str(n):deploy(x,d[:n]) for n in (16,32)}),
                fresh32=measure(y,d,t,(32,),{'32':deploy(y,d)}),
                previous=measure(r['graphs']['live'],d,t,programs=r['programs']),
                previous32=measure(r['late']['refine32'],d,t,(32,)))
    return dict(seed=seed,transcript=digest(d),graphs=graphs,work=work,
                hypotheses=pool,scores=scores)


def totals(bills):
    return dict(sum((Counter({k:v for k,v in b.items() if isinstance(v,(int,float))
                              and k not in ('cpu_ns','recipe')}) for b in bills),Counter()))


def summary(samples,prior=False):
    assert len(samples)==64
    table={a:{n:np.array([s[a][n] for s in samples]) for n in row}
           for a,row in samples[0].items()}
    ix=np.random.default_rng(152).integers(8,size=(20000,8))
    def effect(x,y):
        d=(x[:,0]-y[:,0]).reshape(8,8).mean(1)
        return dict(mean=float(d.mean()),ci=np.quantile(d[ix].mean(1),[.025,.975]).tolist(),
                    histories=d.tolist())
    result={}
    for name,points in table.items():
        z=result[name]={}
        for n,a in points.items():
            q=z[n]=dict(accuracy=float(a[:,0].mean()),exact=int(a[:,1].sum()),
                        fits=int(sum(a[:,2]==0)),contradictions=int(sum(a[:,2])),
                        fit_but_wrong=int(sum((a[:,2]==0)&(a[:,1]==0))))
            if n!='8':
                q['live_minus']=effect(table['live'][n],a)
            if n=='32' and '16' in points:
                q['passive_gain']=effect(a,points['16'])
    result['fresh32_minus']= {a:effect(table['fresh32']['32'],table[a]['32'])
                              for a in (('previous32','live') if prior else ('wide32','live'))}
    if not prior:
        result['live16_minus_prefix']=effect(table['live']['16'],table['prefix']['8'])
    return result


def support(pools):
    return dict(empty=sum(not p for p in pools),top_depth=dict(Counter(p[0][0] for p in pools if p)),
                models=sum(len(p) for p in pools))


def report(folder,old):
    if not __debug__:
        raise RuntimeError('enable assertions')
    types=('terminal','remapping')
    inputs={k:[] for k in types}
    samples={k:[] for k in types}
    past=[]
    for h in range(8):
        rows=read(folder/f'ctx{h}.jsonl',16)
        grades=read(folder/f'eval{h}.jsonl',16)
        archive=read(old/f'panel{h}.jsonl',42)
        assert archive[0]['history']==archive[-1]['history']==h
        for i,(r,v) in enumerate(zip(rows,grades,strict=True)):
            k=types[i%2]
            samples[k].append(verify(r,v,31000000+100*h+i//2,k))
            inputs[k].append(r)
        for i,r in enumerate(archive[1:-1]):
            k=('nest','escape','keep','relabel','terminal')[i%5]
            seed=22000000+100*h+i//5
            assert (r['kind'],r['seed'])==(k,seed)
            if k=='terminal':
                past.append(archived(r,seed))
    out=dict(verified=128,histories=8,replicates=20000,bootstrap_seed=152,
             budget={'prefix':[8,48],'freeze':[16,128],'refit':[32,320]},
             budget_units=['sequences','commands excluding reset'])
    for k,rs in inputs.items():
        z=out[k]=dict(scores=summary(samples[k]),
                      states=dict(Counter(len(r['graphs']['live']) for r in rs)),
                      cuts=sum(r['edge'] is not None for r in rs),
                      costs={a:totals([r['costs'][a] for r in rs]) for a in rs[0]['costs']},
                      support={'fresh32':support([r['hyp32'] for r in rs])})
        for a in ('live','no_reuse','random'):
            cohort=rs if a=='live' else [r['other'][a] for r in rs]
            s=z['support'][a]=support([r['hyp'] for r in cohort])
            s['fallback_actions']=sum(not ev['models'] for r in cohort for ev in r['events'])
    out['archived']=dict(scores=summary([r['scores'] for r in past],True),
                         support={n:support([r['hypotheses'][n] for r in past]) for n in ('16','32')},
                         records=past)
    return out


if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1]),Path(sys.argv[2])),indent=1,allow_nan=False))
