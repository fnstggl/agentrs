"""Independent support verification and exact scoring of committed systems."""
import json,sys
from pathlib import Path
from time import process_time_ns
from .prefix_check import certify,verify
from .stream_verify import _verify_cut,_verify_export,_score,_fit
from .stream_crosscheck import count
from .propose import apply
from .worlds.stream_edit import commissioning,device
from .worlds.stream_external import device as terminal
from test_stream_edit import shape,trace,minimal
from .run import digest


def grade(r):
    start=process_time_ns()
    seed,kind=r['seed'],r['kind']
    if kind=='terminal':
        b,t,initial=terminal(seed)
    else:
        b,t=device(seed,kind)
        initial=commissioning(seed)
    assert minimal(t)
    data,gs=r['data'],r['graphs']
    assert len(data)==32 and [tuple(w) for w,y in data[:8]]==initial
    assert [len(x) for x,y in data]==[6]*8+[10]*8+[12]*16
    assert all(trace(t,x)==y for x,y in data)
    assert len(r['events'])==8
    for j,e in enumerate(r['events'],8):
        assert e['prior']==digest(data[:j]) and len(e['forecasts'])>=1
        if e['aliases']:
            u,v,z,old,alt=e['aliases']
            assert any((u+z)==w[:len(u+z)] and y[len(u+z)]==old for w,y in data[:j])
            assert (v+z)==data[j][0][:len(v+z)] and old!=alt
            assert e['refuted']==(data[j][1][len(v+z)]!=old)
    _verify_cut(gs,r['edge'])
    m=b
    for x in r['tokens']:
        m=apply(m,x)
    assert gs['source']==b['graph'] and gs['live']==gs['restored']==gs['rebuild']==m['graph']
    assert r['work']['timed']['cpu_ns']>=r['work']['active']['cpu_ns']
    scores={}
    def measure(name,g,d,points=(16,32)):
        scores[name]={}
        for n in points:
            pred=_fit(g,d[:n])
            forward=_score(g,pred,t)
            backward=count(g,d[:n],t)
            assert forward==backward[:2]
            scores[name][str(n)]=backward
    measure('prefix',gs['source'],data,(8,))
    for name,g in gs.items():
        measure(name,g,data)
    for name,g in r['late'].items():
        measure(name,g,data,(32,))
    for name,a in r['buyers'].items():
        assert len(a['extra'])==8 and all(len(w)==10 and trace(t,w)==y for w,y in a['extra'])
        d=data[:8]+a['extra']+data[16:]
        measure(name,a['g'],d)
        measure(name+'_new',a['reconstructed'],d)
    g=gs['live']
    certificates={}
    for n in (16,32):
        y=_fit(g,data[:n])
        _verify_export(r['programs'][str(n)],g,y,[w for w,_ in data],True)
        c=certify(g,data[:n])
        verify(g,data[:n],c)
        assert c['lower']<=len(t['graph'])
        assert bool(c['witnesses'])==bool(scores['live'][str(n)][2])
        certificates[str(n)]=c
    return dict(seed=seed,kind=kind,needed=len(t['graph']),size=len(g),shape=digest(shape(b)),
                scores=scores,certificates=certificates,cpu_ns=process_time_ns()-start)


def records(path):
    with Path(path).open() as f:
        raw=list(map(json.loads,f))
    h=raw[0]['history']
    assert len(raw)==42 and h==raw[-1]['history']
    for j,r in enumerate(raw[1:-1]):
        assert r['seed']==22000000+100*h+j//5 and r['kind']==('nest','escape','keep','relabel','terminal')[j%5]
        yield r


if __name__=='__main__':
    for r in records(sys.argv[1]):
        print(json.dumps(grade(r),separators=(',',':')),flush=True)
