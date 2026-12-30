"""Reconstruct the public task, grade fresh programs without calling the solver."""
from .stream_verify import _fit,_verify_export,_verify_cut,_score
from .stream_crosscheck import count
from .worlds.workflow import device,catalog
from .run import digest
from .propose import apply
from test_stream_edit import trace
from pathlib import Path
import json,sys

def grade(r,h):
    b,t,w=device(r['seed'],r['kind'],catalog(h)[int(r['kind']=='foreign')])
    d=r['data']
    assert [tuple(x) for x,y in d[:8]]==w
    assert [len(x) for x,y in d]==[6]*8+[10]*8+[12]*16
    assert all(trace(t,x)==y for x,y in d)
    g=r['graphs']
    m=b
    for tok in r['tokens']:
        m=apply(m,tok)
    assert m['graph']==g['live']==g['fresh'] and b['graph']==g['source']
    _verify_cut(g,r['edge'])
    def verify(z,events,snap):
        assert len(events)==8 and len(z)==32 and events[0]['before']==snap
        for j,e in enumerate(events,8):
            assert e['prior']==digest(z[:j])
            assert e['word']==z[j][0] and len(e['word'])==10
            assert trace(t,e['word'])==z[j][1]
            if j>8:assert events[j-9]['after']==e['before']
    verify(d,r['events'],r['snapshot'])
    def measure(x,rows,ns=(16,32)):
        out={}
        for n in ns:
            labels=_fit(x,rows[:n])
            val=count(x,rows[:n],t)
            assert _score(x,labels,t)==val[:2]
            out[str(n)]=val
        return out
    scores={'prefix':measure(b['graph'],d,(8,))}
    for n in (16,32):
        _verify_export(r['programs'][str(n)],g['live'],_fit(g['live'],d[:n]),[x for x,y in d],True)
    for a,x in g.items():
        scores[a]=measure(x,d)
    for a,x in r['other'].items():
        rows=d[:8]+x['extra']+d[16:]
        verify(rows,x['events'],x['snapshot'])
        if a!='buyer_independent':
            assert x['snapshot']==r['snapshot']
        scores[a]=measure(x['graph'],rows)
    for a,x in r['late'].items():
        scores[a]=measure(x,d,(32,))
    return dict(seed=r['seed'],kind=r['kind'],scores=scores)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    root,h=Path(sys.argv[1]),int(sys.argv[2])
    with (root/f'verified{h}.jsonl').open('x') as f:
        for l in (root/f'wf{h}.jsonl').read_text().splitlines()[1:]:
            print(json.dumps(grade(json.loads(l),h),separators=(',',':')),file=f,flush=True)
