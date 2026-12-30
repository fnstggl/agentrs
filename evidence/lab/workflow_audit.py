"""Reproduce causal history and fork final evidence, without calling a host for replies."""
from pathlib import Path
from .workflow_study import restart,train,KINDS
from .workflow import session,calibrate
from .workflow_verify import device,catalog,count,_score,_fit
from .run import digest
import sys,json

def audit(r,h,p):
    seed,k,d=r['seed'],r['kind'],r['data']
    b,t,w=device(seed,k,catalog(h)[int(k=='foreign')])
    it=iter(d[8:16])
    def read(word):
        x,y=next(it)
        assert list(word)==x
        return y
    z=session(b,d[:8],read,p,seed)
    assert next(it,None) is None and digest(z['events'])==digest(r['events'])
    assert z['graph']==r['graphs']['live'] and digest(z['best'])==digest(r['best'])
    base=calibrate(b,d[:8])
    arms=dict(freeze12=d[:12],repeat=d[:12]+d[8:12],erase=d[:8]+d[12:16])
    out=dict(seed=seed,kind=k,scores={},bills={},graphs={})
    for a,data in arms.items():
        g,work=restart(base,data,p,'fresh')
        out['graphs'][a]=g
        out['bills'][a]=work
        s={}
        for n in (16,32):
            s[str(n)]=count(g,d[:n],t)
            assert s[str(n)][:2]==_score(g,_fit(g,d[:n]),t)
        out['scores'][a]=s
    return out

if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    root,h=Path(sys.argv[1]),int(sys.argv[2])
    p,m=train(h)
    rows=list(map(json.loads,(root/f'wf{h}.jsonl').read_text().splitlines()))
    assert len(rows)==41 and rows[0]['counts']==m['counts']
    with (root/f'audit{h}.jsonl').open('x') as f:
        for r in rows[1:]:
            print(json.dumps(audit(r,h,p['joint']),separators=(',',':')),file=f,flush=True)
