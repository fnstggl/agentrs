"""Blind test and exploratory cross of data choice with the batch solver."""
from pathlib import Path
import json,sys
from .workflow_study import train,KINDS,restart
from .workflow import calibrate
from .workflow_verify import device,catalog,count,_fit,_score
from .context_report import read,summary
from .stream_session import randoms
from test_stream_edit import trace

def cross(root,h):
    priors,practice=train(h)
    plan,*others=read(root/f'blind{h}.jsonl',41)
    train_records,*original=read(root/f'wf{h}.jsonl',41)
    assert train_records['counts']==practice['counts'] and plan['history']==h
    with (root/f'cross{h}.jsonl').open('x') as f:
        for i,(r,v) in enumerate(zip(original,others,strict=True)):
            seed,k=r['seed'],r['kind']
            assert v['seed']==seed==52000000+100*h+i//5 and k==v['kind']==KINDS[i%5]
            b,t,w=device(seed,k,catalog(h)[int(k=='foreign')])
            orig=r['data']
            base=calibrate(b,orig[:8])
            row=dict(kind=k,seed=seed,scores={},bills={},graphs={})
            def measure(g,d):
                out={}
                for n in (16,32):
                    z=count(g,d[:n],t)
                    assert _score(g,_fit(g,d[:n]),t)==z[:2]
                    out[str(n)]=z
                return out
            for a in ('trained','cycle','independent','uniform'):
                d=orig
                if a in plan['plans']:
                    d=orig[:8]+[(x,trace(t,x)) for x in plan['plans'][a]]+orig[16:]
                    blind=v['arms'][a]
                    assert measure(blind['graph'],d)==blind['scores']
                    row['scores'][a]=blind['scores']
                g,c=restart(base,d[:16],priors.get(a,priors['joint']),'constraint')
                name='batch_'+a
                row['scores'][name]=measure(g,d)
                row['graphs'][name]=g
                row['bills'][name]=c
            print(json.dumps(row,separators=(',',':')),file=f,flush=True)

def result(root):
    by={k:[] for k in KINDS}
    for h in range(8):
        for r,v in zip(read(root/f'cross{h}.jsonl',40),read(root/f'verified{h}.jsonl',40),strict=True):
            assert r['seed']==v['seed'] and r['kind']==v['kind']
            by[r['kind']].append({**{k:v['scores'][k] for k in ('prefix','live','constraint','fresh32','wide32')},**r['scores']})
    return {k:{ref:summary([dict(r,live=r[ref]) for r in rows]) for ref in ('live','constraint')} for k,rows in by.items()}
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    if len(sys.argv)>2:cross(Path(sys.argv[1]),int(sys.argv[2]))
    else:print(json.dumps(result(Path(sys.argv[1])),indent=1,allow_nan=False))
