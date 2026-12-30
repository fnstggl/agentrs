"""Exploratory falsifier. Compare frequency learning with a simple membership list."""
from collections import Counter
import json,sys
from pathlib import Path
from .workflow_study import train,restart,KINDS
from .workflow import calibrate,Prior,ALL
from .worlds.workflow import catalog,device
from .stream_verify import _fit,_score
from .stream_crosscheck import count
from .context_report import read,summary

def run(root,h):
    header,*records=read(root/f'wf{h}.jsonl',41)
    p,z=train(h)
    assert z['counts']==header['counts']
    c=z['counts']
    known=[ALL[i] for i,n in enumerate(c) if n]
    membership=Prior([sum(c)/len(known) if n else 0. for n in c])
    with (root/f'list{h}.jsonl').open('x') as f:
        for r in records:
            seed,k,d=r['seed'],r['kind'],r['data']
            b,t,_=device(seed,k,catalog(h)[int(k=='foreign')])
            base=calibrate(b,d[:8])
            g,bill=restart(base,d[:16],membership,'fresh')
            scores={}
            for n in (16,32):
                val=count(g,d[:n],t)
                assert _score(g,_fit(g,d[:n]),t)==val[:2]
                scores[str(n)]=val
            print(json.dumps(dict(kind=k,seed=seed,known=len(known),graph=g,bill=bill,scores=scores),
                             separators=(',',':')),file=f,flush=True)

def result(root):
    samples={k:[] for k in KINDS}
    for h in range(8):
        for x,v in zip(read(root/f'list{h}.jsonl',40),read(root/f'verified{h}.jsonl',40),strict=True):
            assert (x['seed'],x['kind'])==(v['seed'],v['kind'])
            s=v['scores']
            samples[x['kind']].append({k:s[k] for k in ('live','independent','prefix','wide32','fresh32')}|{'membership':x['scores']})
    return {k:summary(a) for k,a in samples.items()}

if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    if len(sys.argv)>2:run(Path(sys.argv[1]),int(sys.argv[2]))
    else:print(json.dumps(result(Path(sys.argv[1])),indent=1,allow_nan=False))
