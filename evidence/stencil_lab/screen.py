"""Honest cold-fit development pilot. No outcomes loaded for training."""
from .images import data,images,machine,KINDS
from .circuit import emit,bundles
from .search import solve,support,OLD,number
from pathlib import Path
import sys,subprocess,json
import numpy as np

def execute(specs,X,y,Q):
    raw={k:emit(g) for k,g in specs.items()}
    msg=json.dumps([raw,bundles(X),y.tolist(),bundles(Q)])
    return json.loads(subprocess.check_output([sys.executable,'-I','-S','-B',
        str(Path(__file__).with_name('child.py'))],input=msg.encode()))

def accuracy(p,y):
    d=p^number(y)
    return [128-(d&((1<<128)-1)).bit_count(),128-(d>>128).bit_count()]

def panel(seed,kind):
    spec=machine(seed,kind)
    X,y=data(images(seed),spec)
    records={}
    for n in (16,32):
        x,v=X[:16*n],y[:16*n]
        graph,meta=solve(x,v)
        records[n]=dict(graph=graph,meta=meta)
    Q,w=data([*images(seed,8,1),*images(seed,8,2)],spec)
    a,b,t=spec
    for n,z in records.items():
        x,v=X[:16*n],y[:16*n]
        graphs=dict(restart=z['graph'],initial=z['meta']['initial'],fixed=OLD,locked=records[16]['graph'],
                    oracle=spec,swap=(b,a,t))
        held=execute(graphs,x,v,Q)
        assert held['oracle']['mask']==number(w)
        z['held']=held
        c=support(x,v)
        linear=number(((Q-x.mean(0))@c+v.mean())>=.5)
        z['correct']={k:accuracy(r['mask'],w) for k,r in held.items()}|{'linear':accuracy(linear,w)}
    assert records[16]['held']['locked']['sha']==records[32]['held']['locked']['sha']
    return dict(seed=seed,kind=kind,spec=spec,truth=number(w),paid=number(y),records=records)

if __name__=='__main__':
    for seed in range(700,708):
        for k in KINDS:
            print(json.dumps(panel(seed,k),separators=(',',':')),flush=True)
