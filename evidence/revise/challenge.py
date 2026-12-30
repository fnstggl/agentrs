"""Falsify a transferred model by a legal intervention. Post-hoc diagnostic only."""
import json,sys,time
from pathlib import Path
import numpy as np
from .reuse import Archive, trust, score,host, freecold, alarm, write
from .program import leaves,rebind
from .transfer import ast

def guard(f):
    # A supplied consistency/complexity fallback for deterministic tasks.
    return f[2]==0 and f[10]>=f[9] and not (f[1]<f[0] and f[10]==0)

def eight(X,read,first,t,perm,active):
    A=Archive(t,perm)
    ids=[]
    y=[]
    probes=[]
    for h in range(8):
        if not active: j=int(first[h])
        elif not ids: j=0
        else:
            # All choices computed before the next reply. A known disagreement
            # with a one-bit challenger can force a revision even near consensus.
            j,p=A.choose(X,ids,y)
            probes.append([j,p])
        label=read(j)
        A.hear(X[j],label)
        ids.append(j)
        y.append(label)
    base=freecold.solve(X[ids],y)
    w,anon,F=A.result(X,ids,y,base)
    return ids,y,base,w,F,probes

def try_again(X,Y,ids,y,t,perm,base):
    a=Archive(t,perm)
    for i,z in zip(ids,y): a.hear(X[i],z)
    p,_,f=a.result(X,ids,y,base)
    return p if guard(f) else base

def study(raw,gate):
    for r in raw:
        k=r['target']
        seed=r['seed']
        X,Y,first=host.episode(k,seed,recipient='fresh')
        perm=host.permutation(seed)
        t=ast(r['donor'])
        ids,y,base,w,f,probes=eight(X,alarm(Y),first,t,perm,r['active'])
        rates=[float(q(f[None,:])[0]) for q in gate]
        wrong=rebind(t,np.roll(np.arange(10),1))
        alias=list(range(10))
        names=sorted(set(leaves(t)))
        if len(names)>1: alias[names[0]]=names[1]
        erased=rebind(t,alias)
        trees={'fresh':base,'accept':w,'learned':w if rates[0]>0 else base,
            'shuffled':w if rates[1]>0 else base,'guard':w if guard(f) else base,
            'both':w if rates[0]>0 and guard(f) else base,
            'wrong':try_again(X,Y,ids,y,wrong,perm,base),
            'erased':try_again(X,Y,ids,y,erased,perm,base),
            'restored':try_again(X,Y,ids,y,t,perm,base)}
        if trees['restored']!=trees['guard']: raise ValueError('not restored')
        late='accept' if guard(r['features']) else 'fresh'
        both='accept' if guard(r['features']) and r['estimates'][0]>0 else 'fresh'
        key={j:r[j] for j in ('seed','source','target','donor_cap','active')}
        yield dict(**key,ids=ids,y=y,features=f.tolist(),pred=rates,probes=probes,trees=trees,
             scores=score(X,Y,ids,y,trees),at16=late,both16=both,units=96)

if __name__=='__main__':
    s=time.process_time()
    path=Path(sys.argv[1])
    gate=trust()
    print('trust',time.process_time()-s,file=sys.stderr)
    for q in study(map(json.loads,open(path/'units.jsonl')),gate[:2]):
        print(json.dumps(q,separators=(',',':')))
    print('total CPU',time.process_time()-s,file=sys.stderr)
