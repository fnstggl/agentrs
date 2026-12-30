"""Frozen predicate transfer. No labels, binding metadata beyond public interface
mapping, or search histories from another episode are passed to adaptation."""
from itertools import permutations
from pathlib import Path
import json,time,sys
import numpy as np
from . import host,freecold
from .experiment import terminal
from .program import value,leaves,compile_graph,rebind
from .verify import novel_masks,execute
from lab.graph import Program

def ast(raw):
    return raw if type(raw) is int else (raw[0],*(ast(k) for k in raw[1:]))

def adapt(tree,X,y,interface=None):
    # Fit only to the recipient observations. If an interface map is public
    # favor preserving port names. Otherwise search all injections without it.
    cols=sorted(set(leaves(tree)))
    d=X.shape[1]
    if len(cols)>4: raise ValueError('fragment too large')
    bindings=np.array(list(permutations(range(d),len(cols))),dtype=int)
    dense=rebind(tree,{a:j for j,a in enumerate(cols)})
    v=value(dense,X[:,bindings].reshape(-1,len(cols))).reshape(len(X),-1)
    misses=(v!=y[:,None]).sum(0)
    errors=np.minimum(misses,len(y)-misses)
    changes=0 if interface is None else (np.asarray(interface)[bindings]!=cols).sum(1)
    i=int(np.argmin(errors*(d+1)+changes))
    return rebind(dense,tuple(map(int,bindings[i]))),int(errors[i]),len(bindings)

def transfer(source,other,seed,kind,n):
    X,Y,first=host.episode(kind,seed,recipient='fresh')
    rng=np.random.default_rng(65021+seed)
    order=first+rng.permutation(np.setdiff1d(np.arange(len(X)),first)).tolist()[:24]
    ix=order[:n]
    y=Y[ix].copy()
    interface=host.permutation(seed)
    fresh=freecold.solve(X[ix],y)
    def fit(t,iface=interface):
        T,err,steps=adapt(t,X[ix],y,iface)
        # Fall back on contradiction instead of accepting a false analogy.
        return (fresh if err else T),err,steps
    wrong=rebind(source,np.roll(np.arange(10),1))
    fits={'without':(fresh,0,0),'intact':fit(source),'restored':fit(ast(json.loads(json.dumps(source)))),
          'anonymous':fit(source,None),'wrong_ports':fit(wrong),'misleading':fit(other)}
    # Delete one whole input dependence rather than damage the result wire.
    cols=sorted(set(leaves(source)))
    deleted=source
    if len(cols)>1:
        alias=list(range(10))
        alias[cols[0]]=cols[1]
        deleted=rebind(source,alias)
    fits['deleted']=fit(deleted)
    if fits['restored']!=fits['intact']: raise ValueError("restoration")
    mask=np.ones(len(X),bool)
    mask[order]=False
    words=tuple(map(tuple,X.astype(int).tolist()))
    novel=novel_masks(Y,order)[n]&mask
    out={}
    for a,(t,err,steps) in fits.items():
        raw=compile_graph(t,10)
        # Check the original graph interpreter in addition to the vector reader.
        check=Program.load(raw)
        z=execute(raw,words)
        if not all(check.run(words[h])[-1]==z[h] for h in ix):
            raise ValueError('execution')
        votes=np.bincount(z[ix],weights=2.*y-1,minlength=2)
        pred=(votes[z]>0)
        if not np.array_equal(pred,terminal(X,t,ix,y)):raise ValueError('head')
        good=(pred==Y)
        out[a]=dict(tree=t,errors=err,attempts=steps,right=int(good[mask].sum()),
                    novel=int(good[novel].sum()),novel_total=int(novel.sum()))
    return dict(n=n,ids=ix,y=y.tolist(),kind=kind,seed=seed,units=n*12,scores=out)

def study(src):
    donors={(r['kind'],r['seed']):r for r in map(json.loads,open(Path(src)/'units.jsonl'))
          if r['domain']=='event' and r['policy']=='entropy'}
    for n in (16,32):
        key='live' if n==16 else 'revise_32'
        for seed in range(200,216):
            for i,kind in enumerate(host.GROUPS['structural']):
                a,b=[ast(donors[k,seed]['trees'][key]) for k in [kind,host.GROUPS['structural'][1-i]]]
                for m in (16,32):
                    line=transfer(a,b,seed,kind,m)
                    line.update(donor_cap=n,donor=a,mismatch=b)
                    yield line
if __name__=='__main__':
    t=time.process_time()
    for row in study(sys.argv[1]):
        print(json.dumps(row,separators=(',',':')))
    print('transfer CPU seconds',time.process_time()-t,file=sys.stderr)
