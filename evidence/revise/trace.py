"""Replay the deployment using the incremental posterior. Labels unlock one at a time."""
import json
import numpy as np
from . import tags, weave, traffic, tagreport, pool
from .verify import require
from .program import value
from .witness import tuple_tree
from lab.graph import Program

def path(v,first,reader):
    w=weave.prior()[0]
    ids=list(first)
    y=[reader(i) for i in ids]
    h=weave.Posterior(v.space,v.rev[ids],y)
    for n in range(8,33):
        t=h.emit(w)
        if t is None:
            t=pool.solve(v.all,ids,y)
        entry=dict(n=n,rows=len(h.raw),leaves=sorted(set(tags.leaves(t))),tree=t)
        if n==32:
            yield entry
            break
        j,p=h.choose(set(v.rev[ids]),w)
        i=int(v.rep[j])
        prediction=int(value(t,v.all[i:i+1])[0])
        # Emit and predict before receipt. No later label or score accessed here.
        actual=reader(i)
        ids.append(i)
        y.append(actual)
        h.hear(j,actual)
        entry.update(next_id=i,prob=round(p,9),guess=prediction,observation=actual,
                     after=len(h.raw),ruled_out=prediction!=actual)
        yield entry

def replay(r,v,raw):
    _,Y,first=traffic.episode(r['kind'],r['seed'])
    seen=[]
    def read(i):
        require(i==r['ids'][len(seen)] and i not in seen,'replay order')
        seen.append(i)
        return int(Y[i])
    seq=list(path(v,first,read))
    require(len(seen)==32 and len(seq)==25,'incomplete')
    for j,e in enumerate(seq[:-1]):
        require([e['next_id'],e['prob'],e['rows']]==r['log'][j],'probes')
    for n,j,key in [(16,8,'weave'),(32,24,'weave_32')]:
        t=seq[j]['tree']
        require(t==tuple_tree(r['trees'][key]),'pooled vs sequential')
        vm=Program.load(tags.compile_tree(t))
        out=np.array([vm.run(raw[i].tolist())[-1] for i in v.rep])
        require(np.array_equal(out,value(t,v.space.X)^int(tags.pos(t)[1])),'VM parity')
    return seq

if __name__=='__main__':
    raw=traffic.episode('unchanged',0)[0]
    v=tags.View(raw)
    for r in tagreport.read('v2'):
        out=replay(r,v,raw)
        print(json.dumps(dict(kind=r['kind'],seed=r['seed'],steps=out),separators=(',',':')))
