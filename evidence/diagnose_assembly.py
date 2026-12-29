"""Decompose composition errors, including privileged controls only for diagnosis."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from compose_study import memory, make, switched, law, C,A,r,host,paired


class Exact:
    def __init__(self,f):
        self.f=f

    def apply(self,a,b):
        return torch.from_numpy(self.f(a.numpy(),b.numpy())).float()


def actual(seed,roles,case):
    i,j,k,l=roles
    if case!='compose':
        id=int(case=='switch')
        return (id,(id,(id,i,j),k),l)
    gen=np.random.default_rng(seed)
    gen.uniform(-1,1,(152,5))
    assert tuple(gen.choice(5,4,replace=False))==roles
    a=int(gen.random()<.5)
    return (a,(1-a,i,j),(a,k,l))


def block(i):
    t=time.process_time()
    origin=json.loads(Path(__file__).with_name(f'mixed_{i}.json').read_text())
    seed=origin['seed']
    rng=np.random.default_rng(seed+400)
    f=law(rng,[0,2,3][i%3])
    g=switched(rng,(i//3)%2==0)
    old=memory(seed,f)[0]
    op=memory(seed+100,g)[0]
    learned=(old,op)
    privileged=(Exact(f),Exact(g))
    rows=[]
    for row in origin['rows']:
        case=row['case']
        x,y,roles=make(row['seed'],f,g,case)
        def run(ops,policy):
            h=host(x,y)
            art,tr,_=r.E.research_episode(ops,h,24,None,policy=policy)
            return art,tr,h
        p,tr,h=run(learned,C.Search())
        ix=tuple(z['row'] for z in tr)
        q,_,_=run(privileged,C.Search(forced=ix))
        truth=actual(row['seed'],roles,case)
        def score(ops,tree):
            program=C.Program(tree,ops,.03)
            pred=r.E.deploy(program,h,None,None,x[56:])
            return float((pred-y[56:]).square().mean())
        pred=score(learned,p.tree)
        assert abs(pred-row['curves']['new'][-1])<1e-6
        rows.append(dict(seed=row['seed'],case=case,chosen=pred,correct=p.tree==truth,exact_correct=q.tree==truth,
                         expected=truth,known_graph=score(learned,truth),known_functions=score(privileged,q.tree),
                         fixed_graph=score(privileged,p.tree),both=score(privileged,truth)))
    return dict(seed=seed,rows=rows,cpu=time.process_time()-t)


def summarize(records):
    out={'cpu':sum(b['cpu'] for b in records)}
    for case in ('old','switch','compose'):
        groups=[[r for r in b['rows'] if r['case']==case] for b in records]
        out[case]={k:paired(np.array([np.mean([r[k] for r in g]) for g in groups])) for k in
                   ('chosen','correct','exact_correct','known_graph','known_functions','fixed_graph','both')}
    return out


if __name__=='__main__':
    blocks=[]
    for i in range(12):
        blocks.append(block(i))
        print(i,blocks[-1]['cpu'],flush=True)
    print(json.dumps(summarize(blocks),indent=2))
    with open('diagnosis.json','x') as fp:
        json.dump(dict(results=summarize(blocks),blocks=blocks),fp,separators=(',',':'),allow_nan=False)
