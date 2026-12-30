"""Apply the second learner's induction rule to the same delayed evidence."""
import json
from random import Random
import resource
from time import process_time
import numpy as np
from lab.interlock import all_programs, simulate, scores, check, compile_vm
from lab.interlock_repair import choice, posterior, reference_design
from lab.induce_register import predictions
from .study import ROOT,TMP,stage,score
from .host import Device
from work.route import canonical, commit_once


def paths(r,d):
    full=r['original']
    rng=Random(r['tape']+39104)
    extra=rng.sample(sorted(set(range(128))-set(rng.sample(range(128),24))),8)
    neutral=[[63*((i>>s)&1) for s in range(7)]+[63*(j%2)] for j,i in enumerate(extra)]
    return dict(late=full,mutation=full[:24]+r['mutation'],old=full[:16]*2,
                suppress=full[:24],neutral=full[:24]+[[x,d.answer(x)] for x in neutral])


def test(r,prior):
    h,k,b=r['group'],r['kind'],r['side']
    d=Device(h,k,b)
    g=all_programs()
    design=simulate(g,reference_design())
    trees={}
    counts={}
    effort={}
    for name,stream in paths(r,d).items():
        ids=np.arange(len(g))
        used=design.size
        mat=simulate(g,[x for x,y in stream[:8]])
        used+=mat.size
        trace=[]
        for n in range(8,len(stream)+1):
            if n>8:
                mat=np.column_stack((mat,simulate(g[ids],[stream[n-1][0]])[:,0]))
                used+=len(ids)
            err,head=scores(mat,[y for x,y in stream[:n]])
            keep=err==0
            mat,ids=mat[keep],ids[keep]
            votes=predictions(design[ids],head[keep])
            winner=int(ids[choice(ids,votes,prior)[0]])
            trace.append([winner,len(ids)])
            if n==16:
                frozen=trees.setdefault('frozen',g[winner].tolist())
                check(frozen==g[winner].tolist())
        trees[name]=g[winner].tolist()
        counts[name]=trace
        effort[name]=used
    idx,n=posterior(r['original'],prior,design)
    trees['batch']=g[idx].tolist()
    effort['batch']=len(g)*(128+32)
    check(trees['late']==trees['batch'] and counts['late'][-1][1]==n)
    out=stage({key:compile_vm(t) for key,t in trees.items()},r['original'],d.test())
    return dict(group=h,kind=k,side=b,trees=trees,trace=counts,work=effort,
                outputs=out,score=score(out,list(map(d.answer,d.test()))))


if __name__=='__main__':
    priors={r['group']:np.array(r['mass']) for r in map(json.loads,(ROOT/'priors.jsonl').read_text().splitlines())}
    for r in map(json.loads,(ROOT/'late.jsonl').read_text().splitlines()):
        p=TMP/'post-{}-{}-{}.json'.format(r['group'],r['side'],r['kind'])
        if not p.exists():
            t,c=process_time(),resource.getrusage(-1).ru_utime
            row=test(r,priors[r['group']])
            row.update(cpu=process_time()-t,child=resource.getrusage(-1).ru_utime-c)
            commit_once(p,canonical(row))
        print(p.read_text(),flush=True)
