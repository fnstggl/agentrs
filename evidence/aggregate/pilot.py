"""Commit from public prefixes. Judge only reloaded artifacts after acquisition."""
from pathlib import Path
import json,resource,time
import numpy as np
from lab.indicator import assemble,fixed,raw_flags,refit,infer
from lab.mixture import check,project,SPEC,round_count,moments,feature_ids,design
from work.route import canonical,digest,commit_once
from .plant import systems,answers,goals
from .sparse import solve


def commit(rows,extra):
    graphs={'raw':raw_flags(),'installed':raw_flags()[:8]}
    stats={}
    order,post=project(rows)
    for n in (8,16):
        graphs['project'+str(n)]=tuple(SPEC[i] for i in order[:n])
    for label,budget in [('hard',1)]+([('expanded',10)] if extra else []):
        (mode,bindings,flip),cost=solve(rows,budget)
        check(flip==post.flip)
        graphs[label]=fixed(mode,bindings)
        stats[label]=cost
    return {label:(terms,assemble(terms).dump()) for label,terms in graphs.items()},stats,post


def mark(y,guess):
    return dict(hits=int((y==guess).sum()),absolute=int(abs(y-guess).sum()),
                predictions=''.join(map(str,guess)))


def grade(terms,raw,rows,targets,y):
    head=refit(raw,len(terms),rows)
    guess=infer(raw,head,targets)
    features=design(targets)[:,feature_ids(terms)]
    computed=round_count(features@head[0])
    check(np.array_equal(guess,8-computed if head[1] else computed))
    observed=np.asarray([v for w,v in rows])
    fitted=infer(raw,head,[w for w,v in rows])
    return dict(mark(y,guess),measured=int((observed==fitted).sum()),head=head[0].tolist(),
                flip=head[1])


def score(tape,group,kind,extra):
    rows=[(tuple(w),v) for w,v in tape['rows']]
    check(len(rows)==32)
    body=dict(paid=digest(canonical(rows)))
    start=time.process_time()
    frozen=commit(tuple(rows[:16]),extra)
    cost16=time.process_time()-start
    start=time.process_time()
    fresh=commit(tuple(rows),extra)
    cost32=time.process_time()-start
    start=time.process_time()
    # No grade can reach a commitment.
    system=systems(group)[kind]
    target=goals(group)
    y=np.array([answers(system,w) for w in target])
    check(all(answers(system,w)==v for w,v in rows))
    context=moments(target)
    for t,(graphs,cost,post) in [(16,frozen),(32,fresh)]:
        estimated=round_count(post.mean(context))
        unconstrained=mark(y,8-estimated if post.flip else estimated)
        scores={}
        for label,(terms,raw) in graphs.items():
            marks={str(n):grade(terms,raw,rows[:n],target,y) for n in (16,32) if n>=t}
            scores[label]=dict(terms=terms,raw=digest(raw.encode()),size=len(raw.encode()),score=marks)
        body[str(t)]=dict(cost=cost,belief=post.p.tolist(),unconstrained=unconstrained,graphs=scores)
    return body,dict(fit16=cost16,fit32=cost32,judge=time.process_time()-start,
                     peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def trial(src,out,buyers,groups):
    out.mkdir(exist_ok=True,parents=True)
    files=['aggregate/'+p+'.py' for p in ['sparse','pilot','plant','live']]+[
            'lab/indicator.py','lab/mixture.py','lab/graph.py','lab/integer_batch.py',
            'bookflow/compile.py','aggregate/sparse.cpp','aggregate/plan.md','aggregate/screen.md']
    commit_once(out/'set.key',canonical({p:digest(Path(p).read_bytes()) for p in files}))
    for mode in buyers:
        for group in groups:
            for k in systems(group):
                f=f'{group}-{k}-{mode}.json'
                if not (out/f).exists():
                    tape=json.loads((src/f).read_bytes())[0]
                    start=time.monotonic()
                    value,cost=score(tape,group,k,mode=='integrated')
                    cost.update(wall=time.monotonic()-start)
                    commit_once(out/f,canonical([value,cost]))
            print(mode,group,flush=True)


if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument('src',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('buyers',nargs='+')
    p.add_argument('--groups',nargs='+',type=int,default=list(range(16)))
    v=p.parse_args()
    trial(v.src,v.out,v.buyers,v.groups)
