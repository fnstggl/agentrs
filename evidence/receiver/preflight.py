"""Privileged observability checks, before any fixed or adaptive policy is run."""
from pathlib import Path
import resource
import sys
import numpy as np
from work.route import commit_once,digest,canonical
from rollup.practice import now,since
from lab.patch_flow import build,fit,evaluate,LINEAR,check
from lab.receiver_probe import direct,fork,openings,charges
from .host import KINDS,goals,answers,accepts,reference,port


def evidence(a,d):
    hit = changed = None
    for q in range(32):
        yes = [p for p in range(32) if accepts(a,p,q)]
        no = [p for p in range(32) if p not in yes]
        if hit is None and yes and no:
            hit = [direct(yes[0],q),direct(no[0],q)]
        wait = [p for p in no if accepts(d,p,q)]
        loses = [p for p in yes if not accepts(d,p,q)]
        if changed is None and wait and loses:
            changed = fork(wait[0],q,loses[0])
    check(hit is not None)
    return openings()+hit+[changed or fork(0,0,0)],changed is not None


def trial(g,k,q):
    target,flag = reference(g,k)
    if k in KINDS[3:]:
        x,split = evidence(*target[1:])
    else:
        x,split = openings()+[direct(0,0),direct(31,0),fork(0,0,0)],False
    ask = port(g,k)
    y = [ask(w) for w in x]
    truth = answers(g,k,q)
    rec = dict(x=x,y=y,split=split,bill=charges(x),truth=digest(canonical(truth)))
    for tag,model in [('installed',LINEAR),('reference',target)]:
        vm = build(model)
        raw = vm.dump()
        sign,loss = fit(raw,x,y)
        z = evaluate(raw,sign,x).tolist()
        pred = evaluate(raw,sign,q)
        hits = int((pred==truth).sum())
        rec[tag] = dict(sha=digest(raw.encode()),cells=len(vm.initial),nodes=len(vm.ops),size=len(raw),
                        flag=sign,loss=loss,paid=z,hits=hits,wrong=int((1-pred==truth).sum()),
                        answers=digest(canonical(pred.tolist())))
        if tag=='reference':
            check(z==y and sign==flag and hits==len(q) and hits+rec[tag]['wrong']==len(q))
    if k in KINDS[3:]:
        check(y[2]!=y[3] and x[2][1]==x[3][1] and len(set(rec['installed']['paid'][2:4]))==1)
    return rec


def run():
    files = ('receiver/plan.md','receiver/preflight.md','receiver/preflight.py','receiver/host.py',
             'lab/patch_flow.py','lab/receiver_probe.py','lab/graph.py','lab/integer_batch.py','bookflow/compile.py')
    raw = []
    for g in range(16):
        q = goals(g)
        group = {k:trial(g,k,q) for k in KINDS}
        a,b = group['latch'],group['recheck']
        check(a['x']==b['x'] and a['y'][:4]==b['y'][:4])
        check((a['y'][4]!=b['y'][4])==a['split']==b['split'])
        raw.append(group)
    return dict(files={p:digest(Path(p).read_bytes()) for p in files},rows=raw)


if __name__=='__main__':
    t = now()
    data = run()
    bill = dict(time=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if len(sys.argv)>1:
        commit_once(Path(sys.argv[1]),canonical([data,bill])+b'\n')
        print(digest(canonical(data)),bill)
    else:
        print(canonical(data).decode())
