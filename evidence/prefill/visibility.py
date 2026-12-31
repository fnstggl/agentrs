"""Privileged visibility witnesses and a finite information bound."""
import math
from pathlib import Path
import resource
import sys
import numpy as np
from lab.prefill import probe,FLAT,build,results,check
from lab.infix import orientation,apply_head
from infix.screen import Meter
from rollup.practice import now,since
from work.route import commit_once,digest,canonical
from .host import reference,goals,answers,port,KINDS,OPENINGS


def count(n=21,r=7):
    readers = math.factorial(n)//math.factorial(n//r)**r
    writers = sum((-1)**j*math.comb(r,j)*(r-j)**n for j in range(r+1))
    check(writers>0 and readers%math.factorial(r)==0)
    functions = readers*writers//math.factorial(r)
    m = 0
    while 7**m<2*functions:
        m += 1
    return dict(readers=readers,writers=writers,functions=functions,minimum=m+2,
                ceiling32=7**30/(2*functions))


def design(record):
    mode,s,w,r = record
    if mode=='flat':
        j,k = 0,1
    else:
        j = r.index(w[0])
        k = next(i for i,a in enumerate(r) if a!=w[0])
    def question(t,*v):
        return probe([(0,z) for z in v],t)
    return [*OPENINGS,question(j,0),question(j,2),question(j,2,2),question(k,2),question(j,2,0)]


def case(g,k):
    model,reverse = reference(g,k)
    vm = build(model)
    raw = vm.dump()
    meter = Meter(port(g,k))
    for w in design(model):
        meter.buy(w)
    q = goals(g)
    a = results(raw,meter.x)
    old = results(build(FLAT).dump(),meter.x)
    flag,loss = orientation(a,meter.y)
    oldflag,baseline = orientation(old,meter.y)
    check(flag==reverse and loss[int(flag)]==0 and loss[int(not flag)]>0)
    check(meter.y==answers(g,k,meter.x))
    if k in KINDS[3:]:
        check(old[2]==old[3] and meter.y[2]!=meter.y[3] and min(baseline)>0)
        check((a[4]==a[3])==(k=='last') and (a[4]!=a[2]))
        check(a[6]==a[2 if k=='last' else 3])
        prefix = [w[:-1] for w in meter.x[2:4]]
        check(len(set(answers(g,k,prefix)))==1)
    z = np.array(answers(g,k,q))
    check(apply_head(results(raw,q),flag).tolist()==z.tolist())
    offset = (1+z)%7
    check(not np.any(offset==z))
    start = apply_head(results(build(FLAT).dump(),q),oldflag)
    return dict(tape=meter.data(),graph=digest(raw.encode()),size=len(raw),nodes=len(vm.ops),cells=len(vm.initial),
                wrong=int((z==offset).sum()),paid=loss,installed=baseline,head=oldflag,
                goals=digest(canonical(z.tolist())),hits=int((start==z).sum()))


def run(path):
    files = ('prefill/visibility.py','prefill/visibility.md','prefill/plan.md','prefill/host.py',
             'lab/prefill.py','lab/infix.py','infix/screen.py','infix/host.py','bookflow/compile.py',
             'lab/graph.py','lab/integer_batch.py')
    path.mkdir(parents=True,exist_ok=True)
    commit_once(path/'key',canonical({f:digest(Path(f).read_bytes()) for f in files}))
    for g in range(16):
        dest = path/f'{g}.json'
        if dest.exists():
            continue
        t = now()
        data = {k:case(g,k) for k in KINDS}
        x,y = (data[k]['tape'] for k in KINDS[-2:])
        check(x['x']==y['x'] and x['y'][:4]==y['y'][:4] and x['y'][5]==y['y'][5])
        check(x['y'][4]!=y['y'][4] and x['y'][6]!=y['y'][6])
        commit_once(dest,canonical([data,dict(elapsed=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)]))
        print(g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
    print(count())
