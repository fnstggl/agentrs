"""Collect registered routing paths. Decisions here never receive testing data."""
import json
from pathlib import Path
import resource
import sys
from time import process_time,monotonic
from lab.graph import check
from work.route import canonical,commit_once,digest
from . import host,local,inverse,buyer
from .buyer import BUYERS,sha
from .compile import build

ROOT=Path(__file__).parent
TMP=ROOT/'.cache'
GROUPS=range(8)


def fresh(rows):
    obs,head=buyer.normalize(rows)
    tick=process_time()
    graphs,meter=local.solve(obs)
    local_time=process_time()-tick
    tick=process_time()
    bank,stats=inverse.bank(obs)
    counts=stats['weights']
    elected,rank=inverse.choose(bank,counts)
    spent=process_time()-tick
    keep=buyer.fits(local.ORIGINAL,obs)
    unconstrained=dict(graphs,structural=elected)
    if keep:
        graphs={k:local.ORIGINAL for k in unconstrained}
    else:
        graphs=unconstrained.copy()
    graphs['unprotected']=elected
    if elected is not None:
        check(buyer.fits(elected,obs))
    exports={k:digest(build(v).dump().encode()) if v is not None else None for k,v in graphs.items()}
    return dict(paid=sha(rows),head=head,keep=keep,graphs=graphs,raw=unconstrained,
                exports=exports,controls=meter,local_cpu=local_time,structural=stats,rank=rank,
                search_cpu=spent),bank,counts


def condition(bank,mass,data):
    """Exact filtering over observable classes. All unobserved states reset."""
    tick=process_time()
    if bank:
        answers=inverse.predict(bank,[r[:2] for r in data])
        good=(answers==[r[-1] for r in data]).all((1,2))
        bank=[g for g,t in zip(bank,good) if t]
        mass=[v for v,t in zip(mass,good) if t]
    selected,stats=inverse.choose(bank,mass)
    return dict(size=len(bank),set=sha(bank),weights=sha(mass),selected=selected,rank=stats,
                cpu=process_time()-tick)


def path(h,k,b):
    start,tick=process_time(),monotonic()
    graph,flip=host.draw(h)[k]
    opening,options,repeat,later=host.public(h)
    def read(x,y):
        return host.answer(graph,flip,[x,y])
    rows,session,early,prior=buyer.buy(b,opening,options,repeat,read)
    check(len(rows)==16)
    before,bank,counts=fresh(rows)
    lock=sha(before)
    if early and session['initial']['complete'] and before['structural']['complete']:
        check(early==bank and prior==counts)
    rows.extend([x,y,read(x,y)] for x,y in later)
    obs,_=buyer.normalize(rows)
    revision=condition(bank,counts,obs[16:])
    after,new,weights=fresh(rows)
    if before['structural']['complete'] and after['structural']['complete']:
        check(revision['set']==sha(new) and revision['weights']==sha(weights))
        check(revision['selected']==after['raw']['structural'])
    check(sha(before)==lock and len(rows)==32)
    return dict(group=h,kind=k,buyer=b,paid=rows,session=session,lock=lock,
             cap={'16':before,'32':after},revision=revision,
             cpu=process_time()-start,wall=monotonic()-tick,peak=resource.getrusage(0).ru_maxrss)


def file(h,k,b):
    return TMP/f'probe-{h}-{k}-{b}.json'


def read(h,k,b):
    r=json.loads(file(h,k,b).read_bytes())
    check((r['group'],r['kind'],r['buyer'])==(h,k,b))
    check(sha(r['cap']['16'])==r['lock'])
    check(all(v['paid']==sha(r['paid'][:int(n)]) for n,v in r['cap'].items()))
    return r


def run(h):
    check(h in GROUPS)
    TMP.mkdir(exist_ok=True)
    for k in host.KINDS:
        for b in BUYERS:
            p=file(h,k,b)
            if not p.exists():
                commit_once(p,canonical(path(h,k,b)))
            row=read(h,k,b)
            print(h,k,b,round(row['cpu'],2),flush=True)


if __name__=='__main__':
    for h in sys.argv[1:]:
        run(int(h))
