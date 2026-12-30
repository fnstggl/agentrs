"""Seal both conventional fits before any evaluation word is materialized."""
import json
from pathlib import Path
import resource
import sys
from time import process_time,monotonic
from lab.graph import check
from work.route import canonical,commit_once,digest
from . import host,buyer,model,pooled
from .buyer import BUYERS,sha
from .compile import build,normalize,OLD

GROUPS=range(8)
ROOT=Path(__file__).parent
TMP=ROOT/'.cache'


def fresh(rows):
    raw,flip=normalize(rows)
    t=process_time()
    specs,control=model.solve(raw)
    controls=process_time()-t
    t=process_time()
    candidate,info=pooled.solve(raw)
    search=process_time()-t
    specs['pooled']=candidate
    protected=model.fits(OLD,raw)
    wires={k:OLD if protected else g for k,g in specs.items()}
    wires['unprotected']=candidate
    vm={k:digest(build(g).dump().encode()) for k,g in wires.items()}
    return dict(paid=sha(rows),head=flip,raw=specs,graphs=wires,keep=protected,exports=vm,
                control=control,controls_cpu=controls,solver=info,solver_cpu=search)


def path(h,k,b):
    tick,t=process_time(),monotonic()
    spec,f=host.group(h)[k]
    a,p,late=host.public(h)
    codes=host.words(h,'coded',7,4)
    def ask(w):
        return host.read(spec,f,w)
    rows,session=buyer.buy(b,a,p,codes,ask)
    check(len(rows)==16)
    before=fresh(rows)
    seal=sha(before)
    rows.extend([w,ask(w)] for w in late)
    after=fresh(rows)
    check(len(rows)==32 and seal==sha(before))
    return dict(group=h,kind=k,buyer=b,paid=rows,session=session,seal=seal,
           fits={'16':before,'32':after},cpu=process_time()-tick,wall=monotonic()-t,
           peak=resource.getrusage(0).ru_maxrss)


def file(h,k,b):
    return TMP/f'path-{h}-{k}-{b}.json'


def read(h,k,b):
    r=json.loads(file(h,k,b).read_bytes())
    check((r['group'],r['kind'],r['buyer'])==(h,k,b))
    check(sha(r['fits']['16'])==r['seal'])
    check(all(v['paid']==sha(r['paid'][:int(n)]) for n,v in r['fits'].items()))
    for j,v in enumerate(r['session']['log'],8):
        check(sha(v['decision'])==v['seal'] and v['decision']['prefix']==sha(r['paid'][:j]))
        check(v['decision']['question']==r['paid'][j][0])
    return r


def run(h):
    check(h in GROUPS)
    TMP.mkdir(exist_ok=True)
    for k in host.KINDS:
        for b in BUYERS:
            p=file(h,k,b)
            if not p.exists():
                commit_once(p,canonical(path(h,k,b)))
            print(h,k,b,round(read(h,k,b)['cpu'],2),flush=True)


if __name__=='__main__':
    for i in sys.argv[1:]:
        run(int(i))
