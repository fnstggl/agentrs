"""Independent challenger fits on previously sealed paths, with atomic restart."""
from importlib import import_module
import json
import resource
import sys
from time import process_time,monotonic
from lab.graph import check
from work.route import canonical,commit_once,digest
from . import acquire,model,compile as graph
from .acquire import TMP,GROUPS,BUYERS,host,sha


def path(name,h,k,b):
    return TMP/f'{name}-{h}-{k}-{b}.json'


def fit(name,rows):
    solver=import_module('strata.'+name)
    measurements,head=graph.normalize(rows)
    start=process_time()
    spec,stats=solver.solve(measurements)
    spent=process_time()-start
    keep=model.fits(graph.OLD,measurements)
    code=None
    errors=None
    if spec is not None:
        if name=='exact':
            answers=model.predict([spec],[q for q,y in rows])[0].tolist()
            code=graph.build(spec)
        else:
            a=[q for q,y in rows]
            answers=solver.batch(spec,a).tolist()
            code=solver.build(spec)
        check([code.run(q)[-1] for q,_ in rows]==answers)
        errors=sum(int((x-y)**2) for x,(_,y) in zip(answers,measurements,strict=True))
        if name=='exact':
            check(errors==0)
    export=lambda vm: None if vm is None else digest(vm.dump().encode())
    return dict(head=head,paid=sha(rows),spec=spec,stats=stats,keep=keep,raw_hash=export(code),
                hash=export(graph.build(graph.OLD) if keep else code),errors=errors,cpu=spent)


def read(name,h,k,b,d):
    f=json.loads(path(name,h,k,b).read_bytes())
    check((f['group'],f['kind'],f['buyer'],f['arm'])==(h,k,b,name))
    check(f['seal']==sha(f['fits']['16']))
    for cap,v in f['fits'].items():
        r=d['fits'][cap]
        check((v['head'],v['paid'],v['keep'])==(r['head'],r['paid'],r['keep']))
    return f


def run(name,h):
    check(name in ('soft','exact') and h in GROUPS)
    for k in host.KINDS:
        for b in BUYERS:
            p=path(name,h,k,b)
            d=acquire.read(h,k,b)
            if not p.exists():
                tick,t=process_time(),monotonic()
                early=fit(name,d['paid'][:16])
                seal=sha(early)
                late=fit(name,d['paid'])
                record=dict(group=h,kind=k,buyer=b,arm=name,seal=seal,fits={'16':early,'32':late},
                   cpu=process_time()-tick,wall=monotonic()-t,peak=resource.getrusage(0).ru_maxrss)
                commit_once(p,canonical(record))
            r=read(name,h,k,b,d)
            print(h,k,b,round(r['cpu'],3),flush=True)


if __name__=='__main__':
    for i in sys.argv[2:]:
        run(sys.argv[1],int(i))
