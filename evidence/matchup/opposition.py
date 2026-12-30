"""Collect the fixed-design transcript. Rival decisions precede held grading."""
import json
from pathlib import Path
import resource
import sys
from time import monotonic,process_time
from lab.graph import check
from work.route import canonical,commit_once,digest
from . import host,project,structure
from .question import buy,solve,sha
from .compile import build

TMP=Path(__file__).parent/'.cache'
GROUPS=range(100,132)


def encode(spec):
    return (project.build(spec) if isinstance(spec,dict) else build(spec)).dump()


def seal(graphs):
    return {k:digest(encode(spec).encode()) for k,spec in graphs.items()}


def compete(rows):
    g,m=solve(rows)
    tick=process_time()
    spec,info=project.solve(rows)
    g['project']=spec
    if info['nonzero']:
        w=[x/spec['base'] for x in spec['edges']]
        plan=structure.path([w]*3)
        g['compressed']=project.quantize(structure.dense(plan[-1]),spec['bias']/spec['base'])
        info['compress']=plan
    else:
        g['compressed']=spec
    m['project']=info
    m['project_cpu']=process_time()-tick
    return dict(graphs=g,records=m,exports=seal(g),rows=sha(rows))


def prepare(h,k):
    t,tick=monotonic(),process_time()
    opening,fixed,options,late=host.public(h)
    g,flip=host.draw(h)[k]
    def read(a,b):
        return host.answer(g,flip,a,b)
    rows,log=buy(opening,fixed,options,None,'design',read)
    early=compete(rows)
    check(len(rows)==16)
    rows.extend([x,y,read(x,y)] for x,y in late)
    later=compete(rows)
    check(len(rows)==32 and early['rows']==sha(rows[:16]))
    return dict(group=h,kind=k,paid=rows,session=log,cap={'16':early,'32':later},
                cpu=process_time()-tick,wall=monotonic()-t,peak=resource.getrusage(0).ru_maxrss)


def source(h,k):
    return TMP/f'rivals-{h}-{k}.json'


def read(h,k):
    r=json.loads(source(h,k).read_bytes())
    check((r['group'],r['kind'])==(h,k))
    for cap,v in r['cap'].items():
        check(v['rows']==sha(r['paid'][:int(cap)]))
        check(v['exports']==seal(v['graphs']))
    return r


def run(h):
    check(h in GROUPS)
    TMP.mkdir(exist_ok=True)
    for k in host.KINDS:
        p=source(h,k)
        if not p.exists():
            commit_once(p,canonical(prepare(h,k)))
        r=read(h,k)
        print(h,k,round(r['cpu'],2),flush=True)


if __name__=='__main__':
    for h in map(int,sys.argv[1:]):
        run(h)
