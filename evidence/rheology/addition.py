"""Additional competitive binary-partition search on every unchanged study transcript."""
from time import process_time,monotonic
import json
import resource
import sys
from lab.graph import check
from lab.path_memory import compile_graph
from work.route import commit_once,canonical,digest
from .pilot import TMP,deploy,BUYERS
from .host import system,goals,GROUPS,KINDS
from . import inverse,binary
from .challenge import child,archive


def solve(r):
    h,k,b=r['group'],r['kind'],r['policy']
    t,w,c=process_time(),monotonic(),child()
    rows=r['paid']
    stats,specs,graphs,caps={},{},{},{}
    for n in (16,32):
        s=str(n)
        tick=process_time()
        spec,info=inverse.fit(rows[:n],search=binary.snap_search)
        stats[s]=dict(info,cpu=process_time()-tick)
        specs[s]=spec
        graphs[s]=compile_graph(spec)
        check(info['words']+r['trace'][n-3]['cost']<=10000000)
        run,alias={},{}
        original=r['caps'][s]
        for tag,raw in graphs.items():
            other='integer' if tag=='16' else 'integer32'
            if raw==compile_graph(r['specs'][other]):
                alias[tag]=other
            else:
                run[tag]=raw
        cap=deploy(run,rows[:n],goals(h),system(h,k)) if run else dict(
            outputs={},gold=original['gold'],score={},mae={})
        check(cap['gold']==original['gold'])
        for tag,other in alias.items():
            for field in ('outputs','score','mae'):
                cap[field][tag]=original[field][other]
            check(cap['outputs'][tag][0]==digest(graphs[tag].encode()))
        caps[s]=dict(cap,aliases=alias)
    check(caps['16']['outputs']['16'][0]==caps['32']['outputs']['16'][0])
    return dict(group=h,kind=k,policy=b,paid=digest(canonical(rows)),specs=specs,
            stats=stats,caps=caps,cpu=process_time()-t,wall=monotonic()-w,child=child()-c,
            peak=resource.getrusage(0).ru_maxrss)


def run(partial=False):
    out=[]
    for b in ('live',*BUYERS):
        for h in GROUPS:
            for k in KINDS:
                p=TMP/f'study-{h}-{k}-{b}.json'
                if partial and not p.exists():
                    continue
                r=json.loads(p.read_bytes())
                f=TMP/f'addition-{h}-{k}-{b}.json'
                if not f.exists():
                    commit_once(f,canonical(solve(r)))
                a=json.loads(f.read_bytes())
                check([h,k,b]==[a[x] for x in ('group','kind','policy')])
                check(a['paid']==digest(canonical(r['paid'])))
                out.append(a)
    if len(out)==128:
        archive('addition',out)
    print(len(out),flush=True)


if __name__=='__main__':
    run(sys.argv[1:]==['partial'])
