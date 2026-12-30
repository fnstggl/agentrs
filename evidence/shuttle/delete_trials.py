"""Retrospective uniqueness certificate from the 32 purchased trials."""
import json,sys,time
from pathlib import Path
from collections import Counter
from lab.graph import check
from work.route import canonical,commit_once,digest
from .acquire import restore
from .shuttle_sat import solve
from .factor import solve as join
from .conventional import agrees


def certificate(rows):
    costs=Counter()
    ledger={}
    def identify(keep):
        k=tuple(keep)
        if k in ledger:
            return ledger[k]['unique']
        obs=[rows[i] for i in k]
        models,stat=solve(obs,count=2)
        yes=stat['unique']
        check(yes or len(models)==2)
        check(all(agrees(s,obs) for s in models))
        for name in ['conflicts','decisions','propagations','calls']:
            costs[name]+=stat[name]
        ledger[k]=dict(unique=yes,models=models)
        return yes
    check(identify(range(32)))
    best=ledger[tuple(range(32))]['models'][0]
    lo,hi=2,32
    check(not identify(range(lo)))
    while hi-lo>1:
        mid=(hi+lo)//2
        if identify(range(mid)):
            hi=mid
        else:
            lo=mid
    orders=[]
    for order in [range(2,32),range(31,1,-1)]:
        keep=list(range(32))
        for j in order:
            sub=[i for i in keep if i!=j]
            if identify(sub):
                keep=sub
        remaining=[rows[i] for i in keep]
        support,stats=join(remaining,count=2)
        check(not stats['complete'] or support==[best])
        # Show that every retained non-opening trial actually excludes
        # a named rival even on the final set.
        rivals=[]
        for i in keep[2:]:
            subset=[j for j in keep if j!=i]
            identify(subset)
            other=next(s for s in ledger[tuple(subset)]['models'] if s!=best)
            check(not agrees(other,[rows[i]]))
            rivals.append(other)
        orders.append(dict(keep=keep,independent=stats,rivals=rivals))
    checks=[[k,v] for k,v in ledger.items()]
    return dict(first=hi,target=best,orders=orders,sat=costs,tests=len(checks),
                data=digest(canonical(rows)),checks=digest(canonical(checks)))


def run(src,out,groups):
    out.mkdir(exist_ok=True,parents=True)
    for g in groups:
        for k in ('plain','memory','load'):
            f=out/f'{g}-{k}.json'
            if not f.exists():
                path=src/f'{g}-{k}-dispute-sat.json'
                rows=restore(json.loads(path.read_bytes())[0]['rows'])
                t=time.process_time()
                result=certificate(rows)
                commit_once(f,canonical([result,time.process_time()-t]))
                print(g,k,result['first'],[len(r['keep']) for r in result['orders']],flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),map(int,sys.argv[3:]) if len(sys.argv)>3 else range(8))
