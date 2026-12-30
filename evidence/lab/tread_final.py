"""Second paired comparison. No output from this module is available to the policy."""
from collections import defaultdict
from pathlib import Path
import json,sys
import numpy as np
from .tread_report import values,digest
from .tread_verify import tally,end
from .worlds.tread import device,read
from .graph import check


def readpairs(folder):
    for h in range(84201,84209):
        path=Path(folder)/f'h{h}.jsonl'
        lines=path.read_text().splitlines()
        grades=path.with_suffix('.grade').read_text().splitlines()
        check(len(lines)==33 and len(grades)==32)
        bill=json.loads(lines[0])
        for i,(line,raw) in enumerate(zip(lines[1:],grades,strict=True)):
            job=json.loads(line)
            g=json.loads(raw)
            check(g['job_digest']==digest(job))
            pl=job['payload']
            check((pl['history'],pl['job'],pl['kind'],job['buy'])==
                  (h,i//8,['keep','relabel','two','three'][(i//2)%4],True))
            check(all(('branches' in r['forecasts'])==(i%2==0) for r in job['trace']))
            if i%2==0:
                first=(job,g)
            else:
                check(job['meta']['root']==first[0]['meta']['root'])
                check(pl['rows'][:8]==first[0]['payload']['rows'][:8])
                check(pl['exam']==first[0]['payload']['exam'])
                yield bill,first,(job,g)


def cross(one,two):
    # Diagnostic on a common transcript. All early observations (even
    # those responsible for choosing the graph) come from the second path.
    g=one['graphs']['learned']
    target=device(one['history'],one['job'],one['kind'])
    labels=[int(b>a) for a,b in tally(g,two['rows'])]
    return sum(labels[end(g,w)]==read(target,w) for w in one['exam'])/len(one['exam'])


def report(folder):
    groups=defaultdict(list)
    cost=defaultdict(float)
    for bill,(one,g),(two,z) in readpairs(folder):
        a=one['payload']
        b=two['payload']
        if a['kind']=='keep' and a['job']==0:
            for key in ('moves','resets','cpu_ns','grammar_proposals','kept_array_bytes'):
                cost['practice_'+key]+=bill[key]
        for name,row in [('plan',one),('old',two)]:
            for key,n in row['meta']['timing'].items():
                cost[name+'_'+key+'_ns']+=n
        cost['grade_pair_wall_ns']+=g['elapsed_ns']+z['elapsed_ns']
        for k,v,u in zip([16,32],values(one,g),values(two,z),strict=True):
            r=dict(v)
            for name,val in u.items():
                r['old_'+name]=val
            r['saved']=u['floor_learned']-v['floor_learned']
            r['gain']=v['learned']-u['learned']
            r['substituted']=int(a['graphs']['learned']!=b['graphs']['learned'])
            r['same_trips']=len({tuple(w) for w,_ in a['rows'][8:16]}&
                                {tuple(w) for w,_ in b['rows'][8:16]})
            for e in ('anchor','batch','solo','cut','strong','parent','repeat'):
                r['vs_'+e]=v['learned']-v[e]
            if k==32:
                check(cross(a,a)==v['learned'] and cross(b,b)==u['learned'])
                change=dict(a,rows=a['rows'][:16]+b['rows'][16:])
                r['shared_tail_delta']=cross(a,change)-u['learned']
                r['same_fit_old_delta']=cross(a,b)-u['learned']
                r['same_fit_plan_delta']=v['learned']-cross(b,a)
            groups[a['kind']+str(k)].append(r)
    idx=np.random.default_rng(748).integers(0,8,(20000,8))
    def summary(rows):
        check(len(rows)==32)
        def agg(key):
            x=np.array([y[key] for y in rows]).reshape(8,4).mean(1)
            avg=float(x.mean())
            if key in ('learned','old_learned','gain','saved') or key.startswith('vs_') or key.endswith('_delta'):
                lo,hi=np.quantile(x[idx].mean(1),[.025,.975])
                return [avg,float(lo),float(hi)]
            return avg
        return {k:agg(k) for k in sorted(rows[0])}
    return dict(groups={k:summary(v) for k,v in groups.items()},cost=cost)


if __name__=='__main__':
    print(json.dumps(report(sys.argv[1]),sort_keys=True,indent=2))
