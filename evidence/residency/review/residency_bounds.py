"""Small exact posterior computations on archive prefixes. Evaluation only."""
import argparse
from collections import Counter
from pathlib import Path
import itertools
import math
import numpy as np
if __package__:
    from . import residency_math as m
else:
    import residency_math as m

check=m.check


def inequalities(mode,x,y):
    tests,failures=m.candidate_examples(mode,x,y)
    if failures:
        return None
    constraints={}
    for index in range(len(x)):
        left=[(np.zeros(20,int),16)]
        right=[(np.zeros(20,int),18)]
        for order,hit,group in tests:
            if order==index:
                v=np.bincount(group,minlength=21)[:20]
                (left if hit else right).append((v,0 if hit else -1))
        for (u,t),(v,s) in itertools.product(left,right):
            coeff=tuple(map(int,u-v))
            constraints[coeff]=min(constraints.get(coeff,100),s-t)
    return np.array(list(constraints),dtype=np.int16),np.array(list(constraints.values()),dtype=np.int16)


def feasible(mode,x,y,limit=4000,leaf_cap=8192):
    system=inequalities(mode,x,y)
    stats=Counter()
    if system is None:
        return True,[],stats
    coeff,bound=system
    plus=np.maximum(coeff,0)
    minus=np.maximum(-coeff,0)
    stats['rows']=len(coeff)
    positive=np.nonzero((coeff>0).T)
    negative=np.nonzero((coeff<0).T)
    out=[]

    def visit(lo,hi):
        if stats['nodes']>=limit:
            return False
        stats['nodes']+=1
        while True:
            stats['rounds']+=1
            margin=bound-plus@lo+minus@hi
            if (margin<0).any():
                stats['fail']+=1
                return True
            a=lo.copy()
            b=hi.copy()
            for (ids,rows),f in ((positive,1),(negative,-1)):
                delta=margin[rows]//(f*coeff[rows,ids])
                if f>0:
                    np.minimum.at(b,ids,lo[ids]+delta)
                else:
                    np.maximum.at(a,ids,hi[ids]-delta)
            if (a>b).any():
                stats['fail']+=1
                return True
            if (a==lo).all() and (b==hi).all():
                break
            lo,hi=a,b
        span=hi-lo
        useful=((plus+minus)@span)>margin
        if not useful.any():
            grids=[range(i,j+1) for i,j in zip(lo.tolist(),hi.tolist())]
            size=math.prod(map(len,grids))
            remaining=leaf_cap-len(out)
            out.extend(itertools.islice(itertools.product(*grids),remaining))
            return size<=remaining
        votes=(plus[useful]+minus[useful]).sum(0)
        j=max(np.flatnonzero(span),key=lambda i:votes[i]/(span[i]+1))
        for value in range(int(lo[j]),int(hi[j])+1):
            a=lo.copy()
            b=hi.copy()
            a[j]=b[j]=value
            if not visit(a,b):
                return False
        return True

    done=visit(np.full(20,4,dtype=np.int16),np.full(20,8,dtype=np.int16))
    return done,out,stats


def summarize(t,n,node_limit,leaves):
    g=t['g']
    spec,h=m.device(g,t['k'])
    x=t['x'][:n]
    y=(np.array(t['y'][:n])^h).tolist()
    truth=tuple(spec[1])
    all_modes={}
    for mode in (2,3):
        done,solutions,stats=feasible(mode,x,y,node_limit,leaves)
        weights=[]
        for j in range(0,len(solutions),512):
            lo,hi=m.intervals(mode,solutions[j:j+512],x,y)
            check(np.all(lo<=hi),'invalid completion')
            weights.extend(np.prod(1+hi-lo,axis=1,dtype=np.int64).tolist())
        check(len(set(solutions))==len(weights),'unique enumeration')
        r=dict(complete=done,number=len(weights),total=sum(weights),peak=max(weights,default=0),work=stats)
        if mode==spec[0]:
            lo,hi=m.intervals(mode,[truth],x,y)
            amount=int(np.prod(hi-lo+1,dtype=np.int64))
            check(not done or truth in solutions,'missing source')
            r.update(actual=amount,above=sum(v>amount for v in weights),tied=sum(v==amount for v in weights))
            if done:
                r.update(actual_share=amount/sum(weights),peak_share=max(weights)/sum(weights))
                if len(weights)<=128:
                    aliases=0
                    for candidate in solutions:
                        aliases+=int(m.separate(truth,candidate) is None)
                    r['actual_aliases']=aliases
                    if len(weights)<=20:
                        # Median loss in integer thirds for an unconstrained oracle at each future tick.
                        futures=np.array([m.forecast([mode,list(w)],m.goals(g)) for w in solutions])
                        cumulative=0
                        for b in range(3):
                            votes=sum(v*(f<=b).astype(object) for v,f in zip(weights,futures))
                            cumulative+=int(np.minimum(votes,sum(weights)-votes).sum())
                        r.update(expected_error_numerator=cumulative,
                                 oracle_q=1.-cumulative/(3*8192*sum(weights)))
                        r['witnesses']=[dict(changes=[[j,u] for j,u in enumerate(w) if u!=truth[j]],
                                            mass=v,separator=m.separate(truth,w))
                                        for w,v in zip(solutions,weights) if w!=truth]
        if done:
            r.update(seal=m.digest(sorted(zip(solutions,weights))))
        all_modes[str(mode)]=r
    return all_modes


def run(root,buyers,limit,leaves):
    result=dict(nodes=limit,leaves=leaves,schedules={})
    for buyer in buyers:
        rows={}
        for t in m.read(root,'buy-'+buyer):
            if t['k'] in m.KINDS[-2:]:
                rows[f"{t['g']}/{t['k']}"]=summarize(t,32,limit,leaves)
        result['schedules'][buyer]=rows
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--buyers',nargs='+',default=('cycle','adapt','active'))
    ap.add_argument('--nodes',type=int,default=4000)
    ap.add_argument('--leaves',type=int,default=8192)
    args=ap.parse_args()
    print(m.canonical(run(args.root,args.buyers,args.nodes,args.leaves)).decode())
