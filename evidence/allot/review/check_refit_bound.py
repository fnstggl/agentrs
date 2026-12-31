"""Independent exact feasible-slope bound on each measured frozen count channel."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import json
import sys
if __package__:
    from . import check_orders as v
else:
    import check_orders as v

check=v.check
EPS=Fraction(9,10)


def maximum(xs,ys,r=EPS):
    check(len(xs)==len(ys)>0 and r>0,'paired input')
    support={}
    for x,y in zip(xs,ys):
        check(type(x) is int and 0<=x<=8,'count channel')
        support.setdefault(x,Counter())[Fraction(y)]+=1
    # Distinct clean responses in the same count bucket must have
    # disjoint hit intervals for this reduction.
    for values in support.values():
        t=sorted(values)
        check(all(b-a>2*r for a,b in zip(t,t[1:])),'overlap')
    groups=sorted(support,key=lambda x:-max(support[x].values()))
    best_at=[max(support[x].values()) for x in groups]
    free=sum(best_at)
    best=-1
    witness=None
    explored=0
    def visit(j,chosen,score,lower,upper):
        nonlocal best,witness,explored
        explored+=1
        if score+sum(best_at[j:])<=best:
            return
        if j==len(groups):
            slope=Fraction(0) if lower is None else (lower+upper)/2
            left=max(y-slope*x-r for x,y in chosen)
            right=min(y-slope*x+r for x,y in chosen)
            check(left<=right,'joint intercept')
            best=score
            witness=(slope,(left+right)/2)
            return
        x=groups[j]
        for y,n in support[x].most_common():
            lo,hi=lower,upper
            for q,z in chosen:
                delta=x-q
                a=(y-z)/delta
                width=2*r/abs(delta)
                lo=a-width if lo is None else max(lo,a-width)
                hi=a+width if hi is None else min(hi,a+width)
                if lo>hi:
                    break
            else:
                visit(j+1,chosen+[(x,y)],score+n,lo,hi)
        visit(j+1,chosen,score,lower,upper)
    visit(0,[],0,None,None)
    slope,offset=witness
    check(sum(abs(slope*x+offset-Fraction(y))<=r for x,y in zip(xs,ys))==best<=free,
          'witness score')
    return best,free,[str(slope),str(offset)],explored


def endpoints(raw,tape,target,model):
    cap=raw['caps']
    a,b,c=[cap[tag][model] for tag in ('16','frozen','cold')]
    check(a['sha']==b['sha'] and a['counts'][:16]==b['counts'][:16] and
          a['counts'][16:]==b['counts'][32:],'freeze')
    for result,n,counts in [(a,16,b['counts']),(b,32,b['counts']),(c,32,c['counts'])]:
        y=tape['data']['y'][:n]
        v.grade(result,result['sha'],counts,y,target)
        check(result['eligible'] and result['credit']==result['hits']==
              sum(abs(q-z)<=.9 for q,z in zip(result['pred'],target,strict=True)),'actual hits')
    return a['hits'],b['hits'],c['hits'],b['counts'][32:]


def run(folder):
    source=json.loads((folder/'refit_bound.json').read_bytes())
    check(source['columns']==['16','frozen','affine_max','any_max','cold'],'order')
    table={}
    receipts={}
    certificates=[]
    visits=0
    bands=[EPS+Fraction(i,10**10) for i in (-1,0,1)]
    for buyer in ('challenge','invest'):
        tapes=v.archive(folder,'tapes',buyer)
        oracle=v.archive(folder,'grade-oracle',buyer)
        for name in ('oracle','sites','challenge'):
            f=folder/f'grade-{name}-{buyer}.json.gz'
            receipts[f.name]=v.sha(f.read_bytes())
        for arm,model in [('sites','live'),('challenge','challenge')]:
            chosen=v.archive(folder,'grade-'+arm,buyer)
            tag=buyer+'-'+arm
            table[tag]={}
            for law in v.LAWS[3:]:
                rows=[]
                for tape,q,ref in zip(tapes,chosen,oracle,strict=True):
                    if q['k']!=law:
                        continue
                    g=q['g']
                    s=v.site(g,law)
                    words=v.goals(g)
                    target=v.clean(s,v.direct(law,s['v'],words))
                    check(ref['goal_sha']==v.sha(words) and ref['target']==target,'clean targets')
                    a,b,c,counts=endpoints(q,tape,target,model)
                    limits=[maximum(counts,target,r) for r in bands]
                    best,free,solution,_=limits[1]
                    check(all(z[:2]==(best,free) for z in limits) and best>=max(a,b),'robustness')
                    rows.append([a,b,best,free,c])
                    certificates.append([tag,law,g,best,free,*solution])
                    visits+=sum(z[-1] for z in limits)
                check(len(rows)==8,'groups')
                table[tag][law]=dict(rows=rows,total=[sum(z) for z in zip(*rows)],
                                    solved=[sum(t>=104 for t in z) for z in zip(*rows)])
    check(source['sources']==receipts and source['table']==table,'published table')
    flat=[row for item in table.values() for k in item.values() for row in k['rows']]
    return dict(table_sha=v.sha(table),source_sha=v.sha(source),groups=len(flat),
                branches=visits,solved=[sum(t>=104 for t in z) for z in zip(*flat)],
                largest=[max(z) for z in zip(*flat)],
                totals=[sum(z) for z in zip(*flat)],certificates=certificates)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('allot')
    print(v.canonical(run(folder)).decode())
