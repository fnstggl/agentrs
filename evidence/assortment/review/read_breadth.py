"""Independent conditional expectation calculations for the prefix experiment."""
from functools import lru_cache
from math import comb
from fractions import Fraction as Q
from random import Random
import argparse
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_tapes import OPEN, archive, audit, check, display, tally
else:
    from read_tapes import OPEN, archive, audit, check, display, tally

ALL=range(1,256)
PRIOR={m:Q(1,510)+(Q(1,6*comb(8,m.bit_count())) if m.bit_count() in (2,3,4) else 0)
       for m in ALL}


@lru_cache(None)
def expected(n,m,z):
    return Q(sum(abs(z-v)*comb(n,v)*(m-1)**(n-v) for v in range(n+1)),m**n)


@lru_cache(None)
def optimum(n,m):
    # Each step allocates one count to one bin, in order of marginal cost.
    changes=sorted([(expected(n,m,i+1)-expected(n,m,i)) for i in range(n)]*m)
    return m*expected(n,m,0)+sum(changes[:n])


@lru_cache(None)
def info(r,m,g,s):
    v=optimum(r,m)*s**g
    for h in range(g+1):
        v-=comb(g,h)*m**h*(s-m)**(g-h)*optimum(r-h,m)
    return v/(12*s**g)


def missing(path):
    return 255-sum(1<<j for j in path)


def forecast(paths,m):
    v=[0]*8
    for rank in paths:
        for i in rank:
            if m & (1<<i):
                v[i]+=1
                break
    return v


def priority(paths):
    remaining=[missing(p) for p in paths]
    candidates={q for q in remaining if q and all(q==r or q&r!=q for r in remaining)}
    scored=[]
    for s in sorted(candidates,key=lambda s:(-s.bit_count(),s)):
        g=remaining.count(s)
        terms=[PRIOR[t]*info(sum(t&r==t for r in remaining),t.bit_count(),g,s.bit_count())
               for t in ALL if t&s==t]
        scored.append([s,g,float(sum(terms))])
    return scored


def extend(paths,m,counts):
    balance=np.asarray(counts)-forecast(paths,m)
    check(min(balance)>=0)
    slots=[i for i,p in enumerate(paths) if missing(p)==m]
    winners=np.repeat(range(8),balance)
    check(len(slots)==len(winners))
    for index,z in zip(slots,winners):
        check(m&(1<<int(z)))
        paths[index].append(int(z))
        if len(paths[index])==7:
            paths[index].append(28-sum(paths[index]))


def value(paths,released):
    check(released[0]==0 and all(a==b[:len(a)] for a,b in zip(paths,released[1])))
    z=tally(released,np.arange(1,256)[:,None])[:,0]
    upper=actual=Q(1)
    for m in ALL:
        known=forecast(paths,m)
        r=6-sum(known)
        k=m.bit_count()
        upper-=PRIOR[m]*optimum(r,k)/12
        penalty=sum(expected(r,k,int(z[m-1,i])-known[i]) for i in range(8) if m&(1<<i))
        actual-=PRIOR[m]*penalty/12
    return upper,actual


def replay(t,f,b):
    r=Random(113928136)
    paths=[[] for _ in range(6)]
    sticky=False
    test2=False
    edges=scores=0
    c=t['y'][0].index(6)
    check(len(t['events'])==32)
    risks={}
    for i,(w,o,e) in enumerate(zip(t['x'],t['y'],t['events'])):
        check(e['t']==i)
        m=None
        if i<2:
            choice=OPEN[i]
            kind='opening'
        elif i==2 or (i==3 and test2):
            choice=[i-1,255,255]
            kind='separate'
        elif sticky:
            kind='varied'
            choice=[]
            tries=0
            while len(choice)<3:
                q=sum(1<<j for j in r.sample(range(8),r.randrange(2,6)))
                tries+=1
                if choice and (q in choice or q&choice[-1] in (0,q,choice[-1])):
                    continue
                choice.append(q)
            check(e['tested_masks']==tries)
        else:
            rows=priority(paths)
            if not rows:
                choice=[r.randrange(1,256)]*3
                kind='complete'
            else:
                kind='flow'
                scores+=len(rows)
                check(np.allclose(rows,e['offers'],atol=1e-15,rtol=0))
                m,r0,_=min(rows,key=lambda a:(-round(a[2],14),-a[0].bit_count(),-a[1],a[0]))
                choice=[m]*3
                h=forecast(paths,m)
                check(sum(h)+r0==6)
                guess=[z+(r0/m.bit_count() if m&(1<<j) else 0) for j,z in enumerate(h)]
                check(e['forecast']==guess)
        check(w==choice and kind==e['kind'],'acquisition')
        h=display(np.array(o),-c).tolist()
        if i==2:
            m=255
            test2=(h[0]==6)
        if i==3 and test2:
            sticky=(h[1]==6)
        if m:
            edges+=1
            extend(paths,m,h)
        if i in (15,31):
            suffix='' if i==15 else '-cold'
            v=f['arms']['flow'+suffix]
            log=v['work']
            full=all(len(p)==8 for p in paths)
            if sticky:
                alt=b['arms']['climb'+suffix]
                check(log['stop']=='incompatible final masks' and log['edges']==0)
                check(log['fallback']=={k:z for k,z in alt['work'].items() if k!='table'})
                check(v['raw']==alt['raw'])
            else:
                check(log['orders']==i+1 and log['edges']==edges and log['posterior'])
                check(log['complete']==full and log['positions']==list(map(len,paths)))
                check(np.array_equal(tally(v['spec'],t['x'][:i+1])[:,-1],
                                     display(np.array(t['y'][:i+1]),-c)))
                best,got=value(paths,v['spec'])
                check(best>=got and abs(float(best)-log['bayes_bound'])<1e-14)
                check(abs(float(got)-log['expected'])<1e-14)
                if t['k']=='Static':
                    risks[i+1]=[float(best),float(got),best==got]
    check(t['work']==dict(orders=32,moves=160,settings=768,bins=256,scores=scores,
                          sticky=sticky,complete=not sticky and all(len(p)==8 for p in paths)))
    return scores,risks


def all_rows(root):
    summary=audit(root,'breadth')
    scores=0
    receipts={}
    for t,f,b in zip(*(archive(root,n+'-breadth') for n in ('buy','flow','base'))):
        z,r=replay(t,f,b)
        scores+=z
        if r:
            receipts[t['g']]=r
    return dict(summary,offers=scores,static=receipts)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(json.dumps(all_rows(p.parse_args().root),indent=2,sort_keys=True))
