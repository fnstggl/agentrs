"""Independent ranking of the committee's terminal-time experiments."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import calendar_read as m,lock_read as d,stages
else:
    import calendar_read as m,lock_read as d,stages

check=m.check


def constrained(ticks,y):
    b=np.array(y)*(1 if y[0]>0 else -1)
    q=np.array(ticks)
    x,z=(q.sum(),q@q)
    y,w=b.sum(),b@q
    n=len(q)
    v=(w*n-x*y)/(z*n-x*x)
    candidates=[((y-x*v)/n,v)]
    for fee in (10,18):
        candidates.append((fee,(w-fee*x)/z))
    for rate in (1,1.25):
        candidates.append(((y-rate*x)/n,rate))
    def cost(fee,rate):
        a=float(max(10,min(18,fee)))
        h=float(max(1,min(1.25,rate)))
        return (float(sum((b-a-h*q)**2)),a,h)
    return min(cost(a,h) for a,h in candidates)


@lru_cache(None)
def menu(n):
    rng=np.random.default_rng(n+412807)
    words=rng.integers(192,size=(128,10)).tolist()
    for _ in range(128):
        pool=rng.choice(24,5,replace=False)
        words.append((rng.choice(pool,10)*8+rng.integers(8,size=10)).tolist())
    return words


def bank(lib,x,y,k,e):
    w=e['work']
    d.bill(w,len(x),16,1024,1)
    if len(x) in (3,15,31):
        v,s,_=stages.verify(lib,x,y,k,w,True)
        seen={}
        for j in sorted(range(16),key=lambda i:s[i,-1]):
            pair=d.folded(stages.pairs(v[j,-1,:24]))
            seen.setdefault(tuple(map(tuple,pair)),j)
        check([list(map(list,q)) for q in seen]==e['candidates'] and
              list(seen.values())==e['entries'],'annealing')
    pairs=e['candidates']
    check(len(pairs)==len(set(e['entries']))==e['unique'] and
          all(m.valid(v) and d.folded(v)==v for v in pairs),'options')
    return np.array([[a*8+b for a,b in v] for v in pairs],np.uint8)


def constants(words):
    return np.array([[m.total(w,'Lane' if j>=0 else 'Serial',m.NORMAL,max(j,0))
                      for w in words] for j in range(-1,5)])


def decision(lib,x,y,k,e):
    n=len(x)
    options=menu(n)
    check((n,k,m.sha(options),256)==(e['n'],e['law'],e['menu'],e['count']),'menu')
    groups=bank(lib,x,y,k,e)
    values=np.column_stack([stages.table(lib,groups,x+options,k),constants(x+options).T]).T.copy()
    a=values[:,:n].astype(float)
    observed=np.array(y)
    # Replicate summation order for the binary64 forecast commitments.
    z=a-a.mean(1,keepdims=True)
    gain=(z@(observed-observed.mean())+(1 if y[0]>=0 else -1))/(1+(z*z).sum(1))
    fee=observed.mean()-gain*a.mean(1)
    pred=fee[:,None]+gain[:,None]*values[:,n:]
    check(m.sha(pred.tobytes())==e['forecasts'],'forecast commitment')
    for i,record in enumerate(values[:,:n].tolist()):
        p,q,r=m.rational(record,y)
        check(max(abs(float(p/r)-fee[i]),abs(float(q/r)-gain[i]),
                  abs(d.loss(record,y)-e['loss'][i]))<1e-8 and
              e['head'][i]==[fee[i],gain[i]],'calibration')
    # The original floating losses determine tie handling.
    costs=((fee[:,None]+gain[:,None]*a)-observed)**2
    scores=costs.sum(1)+(gain-np.sign(y[0]))**2
    check(scores.tolist()==e['loss'],'loss commitment')
    keep={}
    for i in sorted(range(len(scores)),key=lambda i:scores[i]):
        keep.setdefault(tuple(pred[i]),i)
    voters=list(keep.values())
    temp=max(4,float(np.median(scores[:len(groups)])-min(scores[:len(groups)])))
    z=np.exp(-(scores[voters]-min(scores))/temp)
    weight=z/z.sum()
    check(voters==e['voters'] and abs(temp-e['temp'])<1e-8 and
          max(abs(weight-e['weight']))<1e-8,'voter weights')
    usage=Counter(j>>3 for w in x for j in w)
    prices=pred[voters]
    # Half the expected squared difference of two independent draws.
    value=np.zeros(256)
    for i,w in enumerate(weight):
        value+=w*(weight[:i]@np.square(prices[i]-prices[:i]))
    value+=[.01*sum(1/(1+usage[j>>3]) for j in w) for w in options]
    i,j=e['choose'],e['second']
    check(i!=j and 0<=i<256 and 0<=j<256,'ranks')
    rank=sorted(range(len(options)),key=lambda q:-value[q])
    check(value[rank[0]]-value[i]<1e-8 and abs(value[rank[1]]-value[j])<1e-8,
           'variance ordering')
    check(max(abs(value[i]-e['score']),abs(value[i]-value[j]-e['gap']),
          max(abs(pred[:,i]-e['prediction'])),max(abs(pred[:,j]-e['alternative'])))<1e-8,
          'forecast and gap')
    bills={k:v for k,v in e['work'].items() if type(v) is int and k!='seed'}
    bills.update(proposals_scored=256,forecasts=len(pred)*256,control_fits=6)
    return options[i],bills,rank[:2]!=[i,j]


def review(folder,lib):
    rows=m.archive(folder,'tapes','committee')
    total=Counter()
    changes=0
    for row in rows:
        x,y=m.evidence(row,'committee')
        data=row['data']
        events=data['events']
        check(len(events)==32 and events[:3]==[dict(initial=True)]*3 and x[:3]==m.THREE,'anchors')
        profiles=[constrained([0,16,r],y[:3]) for r in (160,88)]
        kind=('Coupled','Handoff')[int(profiles[0][0]>profiles[1][0])]
        work=data['work']
        check(np.max(abs(np.array(profiles)-work['selection']))<1e-8 and kind==work['law'],'choice')
        costs=Counter()
        for n in range(3,32):
            w,bill,changed=decision(lib,x[:n],y[:n],kind,events[n])
            check(x[n]==w,'choice')
            costs.update(bill)
            changes+=int(changed)
        check(dict(**costs,probes=32,law=kind,selection=work['selection'])==work,'cost')
        total.update(costs)
    return dict(archive=m.sha(rows),cost=total,decisions=len(rows)*29,
                search_replays=len(rows)*3,numerical_ties=changes)


if __name__=='__main__':
    folder=Path(sys.argv[2]) if len(sys.argv)>2 else Path('makespan')
    print(m.canonical(review(folder,stages.open_library(sys.argv[1]))).decode())
