"""Independent invented installation, reproducibility receipt and price checks."""
from itertools import combinations
import json
from random import Random
from resource import getrusage,RUSAGE_SELF
from time import process_time

if __package__:
    from . import rival,stable
else:
    import rival,stable

MASKS=[1<<i|1<<j for i,j in combinations(range(16),2)]
OPEN=[[0]*8,[65535,0]*4]
TARGET=1934752
EDGES=sorted(Random(TARGET).sample(MASKS,16))
RATES=[((100-f)/100,m/100) if flip else (f/100,(100-m)/100)
       for f in (2,5,10) for m in (2,5,10) for flip in range(2)]
TRUTH=[.95,.10]


def clean(graph,w):
    posted,edges=graph
    previous=0
    y=[]
    for i in w:
        d=previous^i
        bit=int(any((d&e)==e for e in edges))
        if bit or not posted:previous=i
        y.append(bit)
    return y


def score(graph,x,y,goal,true):
    count=[[0,0],[0,0]]
    for w,obs in zip(x,y):
        for flag,seen in zip(clean(graph,w),obs):count[flag][seen]+=1
    weights=[]
    for q0,q1 in RATES:
        likelihood=((1-q0)**count[0][0]*q0**count[0][1]*
                    (1-q1)**count[1][0]*q1**count[1][1])
        weights.append(likelihood)
    h=[sum(v*row[j] for row,v in zip(RATES,weights))/sum(weights) for j in range(2)]
    loss=[]
    for w in goal:
        a=clean(graph,w)
        b=clean(true,w)
        loss.append(sum((h[i]-TRUTH[j])**2 for i,j in zip(a,b))/len(w))
    return dict(model=graph,shared=len(set(graph[1])&set(EDGES)),
                correct=tuple(graph)==tuple(true),Q=1-sum(loss)/len(loss),
                walk=1-sum(loss[::2])/len(loss[::2]),sparse=1-sum(loss[1::2])/len(loss[1::2]),
                head=h)


def evaluate(posted):
    q=Random(TARGET)
    true=(posted,sorted(q.sample(MASKS,16)))
    x,y=[],[]
    cpu=0
    proposal=[]
    for i in range(32):
        if i<2:w=OPEN[i]
        else:
            t=process_time()
            w,stats=rival.buy_report(x,y)
            cpu+=process_time()-t
            proposal.append(dict(t=i,p=stats['p'],candidates=stats['frame_candidates'],
                                 mode=stats['mode_mass'],max_mass=stats['max_mass']))
        x.append(w)
        y.append([int(q.random()<TRUTH[b]) for b in clean(true,w)])
    # A separate independent stream, never provided to either method.
    gen=Random(743761)
    goals=[]
    for j in range(192):
        w=[];last=0
        for _ in range(24):
            v=sum(1<<k for k in gen.sample(range(16),gen.randint(2,5)))
            if j%2==0:v^=last
            last=v
            w.append(v)
        goals.append(w)
    rec=dict(true=true,x=x,y=y,proposal=proposal,buyer_cpu=cpu)
    for n in (16,32):
        at={}
        models={'original':(False,[3]),'oracle':true}
        for name,m in [('base',rival),('prefix',stable)]:
            t=process_time()
            graph,detail=m.solve_report(x[:n],y[:n])
            at[name]=dict(cpu=process_time()-t,work=detail)
            models[name]=graph
            models[name+'_point']=detail['map']
        at['scores']={k:score(v,x[:n],y[:n],goals,true) for k,v in models.items()}
        rec[str(n)]=at
    return rec


if __name__=='__main__':
    t=process_time()
    rival.setup()
    stable.setup()
    report=dict(setup_cpu=process_time()-t,seed=TARGET,rates=TRUTH)
    for tag in ('Adjacent','Posted'):report[tag]=evaluate(tag=='Posted')
    report['kib']=getrusage(RUSAGE_SELF).ru_maxrss
    print(json.dumps(report,indent=2,allow_nan=False))
