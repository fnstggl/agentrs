"""Disjoint synthetic smoke trajectories, never consulted by the benchmark."""
from random import Random
from time import process_time
import json
import math
if __package__:
    from . import rival
else:
    import rival


def artificial(seed,kind):
    rng=Random(seed)
    ranks=[list(range(25))]
    if kind:
        ranks=[[0]+rng.sample(range(1,25),24) for _ in range(3 if kind>1 else 1)]
    return kind==3,ranks


def bits(g,w):
    appeal,votes=g
    def preferred(a,b):
        return 2*sum(v[a]>v[b] for v in votes)>len(votes)
    values=[]
    leader=prev=w[0]
    for c in w[1:]:
        z=c!=leader and (preferred(c,leader) or (appeal and preferred(c,prev)))
        values.append(int(z))
        if z:
            leader=c
        prev=c
    return values


def head(g,x,y):
    weights=[]
    signals=[v for word in x for v in bits(g,word)]
    labels=sum(y,[])
    for i in (3,8,15,97,92,85):
        for j in ((97,92,85) if i<50 else (3,8,15)):
            masses=(i,j)
            amount=math.prod(masses[z] if y else 100-masses[z] for z,y in zip(signals,labels))
            weights.append((amount,masses))
    den=sum(w for w,_ in weights)
    return math.log(den)-len(labels)*math.log(100)-math.log(18),[
        sum(w*p[k] for w,p in weights)/(100*den) for k in (0,1)]


def smoke(seed,kind):
    rng=Random(seed+1137)
    truth=artificial(seed,kind)
    display=(.92,.15) if kind%2 else (.03,.92)
    x,y=[],[]
    cpu=0.
    proposals=0
    charges=[]
    digest=[]
    for n in range(32):
        if n==0:
            word=[0]*9
        elif n==1:
            word=[0]+[1]*8
        else:
            start=process_time()
            word,report=rival.buy_report(x,y)
            cpu+=process_time()-start
            proposals+=sum(report['proposals'])
            assert word==report['word'] and len(word)==9 and set(word)<=set(range(25))
            assert len(report['p'])==8 and all(0<=p<=1 for p in report['p'])
            if report['positive_quota']>=0:
                assert sum(bits(artificial(0,0),word))==report['positive_quota']
            assert report['trajectories']==n*(sum(report['scores'])+(report['positive_quota']>=0))
            assert report['reduction']>=-1e-12 and report['reduction']<=report['variance']+1.e-12
        x.append(word)
        y.append([int(rng.random()<display[z]) for z in bits(truth,word)])
        if n in (15,31):
            start=process_time()
            g,w=rival.solve_report(x,y)
            elapsed=process_time()-start
            assert w['distance']<=w['map_distance']+1e-12
            assert abs(w['project_ll']-head(g,x,y)[0])<1.e-10
            assert abs(head(w['map'],x,y)[0]-w['best_ll'][w['conditional_family']])<1e-10
            digest.append((g,w['map']))
            charges.append(dict(n=n+1,cpu=elapsed,mode=w['conditional_family'],
                                proposals=sum(w['proposals']),scores=sum(w['scores'])))
    test=[]
    r=Random(seed+7942)
    for i in range(128):
        items=r.sample(range(1,25),6) if i>=64 else range(1,25)
        test.append([r.choice(items) for _ in range(25)])
    ideal=[display[b] for w in test for b in bits(truth,w)]
    def measure(g,n):
        price=head(g,x[:n],y[:n])[1]
        values=[price[v] for w in test for v in bits(g,w)]
        return 1-sum((a-b)**2 for a,b in zip(ideal,values))/len(ideal)
    return dict(seed=seed,kind=kind,buyer_cpu=cpu,buyer_proposals=proposals,fits=charges,
                projected=[measure(digest[i][0],n) for i,n in ((0,16),(0,32),(1,32))],
                conditional=[measure(digest[i][1],n) for i,n in ((0,16),(0,32),(1,32))])


if __name__=='__main__':
    print(json.dumps([smoke(seed,kind) for kind,seed in enumerate((701,1501,3981,5177))],
                     sort_keys=True,separators=(',',':')))
