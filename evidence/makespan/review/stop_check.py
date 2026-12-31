"""A synthetic serial-looking installation. No pilot recordings are read."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations,permutations
from math import comb,factorial,log2
from pathlib import Path
import json
from makespan import challenge as c
if __package__:
    from .serial_bound import check,timing,onto
else:
    from serial_bound import check,timing,onto

PREFIX=[0,1,2,4,8,16]
ORDER=PREFIX+[j for j in range(24) if j not in PREFIX]
TOUCHED=set(ORDER[:9])
ACTIONS=list(combinations(range(8),2))
LIMIT=200000


def expand_count(states):
    shapes=Counter(tuple(sorted(Counter(s).values())) for s in states)
    return sum(n*(comb(len(shape),2)+sum(k>=2 for k in shape)) for shape,n in shapes.items())


def expand(states,m):
    result=Counter()
    for masks,n in states.items():
        for i,j in ACTIONS:
            r=list(masks)
            r[i]|=1<<m
            r[j]|=1<<m
            result[tuple(sorted(r))]+=n
    check(sum(result.values())==28*sum(states.values()))
    return result


@lru_cache(None)
def fixed_orbits(shape,remaining):
    # Permute vertices inside identical incidence classes, including the unused vertices.
    labels=[i for i,k in enumerate(shape) for _ in range(k)]
    total=size=0
    for p in permutations(range(8)):
        if any(labels[i]!=labels[p[i]] for i in range(8)):
            continue
        f=sum(i==p[i] for i in range(8))
        t=sum(i<p[i] and p[p[i]]==i for i in range(8))
        total+=(comb(f,2)+t)**remaining
        size+=1
    check(total%size==0)
    return total//size


def completions(states,m):
    shapes=Counter(tuple(sorted(Counter(s).values())) for s in states)
    return sum(k*fixed_orbits(shape,24-m) for shape,k in shapes.items())


def forecast(masks,events):
    jobs=[]
    for query,d in events:
        footprint=sum(1<<i for i,mask in enumerate(masks) if mask&query)
        check(footprint.bit_count()==2)
        time=max((end for touched,end in jobs if touched&footprint),default=0)+2*d
        jobs.append((footprint,time))
    return max((t for _,t in jobs),default=0)


def profile(word,bit):
    per=[0,0]
    for t in word:
        j,v=divmod(t,8)
        per[0 if bit<0 else (j>>bit)&1]+=2*(v+1)
    return max(per)


def replay(data):
    states={(0,)*8:1}
    m=0
    controls=set(range(-1,5))
    bill=Counter()
    x,y,log,w=data['x'],data['y'],data['events'],data['work']
    check(len(x)==len(y)==len(log)==32 and x[:3]==[[],[7],[7]*10])
    check([e['prior'] for e in log]==list(range(32)) and [e['word'] for e in log]==x)
    trend=[]
    for j in range(3,32):
        while m<24:
            size=expand_count(states)
            bill['expansion_profiles']+=len(states)
            if size>LIMIT:
                bill['deferred_arcs']+=size
                break
            states=expand(states,m)
            m+=1
            check(len(states)==size)
            bill.update(introductions=1,materialized_arcs=size)
        word,record=x[j],log[j]
        check(record['introduced']==m and record['before']==len(states))
        check(len(word)<=10 and all(type(t) is int and 0<=t<192 for t in word))
        if j==3:
            check(record['role']=='profile' and [v//8 for v in word]==PREFIX)
        elif j<9:
            check(record['role']=='adaptive' and record['sample']==640)
            starts,steps,nulls,dups,again,calls,pairs=record['work']
            check((starts,steps)==(1280,1920) and 0<=nulls<=steps and 1<=again<=12)
            check(calls==640*(starts+steps)+len(states)*again and pairs==640*comb(m,2))
            bill.update(random=starts,mutations=steps,null_mutations=nulls,duplicate_elite=dups,
                        reranked=again,schedule_predictions=calls,relation_tests=pairs,design_samples=640)
        else:
            check(record['role']=='calibrate' and word==([7]*10 if j%2 else []))
        count=profile(word,-1)
        check(count==record['assigned'] and y[j]==14+count)
        check(max(abs(i-v) for i,v in zip(record['head'],[14.,1.]))<1e-10 and abs(record['deviation'])<1e-10)
        events=[(1<<ORDER.index(v//8),1+v%8) for v in word]
        check(all(mask<1<<m for mask,d in events))
        bill.update(profile_predictions=len(controls),filter_predictions=len(states),refits=1)
        controls={b for b in controls if profile(word,b)==count}
        check(len(controls)==record['controls'])
        if j>=9:
            dist={count:sum(states.values())}
        else:
            dist=Counter()
            good={}
            for s,n in states.items():
                prediction=forecast(s,events)
                dist[prediction]+=n
                if prediction==count:
                    good[s]=n
            bill.update(discarded=len(states)-len(good))
            states=good
        total=sum(dist.values())
        entropy=-sum(v/total*log2(v/total) for v in dist.values())
        check(abs(record['entropy']-entropy)<1e-9 and abs(record['mass']-dist[count]/total)<1e-9)
        check(record['outcomes']==len(dist) and record['after']==len(states))
        if j<9:
            trend.append([m,len(states),sum(states.values())])
    for k,n in bill.items():
        check(w[k]==n)
    durations=sum(1+v%8 for word in x for v in word)
    jobs=sum(map(len,x))
    check((w['jobs'],w['duration'],w['actions'],w['settings'],w['readings'])==
          (jobs,durations,jobs+64,2*jobs,32))
    canon=completions(states,m)
    labeled=sum(states.values())*56**(24-m)*2**m
    check((w['survivors'],w['introduced'],w['canonical'],w['labeled_worlds'],w['retained'])==
          (len(states),m,canon,labeled,26*len(states)))
    clean_serial=28+sum(8*comb(7,k)*onto(k,24) for k in range(2,8))+comb(8,3)*onto(3,24)
    return dict(path=trend,canonical=canon,labeled=labeled,controls=len(controls),
                serial_given_coupled=clean_serial/(labeled//2**24),
                bill=bill,actions=jobs+64,jobs=jobs,duration=durations,fields=jobs*2)


def run():
    # Nine types share one pair. The other fifteen fill three disjoint resources pairs.
    spec=[(2*i,2*i+1) for i in [0]*24]
    for j,kind in enumerate(sorted(set(range(24))-TOUCHED)):
        spec[kind]=(2+2*(j//5),3+2*(j//5))
    history=[]
    def ask(w):
        history.append(w[:])
        return 14+timing(spec,w)
    data=c.probe(ask)
    x,y=data['x'],data['y']
    check(x==history and {t//8 for word in x for t in word}==TOUCHED)
    check(all(14+profile(w,-1)==v for w,v in zip(x,y)))
    result=replay(data)
    for cap in (16,32):
        kind,_,_,work=c.fit(x[:cap],y[:cap])
        check(kind=='Serial' and work['decoded']==[v-14 for v in y[:cap]])
        check(work['canonical']==result['canonical'] and work['labeled_worlds']==result['labeled'])
    reveal=[0,7*8]
    check(timing(spec,reveal)==2 and profile(reveal,-1)==4)
    goal=reveal+[7*8]*12
    check(timing(spec,goal)==26 and profile(goal,-1)==28)
    p=sum(Fraction(9**n+3*5**n,7*24**n) for n in range(14,21))
    return dict(**result,history=sha256(json.dumps([x,y],separators=(',',':')).encode()).hexdigest(),
                law='Coupled',known=sorted(TOUCHED),pick='Serial',goal_hit_probability=float(p),
                expected_goal_hits=float(p*128),mean_tick_gap_witness=2)


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
