"""Independent arithmetic, observations, D01 readback and two-parameter calibration."""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import sin,cos,pi,log,sqrt,isfinite
from pathlib import Path
from random import Random
import gzip
import json
import sys
import numpy as np

from aliases.review.reference import Machine,check,canonical,sha
from lab.allot import build

GROUPS=range(197100,197108)
LAWS=('Aligned','Reverse','Binding','Queue','Flexible')
OPEN=[[[],[]],[[0],[0]]]
LOW=[[1]+[0]*7]*2


def archive(folder,stage,buyer):
    body=gzip.decompress((folder/f'{stage}-{buyer}.json.gz').read_bytes())
    rows=json.loads(body)
    check(body==canonical(rows),'canonical')
    check([(z['g'],z['k']) for z in rows]==list(product(GROUPS,LAWS)),'membership')
    return rows


def site(g,k):
    r=Random(g)
    dense=[r.randrange(129)-64 for _ in range(16)]
    simple=[[int(i==j) for i in range(8)] for j in [r.randrange(7)+1,r.randrange(7)+1]]
    offset=6+4*r.random()
    scale=2+r.random()
    sign=(-1)**r.getrandbits(1)
    return dict(k=k,v=[dense[:8],dense[8:]] if k in LAWS[3:] else simple if k=='Binding' else LOW,
                offset=offset,scale=scale,sign={'Aligned':1,'Reverse':-1}.get(k,sign))


def goals(g):
    r=Random(g+800000)
    out=[]
    for _ in range(128):
        a=7+r.randrange(2)
        b=7+r.randrange(6)
        values=[r.randrange(256) for _ in range(a+b)]
        out.append([values[:a],values[a:]])
    return out


def noise(g):
    r=Random(g+200000)
    for _ in range(16):
        angle=2*pi*r.random()
        length=sqrt(-2*log(1-r.random()))
        for angle_part in (cos(angle),sin(angle)):
            yield (angle_part*length)*.18


def schedule(buyer):
    if buyer not in ('blind','blocks'):
        return None
    r=Random(17605 if buyer=='blind' else 76429)
    result=list(OPEN)
    for j in range(30):
        seq=[r.randrange(256) for _ in range(12 if buyer=='blind' else 4)]
        if buyer=='blind':
            result.append([seq[:6],seq[6:]])
        else:
            seq=[[seq[0]]*6,[seq[i] for i in [1,2,2,3,3,3]]]
            result.append(seq[::(-1)**j])
    return result


def legal(word,limits=(8,12)):
    return (type(word) is list and len(word)==2 and all(type(row) is list and
            len(row)<=lim and all(type(z) is int and 0<=z<=255 for z in row)
            for row,lim in zip(word,limits)))


def tariff(words):
    check(all(legal(w,(6,6)) for w in words),'paid limits')
    n=len(words)
    a,b=(sum(len(w[j]) for w in words) for j in range(2))
    return dict(requests=a,slots=b,resets=n,readings=n,actions=a+b+n)


def projections(weights):
    # Build a complete unary score map by accumulating the marginal
    # effect of switching each attribute on, least significant first.
    result=[-sum(weights)]
    for w in weights:
        result.extend([v+2*w for v in result])
    return result


def count(k,v,words):
    left,right=map(projections,v)
    totals=[]
    for pair in words:
        check(legal(pair),'word')
        a,b=pair
        rows=[left[i] for i in a]
        masks=[sum(1<<i for i,request in enumerate(rows) if request<=right[j]) for j in b]
        if k=='Flexible':
            # A bit marks a strict increase in best cardinality when
            # extending the allowed request prefix. Binary borrowing
            # replaces each old increase with its earliest new position.
            progress=0
            for match in masks:
                all_tips=progress|match
                progress=all_tips&~(all_tips-((progress<<1)|1))
            value=progress.bit_count()
        elif k=='Queue':
            tip=1
            for match in masks:
                tip<<=int(bool(tip&match))
            value=tip.bit_length()-1
        else:
            check(k in LAWS[:3],'control')
            value=sum((mask>>j)&1 for j,mask in enumerate(masks))
        totals.append(value)
    return totals


def clean(s,counts):
    return [s['sign']*(s['scale']*z+s['offset']) for z in counts]


def execute(raw,words):
    p=Machine(raw)
    check(len(p.initial)<=24,'cells')
    lengths=np.asarray([len(a)+len(b) for a,b in words])
    frame=np.full((len(words),int(max(lengths))+1),512,np.int64)
    for i,(a,b) in enumerate(words):
        frame[i,:len(a)]=a
        frame[i,len(a):lengths[i]]=np.asarray(b)+256
    s=np.tile(p.initial,(len(words),1))
    out=np.empty_like(frame)
    for t,token in enumerate(frame.T):
        s,out[:,t],_=p.tick(s,token)
    reply=out[np.arange(len(lengths)),lengths]
    check(np.min(reply)>=0 and np.max(reply)<=8,'integer range')
    return reply.tolist(),p.cost


def direct(k,v,words):
    # Independently form all compatible pair indices and find longest
    # strictly increasing chains at their earliest request endpoints.
    from bisect import bisect_left
    req,slot=([sum(w if byte>>j&1 else -w for j,w in enumerate(column)) for byte in range(256)]
              for column in v)
    result=[]
    for a,b in words:
        pairs=[(j,i) for j,t in enumerate(b) for i in reversed(range(len(a))) if req[a[i]]<=slot[t]]
        if k in LAWS[:3]:
            q=sum(i==j for j,i in pairs)
        elif k=='Queue':
            q=0
            for j,i in pairs:
                q+=int(i==q)
        else:
            ends=[]
            for j,i in pairs:
                place=bisect_left(ends,i)
                if place==len(ends):
                    ends.append(i)
                else:
                    ends[place]=i
            q=len(ends)
        result.append(q)
    return result


def graph(k,v,words):
    raw=build(k,v).dump().encode()
    values,size=execute(raw,words)
    check(values==count(k,v,words)==direct(k,v,words),'D01 behavior')
    return sha(raw),values,size


def allowed(cost,cap):
    check(type(cost['kib']) is int and cost['kib']>0 and
          all(isfinite(cost[z]) and cost[z]>=0 for z in ('cpu','wall')),'cost record')
    return cost['cpu']<=cap and cost['kib']<=4194304


def evidence(t,buyer):
    d=t['data']
    x,y=d['x'],d['y']
    check(len(x)==len(y)==32 and x[:2]==OPEN and t['sha']==sha([x,y]),'tape')
    check(t['purchases']=={str(n):tariff(x[:n]) for n in (16,32)},'prices')
    fixed=schedule(buyer)
    if fixed:
        check(x==fixed and d['work']==dict(submitted=32) and d['events']==[],'fixed')
    g,k=t['g'],t['k']
    s=site(g,k)
    means=clean(s,count(k,s['v'],x))
    check(y==[a+b for a,b in zip(means,noise(g),strict=True)],'observations')
    return x,y


def refit(counts,y):
    check(len(counts)==len(y) and counts[0]==0,'empty')
    n=len(y)
    rates=list(map(Fraction,y))
    a=sum(counts)
    b=sum(rates)
    c=sum(t*u for t,u in zip(counts,rates))
    d=sum(t*t for t in counts)
    numerator=n*(c+Fraction(1 if y[0]>=0 else -1,4))-a*b
    denominator=n*(d+Fraction(1,10))-a*a
    check(denominator>0,'ridge')
    slope=numerator/denominator
    return (b-slope*a)/n,slope


def grade(record,sig,values,y,target):
    n=len(y)
    matrix=values[:n]+values[32:]
    check(record['sha']==sig and record['counts']==matrix,'count trace')
    a,b=refit(matrix[:n],y)
    pred=[a+t*b for t in matrix[n:]]
    td=[abs(z-Fraction(v)) for z,v in zip(pred,target,strict=True)]
    hits=sum(t<=Fraction(9,10) for t in td)
    check(len(td)==128 and record['hits']==hits and
          abs(record['absolute']-float(sum(td)))<1e-8,'grade')
    err=max(abs(float(u)-v) for u,v in zip([a,b]+pred,record['head']+record['pred'],strict=True))
    check(len(record['head'])==2 and err<1e-10,'numerical prediction')
    margin=min(abs(float(z)-.9) for z in td)
    check(margin>1e-10,'rounding risk')
    return err,margin


def witness(s,z):
    if s['k'] not in LAWS[3:]:
        check(z is None,'control witness')
        return
    p,r=map(projections,s['v'])
    # Split each parity class at each slot score in ascending byte order.
    for j,v in enumerate(r):
        for parity in (0,1):
            a=next((i for i in range(parity,256,2) if p[i]<=v),None)
            b=next((i for i in range(parity,256,2) if p[i]>v),None)
            if a is None or b is None:
                continue
            check(z['short']==[[[b,a],[j]*2],[[a,b],[j]*2]] and
                  z['long']==[[[b]+[a]*7,[j]*8],[[b]*8,[j]*8],[[a]*7+[b],[j]*8]],
                  'witness order')
            tariff(z['short'])
            check(len(set(count('Aligned',LOW,z['long'])))==1,'same initial')
            out={k:count(k,s['v'],z['short']+z['long']) for k in LAWS[3:]}
            check(z['outcomes']==out=={'Queue':[0,1,0,0,7],'Flexible':[1,1,7,0,7]},
                  'separators')
            return
    raise ValueError('no witness')


def clocks(records):
    return dict(cpu=round(sum(r['cpu'] for r in records),8),max_cpu=max(r['cpu'] for r in records),
                peak_kib=max(r['kib'] for r in records))


def assess(folder,buyer):
    rows=archive(folder,'tapes',buyer)
    oracle=archive(folder,'grade-oracle',buyer)
    checked=Counter()
    prices={str(n):Counter() for n in (16,32)}
    worst=0.
    margin=1.
    scores={k:[] for k in LAWS}
    paired={}
    for t,z in zip(rows,oracle,strict=True):
        x,y=evidence(t,buyer)
        g,k=t['g'],t['k']
        paired[g,k]=(x,y)
        checked.update(overruns=int(not allowed(t['cost'],30)),cases=1,goals=128,terminals=160,
                       witnesses=int(k in LAWS[3:]))
        allowed(z['cost'],float('inf'))
        for n,u in prices.items():
            u.update(t['purchases'][n])
        s=site(g,k)
        w=goals(g)
        target=clean(s,count(k,s['v'],w))
        check(z['target']==target and z['goal_sha']==sha(w),'goals')
        sig,values,size=graph(k,s['v'],x+w)
        check((z['bytes'],z['cells'],z['ops'])==(size['bytes'],size['cells'],size['nodes']),'size')
        exact=clean(s,values[32:])
        check(z['exact']==128 and exact==target and z['wrong']==0 and
              min(map(abs,exact))>.45,'sentinel')
        witness(s,z['proof'])
        block=[]
        for n in (16,32):
            rec=z['caps'][str(n)]
            diff,edge=grade(rec,sig,values,y[:n],target)
            worst=max(worst,diff)
            margin=min(margin,edge)
            block.append([rec['hits'],rec['absolute'],len(set(values[:n]))])
        scores[k].append(block)
    if buyer in ('blind','blocks'):
        check(prices==json.loads((folder/'actions.json').read_bytes())[buyer],'action totals')
    splits=[]
    for g in GROUPS:
        (a,m),(b,n)=(paired[g,k] for k in LAWS[3:])
        index=next((j for j in range(32) if m[j]!=n[j]),32)
        check(index>=2 and a[:index+1]==b[:index+1],'split')
        if buyer=='blocks':
            check(all(p==q for p,q in zip(m[2::2],n[2::2])),'repeated requests')
        splits.append(index+1)
    summary={}
    for k,values in scores.items():
        v=np.asarray(values)
        summary[k]=dict(hits=v[:,:,0].sum(0).astype(int).tolist(),
                        least=v[:,:,0].min(0).astype(int).tolist(),
                        absolute=np.round(v[:,:,1].sum(0),8).tolist(),
                        min_levels=v[:,:,2].min(0).astype(int).tolist())
    return dict(sources=[sha(rows),sha(oracle)],checks=checked,max_difference=worst,
                min_margin=margin,prices=prices,summary=summary,first_different=splits,
                acquisition=clocks([t['cost'] for t in rows]),oracle=clocks([z['cost'] for z in oracle]))


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('allot')
    buyers=sys.argv[2:] or ('blind','blocks','challenge')
    print(canonical({b:assess(folder,b) for b in buyers}).decode())
