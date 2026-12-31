"""Independent reconstruction of the write-rule quotient and practice EM."""
from collections import Counter
from functools import lru_cache
from itertools import combinations,product
from math import isfinite
from pathlib import Path
from random import Random
import gzip
import json
import numpy as np
from aliases.review.reference import check,canonical,sha
import resolver.induce as impl

ROOT=Path(impl.__file__).resolve().parent


def update(r,key,flag,offer):
    a,b=divmod(offer,2)
    bit=(1 if key==a else 2) if key>=0 else 0
    return (a if r&(1<<bit) else key,b if r&(8<<bit) else flag)


def answer(r,m,word):
    key,value=-1,0
    for t in word:
        if m&(1<<(t//2)):
            key,value=update(r,key,value,t)
    return value


def quotient(width):
    # Moore refinement over the disjoint union of full machines.
    states=list(product(range(64),range(-1,width),range(2)))
    transitions={s:[(s[0],*update(*s,t)) for t in range(2*width)] for s in states}
    color={s:s[-1] for s in states}
    while True:
        new={}
        classes={}
        for s,row in transitions.items():
            key=(color[s],tuple(color[x] for x in row))
            new[s]=classes.setdefault(key,len(classes))
        if len(set(color.values()))==len(classes):
            break
        color=new
    groups={}
    for r in sorted(range(64),key=lambda j:(j.bit_count(),j)):
        groups.setdefault(new[r,-1,0],[]).append(r)
    return [[group[0],group] for group in groups.values()]


@lru_cache(1)
def rules():
    return tuple(z[0] for z in quotient(3))


def verify_catalog(given):
    classes=quotient(3)
    check(given['classes']==classes==quotient(2)==quotient(10),'class equality')
    reps=rules()
    expected=[]
    for a,b in combinations(reps,2):
        shortest=next(list(w) for k in range(4) for w in product(range(6),repeat=k)
                      if answer(a,7,w)!=answer(b,7,w))
        expected.append([a,b,shortest])
    check(given['witnesses']==expected,'shortest witnesses')
    return dict(representatives=reps,witness_lengths=Counter(len(w) for a,b,w in expected))


def orders():
    r=Random(271645)
    plan=[[]]
    for size in (1,2):
        for i in r.sample(list(range(7)),7):
            plan.append([2*i+1] if size==1 else [2*i,2*i+1])
    for _ in range(17):
        plan.append([r.randrange(14) for _ in range(r.randrange(3,9))])
    return plan


def prices(h,i,words):
    r=Random(681000+1000*h+i)
    k=r.randrange(5)
    bank=[r.sample(range(7),2) for _ in (0,1)]
    flip=k if k<2 else r.getrandbits(1)
    replies=[]
    for w in words:
        j=r.randrange(2)
        allowed=range(7) if k<2 else bank[0 if k==2 else j]
        positions=[p for p,t in enumerate(w) if t//2 in allowed]
        flag=0
        if positions:
            p=positions[0]
            if k==4:
                p=max(z for z in positions if w[z]//2==w[p]//2)
            flag=w[p]%2
        replies.append(flag^flip)
    return k,replies


def terms(width,k):
    return [(r,sum(1<<j for j in c)) for r in rules() for c in combinations(range(width),k)]


def predict(words,tab):
    return np.array([[answer(r,m,w) for r,m in tab] for w in words],dtype='i1')


def admissible(clock):
    check(type(clock['kib']) is int and clock['kib']>0 and all(
        v>=0 and isfinite(v) for v in (clock['cpu'],clock['wall'])),'clock fields')


def integrate(words,z,replies,cap):
    # Mismatch bits must be disjoint. Their total number gives the exponent
    # charged against a factor of 2^cap in the ordered-pair likelihood.
    valid=np.array(replies,dtype='i1')[:,:cap]
    plain=np.array([w[0]&1 if w else 0 for w in words[:cap]],dtype='i1')
    deterministic=(valid==plain).all(axis=1).astype(float)
    shift=np.left_shift(np.uint32(1),np.arange(cap,dtype=np.uint32))
    codes=shift@z[:cap].astype('u4')
    labels=valid.astype('u4')@shift
    q=21
    table=[]
    for codes_y in np.array_split(labels,8):
        errors=(codes_y[:,None]^codes).reshape(-1,len(rules()),q)
        both=(errors[:,:,:,None]&errors[:,:,None,:])==0
        loss=np.bitwise_count(errors)
        d=loss[:,:,:,None]+loss[:,:,None,:]
        mass=np.left_shift(np.int64(1),cap-d.astype('i8'),where=both,
                           out=np.zeros_like(d,dtype='i8'))
        route=mass.sum(axis=-1)/(q*q*2**cap)
        exact=(errors==0).astype(float)/q
        table.append(np.stack([exact,route],axis=2))
    marg=np.concatenate(table)
    full=np.column_stack([deterministic,marg.sum(axis=-1).reshape(len(valid),-1)])
    return .99*full+.01*2.**(1-cap),marg


def optimize(data):
    # Recompute expected component counts with the transposed likelihood.
    n,k=data.shape
    actor=np.ones(k)/k
    path=[actor.copy()]
    obj=[]
    for _ in range(32):
        evidence=data@actor
        actor=(actor*(data.T@(1./evidence))+.25)/(n+.25*k)
        obj.append(np.log(data@actor).sum()+.25*np.log(actor).sum())
        path.append(actor.copy())
    check(np.all(np.diff(obj)>-1.e-8),'penalized improvement')
    return np.array(path),float(np.log(data@actor).sum())


def verify_em(X,target):
    worst=0.
    summary=dict(nominated={})
    for arm,data in X.items():
        stored=target[arm]
        check(stored['sha']==sha(data.tobytes()),'all likelihood bytes')
        check(set(stored['fits'])=={'0','48','384'},'checkpoints')
        for cap,record in stored['fits'].items():
            n=int(cap)
            path,score=optimize(data[:n,1])
            err=max(abs(path-np.array(record['history'])).max(),abs(path[-1]-record['weights']).max())
            check(err<2.e-13 and abs(score-record['fit'])<2.e-9,'EM fit')
            check(np.allclose(path[0],1/path.shape[1]) and
                  (n>0 or np.all(path==path[0])),'independent start')
            worst=max(worst,float(err))
            for alt,t in X.items():
                if n<384:
                    blocks=t[48:]@path[-1]
                    conditional=float((np.log2(blocks[:,0])-np.log2(blocks[:,1])).sum()/(336*16))
                    check(abs(conditional-record[alt])<2.e-12,'held score')
                else:
                    check(alt not in record,'no reuse as validation')
            masses=np.array(record['weights'][1:]).reshape(-1,2).sum(1)
            choices=np.argsort(-masses,kind='stable')[:2]
            summary['nominated'][f'{arm}-{cap}']=[rules()[i] for i in choices]
            if arm=='experience' and n<384:
                summary[cap]=record['experience']
            if n==384:
                summary[arm]=[record['weights'][j] for j in (0,5,6,14)]
    return worst,summary


def run():
    raw=(ROOT/'practice.json.gz').read_bytes()
    traces=json.loads(gzip.decompress(raw))
    record=json.loads((ROOT/'learning.json').read_bytes())
    check(len(traces)==len(record['training'])==4 and record['source']==sha(raw) and
          gzip.decompress(raw)==canonical(traces),'source')
    result=verify_catalog(record['catalog'])
    words=orders()
    tab=terms(7,2)
    signs=predict(words,tab)
    check(np.array_equal(signs,impl.forecast(words,tab)),'native practice responses')
    q=21
    cols=signs.T.reshape(len(rules()),q,-1)
    result['distinct_predicates']={str(r):len(set(map(bytes,rows))) for r,rows in zip(rules(),cols)}
    result['distinct_terms']=len(set(map(bytes,signs.T)))
    result['distinct_distributions']=len({tuple(sorted(map(bytes,a))) for a in cols})
    amount=sum(map(len,words))
    tariff=dict(resets=32,requests=32,offers=amount,fields=2*amount,actions=64+amount)
    stats=Counter()
    histories=[]
    discrepancy=0.
    footprints=Counter()
    for h,(dataset,fitted) in enumerate(zip(traces,record['training'])):
        check(len(dataset)==384 and fitted['trajectories']==384,'histories')
        arms={'experience':[],'shuffle':[]}
        for i,row in enumerate(dataset):
            law,y=prices(h,i,words)
            check(row['trace']==dict(x=words,y=y,cost=tariff),'practice trace')
            admissible(row['clock'])
            stats.update(tariff)
            stats.update(episodes=1)
            footprints[law]+=1
            idx=[0]+Random(975380+1000*h+i).sample(list(range(1,32)),31)
            alt=[y[j] for j in idx]
            check(alt[0]==y[0] and sum(alt)==sum(y),'permutation')
            stats.update(unchanged=int(alt==y),later_to_prefix=sum(j>=16 for j in idx[:16]))
            for key,t in (('experience',y),('shuffle',alt)):
                arms[key].append([v^t[0] for v in t])
        expected=dict(terms=len(tab),forecasts=32*len(tab),materialized=1,
                      twin_evaluations=384*4*len(rules())*231,fee={k:384*v for k,v in tariff.items()})
        check(all(fitted[k]==v for k,v in expected.items()),'work')
        admissible(fitted['cost'])
        x={}
        for arm,y in arms.items():
            data=[]
            for n in (16,32):
                weights,marg=integrate(words,signs,y,n)
                for i,t in enumerate(y):
                    shared=impl.inference(signs[:n],t[:n],2)
                    check(np.array_equal(shared,marg[i]),'integrated conditional weights')
                data.append(weights)
                stats.update(marginals=marg.size,likelihood_calls=len(y))
            x[arm]=np.stack(data,axis=1)
        err,scores=verify_em(x,fitted['results'])
        discrepancy=max(discrepancy,err)
        histories.append(scores)
        stats.update(forecasts=expected['forecasts'],twins=expected['twin_evaluations'],
                     fits=6,iterations=32*6,validation_bits=2*2*2*336*16)
    return dict(**result,checks=stats,mechanisms=footprints,history=histories,max_weight_error=discrepancy,
                source=sha(raw),learning=sha(record))


if __name__=='__main__':
    print(canonical(run()).decode())
