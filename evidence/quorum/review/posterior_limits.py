"""One unknown row. Exact integration over all compatible values and all future masks."""
from collections import defaultdict
from itertools import combinations
import json
import sys
import time
import numpy as np

# Self-duality halves the mask space. Bit x of each integer is the reply at mask x.
HALF=2048
DOMAIN=(1<<HALF)-1
START=tuple(sum(1<<x for x in range(HALF) if x>>i&1) for i in range(12))
BITS=HALF*24
RULES=('Once','Relay','Lag')
TRIPLES=list(combinations(range(12),3))
PALEY=[sum(1<<i for i in range(11) if (i-j)%11 not in {1,3,4,5,9}) for j in range(11)]


def majority(a,b,c):
    return ((a^b)&c)|(a&b)


def truth(rows,law):
    a=tuple(majority(START[i],START[j],START[k]) for i,j,k in rows)
    if law=='Once':
        return a,a+a
    then=START
    for t in (2,3,4,5):
        first=then if law=='Lag' else a
        then,a=a,tuple(majority(first[i],a[j],a[k]) for i,j,k in rows)
        if t==2:
            acquired=a
        if t==3:
            early=a
    return acquired,early+a


def union(masks):
    result=0
    for x in masks:
        result|=1<<min(x,4095-x)
    return result


def designs():
    rng=np.random.default_rng(78303614)
    # Independent of every wiring. Calibration rows are common and carry
    # no information about the unknown row after revealing the display.
    balanced=[x for x in range(2048) if x.bit_count()==6]
    paley=PALEY[:10]
    tail=[v for v in rng.permutation(balanced).tolist() if v not in paley]
    sparse=[x for x in range(4096) if x.bit_count()==2]
    return dict(paley=paley+tail[:20],uniform=rng.permutation(np.arange(1,2048)).tolist()[:30],
                pairs=rng.permutation(sparse).tolist()[:30])


def population(rows,site,law):
    choices=[u for u in TRIPLES if site not in u]
    if law=='Lag':
        choices=[(i,*(k for k in t if k!=i)) for t in choices for i in t]
    versions=[]
    for binding in choices:
        version=rows.copy()
        version[site]=binding
        versions.append(truth(version,law))
    return versions


def loss(versions,mask):
    classes=defaultdict(list)
    for i,(a,_) in enumerate(versions):
        classes[tuple(v&mask for v in a)].append(i)
    error=best=ambiguous=unique_functions=0
    max_size=0
    for ids in classes.values():
        n=len(ids)
        max_size=max(max_size,n)
        if n==1:
            unique_functions+=1
            continue
        ambiguous+=n
        outputs=[versions[i][1] for i in ids]
        if len(set(outputs))==1:
            unique_functions+=n
            continue
        # A fixed forecast per bit may use the posterior majority. A single
        # physical proposal has to use the same row for all future jobs.
        z=b''.join(t.to_bytes(HALF//8,'little') for r in outputs for t in r)
        a=np.unpackbits(np.frombuffer(z,dtype='u1')).reshape(n,-1)
        ones=a.sum(axis=0,dtype=np.int16)
        error+=int(np.minimum(ones,n-ones).sum())
        best+=int(np.where(a,n-ones,ones).sum(axis=1).min())
    assert 0<=error<=best and ambiguous>=len(versions)-unique_functions
    return [len(classes),ambiguous,len(versions)-unique_functions,error,best,max_size]


def one(context,menus):
    # Cycle the omitted site. Every tested value of that row has equal mass.
    site=context%12
    rng=np.random.default_rng([78303615,context])
    rows=[tuple(rng.choice([j for j in range(12) if i!=j],3,replace=False)) if i!=site else None
          for i in range(12)]
    results={}
    for law in RULES:
        v=population(rows,site,law)
        measures={}
        for name,masks in menus.items():
            for n in (16,32):
                measures[f'{name}/{n}']=loss(v,union(masks[:n-2]))
            a,b=measures[name+'/16'],measures[name+'/32']
            assert a[0]<=b[0] and a[1]>=b[1] and a[2]>=b[2] and a[3]>=b[3] and a[4]>=b[4]
        measures['all']=loss(v,DOMAIN)
        results[law]=measures
    return results


def run(samples=24):
    menus=designs()
    cases=[one(j,menus) for j in range(samples)]
    outcome={}
    for law in RULES:
        n=samples*(495 if law=='Lag' else 165)
        summary={}
        for key in cases[0][law]:
            arr=np.asarray([record[law][key] for record in cases])
            classes,ambiguous,distinct,error,minimum,_=map(int,arr.sum(0))
            summary[key]=dict(classes=classes,ambiguous_assignments=ambiguous,
                              ambiguous_extrapolations=distinct,
                              unrestricted_errors=error,best_compatible_errors=minimum,
                              largest_class=int(arr[:,-1].max()),
                              unrestricted_Q=1-error/(n*BITS),best_compatible_Q=1-minimum/(n*BITS))
        outcome[law]=dict(row_cases=n,denominator=n*BITS,results=summary)
    return dict(contexts=samples,per_row_bits=BITS,designs=menus,summary=outcome)


if __name__=='__main__':
    start=time.process_time()
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
    print('CPU seconds',time.process_time()-start,file=sys.stderr)
