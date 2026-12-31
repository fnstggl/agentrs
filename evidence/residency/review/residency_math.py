"""Exact suffix-distance dynamics and whole-trace constraints for replay only."""
from functools import lru_cache
from hashlib import sha256
from itertools import combinations,product
import json
import gzip
import math
import numpy as np

FIRST=752100
KINDS=('Keep','Invert','Rebind','Arrival','Recent')
BUYERS=('browse','cycle','adapt','active')
OPEN=[[0]*16,[0,1]*8]


def check(v,where):
    if not v:
        raise ValueError(str(where))


def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(x):
    return sha256(x if isinstance(x,bytes) else canonical(x)).hexdigest()


def read(root,stem,start=FIRST):
    raw=gzip.decompress((root/(stem+'.json.gz')).read_bytes())
    records=json.loads(raw)
    check(canonical(records)==raw and [(v['g'],v['k']) for v in records]==list(
          product(range(start,start+8),KINDS)),('archive',stem))
    return records


def eligible(fee):
    check(set(fee)=={'cpu','wall','kib'} and type(fee['kib']) is int and fee['kib']>0 and
          all(math.isfinite(x) and x>=0 for x in fee.values()),'cost')
    return fee['cpu']<=5 and fee['kib']<=512*1024


def total(*fees):
    for f in fees:
        eligible(f)
    return dict(cpu=sum(f['cpu'] for f in fees),wall=sum(f['wall'] for f in fees),
                kib=max(f['kib'] for f in fees))


def generator(g):
    return np.random.Generator(np.random.PCG64(g))


def device(g,k):
    check(k in KINDS,'case')
    rng=generator(g)
    sizes=rng.integers(4,9,20).tolist()
    flip=int(rng.integers(2))
    if k in KINDS[:2]:
        return [0,[]],int(k=='Invert')
    return ([1,[]] if k=='Rebind' else [2+int(k=='Recent'),sizes]),flip


def capacities(g):
    return generator(g+100000).integers(16,19,32)


def sessions(seed,shape=(256,32)):
    rng=generator(seed)
    labels=rng.integers(20,size=shape)
    values=rng.random(shape)
    step=rng.integers(1,7,size=shape)
    for row,prob,prior in zip(labels,values,step):
        for i in range(len(row)):
            if prob[i]<.7 and i>=prior[i]:
                row[i]=row[i-prior[i]]
    return labels


@lru_cache(maxsize=12)
def goals(g):
    return sessions(g+1000000)


def valid(spec):
    mode,s=spec
    check(type(mode) is int and mode in range(4) and type(s) is list and
          len(s)==(0 if mode<2 else 20) and all(type(z) is int and 4<=z<=8 for z in s),
          'program language')


def traces(spec,words):
    """Return hit indicators separately for each capacity, shape (3,orders,ticks)."""
    valid(spec)
    m,w=spec
    a=np.asarray(words)
    check(a.ndim==2 and a.dtype.kind=='i' and 0<=a.min() and a.max()<20,'session')
    n,t=a.shape
    out=np.zeros((3,n,t),dtype=np.int8)
    if m<2:
        gap=m+1
        out[:,:,gap:]=(a[:,gap:]==a[:,:-gap])
        return out
    quota=np.arange(16,19)[:,None]
    # suffix[i] holds the total size from i to the newest resident, inclusive.
    # A value above the quota marks an absent item.
    suffix=np.full((3,n,20),60,dtype=np.int16)
    index=np.arange(n)
    size=np.asarray(w,dtype=np.int16)
    for j,tag in enumerate(a.T):
        length=suffix[:,index,tag]
        hit=length<=quota
        out[:,:,j]=hit
        cost=size[tag]
        if m==3:
            suffix+=(suffix<length[:,:,None])*cost[None,:,None]
            suffix[:,index,tag]=cost
        else:
            suffix+=(~hit)[:,:,None]*cost[None,:,None]
            suffix[:,index,tag]=np.where(hit,length,cost)
        np.minimum(suffix,60,out=suffix)
    return out


def forecast(spec,words,flip=0):
    thirds=traces(spec,words).sum(0,dtype=np.int8)
    return (3-thirds) if flip else thirds


def paid(spec,words,flip,caps):
    return traces(spec,words)[np.asarray(caps)-16,np.arange(len(words))]^flip


def candidate_examples(mode,x,y):
    """Given a proposed hit trace, reduce all 16 tests to capacity inequalities."""
    ranges=[]
    impossible=[]
    for row,(word,answers) in enumerate(zip(x,y,strict=True)):
        inserted=[]
        recorded={}
        for j,(tag,h) in enumerate(zip(word,answers,strict=True)):
            if tag not in recorded:
                if h:
                    impossible.append(row)
                    break
            else:
                if mode==2:
                    values=inserted[recorded[tag]:]
                else:
                    values=list(set(word[recorded[tag]:j]))
                if 3<=len(values)<=4:
                    ranges.append((row,bool(h),values+[20]*(4-len(values))))
                elif bool(h)!=(len(values)<=2):
                    impossible.append(row)
                    break
            if mode==3:
                recorded[tag]=j
            elif not h:
                recorded[tag]=len(inserted)
                inserted.append(tag)
    return ranges,impossible


def intervals(mode,proposals,x,y):
    """Inclusive capacity ranges for each ordered size vector and observed session."""
    n=len(x)
    lo=np.full((len(proposals),n),16,dtype=np.int16)
    hi=np.full_like(lo,18)
    constraints,empty=candidate_examples(mode,x,y)
    w=np.pad(np.array(proposals,dtype=np.int16),((0,0),(0,1)))
    for hit in (0,1):
        events=[(row,v) for row,res,v in constraints if res==hit]
        if not events:
            continue
        ids,col=zip(*events)
        values=sum(w[:,j] for j in np.array(col).T)
        active,offset=np.unique(ids,return_index=True)
        if hit:
            lo[:,active]=np.maximum(16,np.maximum.reduceat(values,offset,axis=1))
        else:
            hi[:,active]=np.minimum(18,np.minimum.reduceat(values,offset,axis=1)-1)
    hi[:,empty]=0
    return lo,hi


@lru_cache(maxsize=16)
def neighbors(sizes):
    """Truth plus all Hamming-one and Hamming-two local changes."""
    proposals=[list(sizes)]
    for delta in (1,2):
        for indices in combinations(range(20),delta):
            options=[[j for j in range(4,9) if j!=sizes[i]] for i in indices]
            for sub in product(*options):
                r=list(sizes)
                for i,w in zip(indices,sub):
                    r[i]=w
                proposals.append(r)
    return np.array(proposals,dtype=np.int16)


@lru_cache(maxsize=1)
def subsets():
    return [np.array(list(combinations(range(20),n))) for n in (3,4)]


def possible_count(x,columns):
    return np.clip(19-sum(x[:,j] for j in columns.T),0,3)


@lru_cache(maxsize=16)
def equivalences(sizes):
    proposals=neighbors(sizes)
    same=np.ones(len(proposals),bool)
    for subset in subsets():
        base=possible_count(proposals[:1],subset)
        for i in range(0,len(proposals),256):
            block=proposals[i:i+256]
            same[i:i+len(block)]&=(possible_count(block,subset)==base).all(1)
    return same


def separate(a,b):
    for sets in subsets():
        fit=possible_count(np.asarray([a,b]),sets)
        diff=np.flatnonzero(fit[0]!=fit[1])
        if len(diff):
            key=sets[diff[0]].tolist()
            return key+[key[0]]
    return None


def evidence(spec,x,observed,flip,capacities,future):
    mode,w=spec
    y=(np.array(observed)^flip).tolist()
    alternatives=neighbors(tuple(w))
    lo,hi=intervals(mode,alternatives,x,y)
    counts=np.maximum(0,hi-lo+1)
    mass=np.prod(counts,axis=1,dtype=np.int64)
    fixed=((lo<=capacities)&(capacities<=hi)).all(axis=1)
    check(fixed[0] and mass[0]>0 and len(x)<=32,'installed support')
    raw=traces(spec,x)
    check(np.array_equal((raw==y).all(2).sum(0),counts[0]),'interval replay')
    aliases=equivalences(tuple(w))
    check(np.all(fixed[aliases]) and np.all(mass[aliases]==mass[0]),'alias')
    age=np.where(np.arange(len(mass))<81,1,2)
    valid=(mass>0)&~aliases
    data=dict(mass=int(mass[0]),denominator=3**len(x),products=[int(v) for v in counts[0]])
    for n in (1,2):
        keep=valid&(age==n)
        data[str(n)]=dict(nonalias=int(keep.sum()),fixed=int((keep&fixed).sum()),
                  equal_mass=int((keep&(mass==mass[0])).sum()),stronger=int((keep&(mass>mass[0])).sum()),
                  aliases=int((aliases&(age==n)).sum())-int(n==1))
    if valid.any():
        ids=np.flatnonzero(valid)
        j=min(ids,key=lambda z:(not fixed[z],mass[z]!=mass[0],age[z],-mass[z],z))
        candidate=alternatives[j].tolist()
        other=[mode,candidate]
        actual=(traces(other,x)==y).all(2)
        check(np.all(actual.sum(0)==counts[j]),'trace likelihood')
        check(np.array_equal(actual,(np.arange(16,19)[:,None]>=lo[j])&
                             (np.arange(16,19)[:,None]<=hi[j])),'trace agreement')
        probe=separate(w,candidate)
        query=np.array([probe+[0]*(16-len(probe))])
        a,b=[int(forecast(m,query,flip)[0,len(probe)-1]) for m in (spec,other)]
        check(a!=b,'behavioral alternative')
        held=np.abs(forecast(spec,future)-forecast(other,future))
        changes=[[i,v] for i,v in enumerate(candidate) if v!=w[i]]
        data['example']=dict(changes=changes,weight=int(mass[j]),same_cap=bool(fixed[j]),
             query=probe,thirds=[a,b],held_ticks=int((held>0).sum()),held_l1_thirds=int(held.sum()))
    return data
