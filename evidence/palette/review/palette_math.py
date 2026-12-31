"""Independent scope evaluation, rule supports and post hoc balanced witnesses."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import itertools
import gzip
import json
import math
import numpy as np

START=733600
LAWS=('Keep','Invert','Rebind','Capture','Reference')
BUYERS=('editing','cover','split','active')
OPEN=[[[49,x] for x in (0,1,2,4,8,16,32,64)],[[k,0] for k in range(8)]]


def check(v,tag):
    if not v:
        raise ValueError(str(tag))


def canonical(z):
    return json.dumps(z,allow_nan=False,sort_keys=True,separators=(',',':')).encode()


def sha(z):
    return sha256(z if type(z) is bytes else canonical(z)).hexdigest()


def read(root,stem):
    raw=gzip.decompress((root/(stem+'.json.gz')).read_bytes())
    rows=json.loads(raw)
    check(raw==canonical(rows) and [(r['g'],r['k']) for r in rows]==list(
          itertools.product(range(START,START+8),LAWS)),('membership',stem))
    return rows


def eligible(fee):
    check(set(fee)=={'cpu','wall','kib'} and type(fee['kib']) is int and fee['kib']>0
          and all(math.isfinite(v) and v>=0 for v in fee.values()),'cost')
    return fee['cpu']<=5 and fee['kib']<=512*1024


def combine(*parts):
    for f in parts:
        eligible(f)
    return dict(cpu=sum(f['cpu'] for f in parts),wall=sum(f['wall'] for f in parts),
                kib=max(f['kib'] for f in parts))


@lru_cache(maxsize=16)
def installation(seed):
    rng=np.random.Generator(np.random.PCG64(seed))
    base=np.arange(8).repeat(3)
    while True:
        cols=[rng.permutation(base) for _ in range(3)]
        if all(np.all(x!=y) for x,y in itertools.combinations(cols,2)):
            break
    theme=np.column_stack(cols+[rng.integers(2,size=(24,2))])
    return theme,int(rng.integers(1,8)),int(rng.integers(2))


def draw(g,k):
    check(k in LAWS,'mechanism')
    if k in LAWS[:2]:
        return [0,[0]],int(k=='Invert')
    theme,j,h=installation(g)
    return ([0,[j]] if k=='Rebind' else [1+int(k=='Reference'),theme.tolist()]),h


@lru_cache(maxsize=16)
def future(g):
    rng=np.random.Generator(np.random.PCG64(g+1_000_000))
    u=rng.random((256,24))
    key=rng.integers(24,size=u.shape)
    paint=rng.integers(256,size=u.shape)
    cmd=np.where(u<.32,key,np.where(u<.56,key+24,np.where(u<.78,48,49)))
    depth=np.zeros(256,int)
    for column in cmd.T:
        column[(depth==5)&(24<=column)&(column<48)]-=24
        column[(column==48)&(depth==0)]=49
        depth+=((24<=column)&(column<48))
        depth-=(column==48)
    return np.stack([cmd,paint],axis=2)


def environment(x):
    """Remember the activation tick. The unstyled root has no activation tick."""
    a=np.asarray(x)
    check(a.ndim==3 and a.shape[2]==2 and a.dtype.kind=='i','input type')
    cmd,pal=a[:,:,0],a[:,:,1]
    check(cmd.min()>=0 and cmd.max()<=49 and pal.min()>=0 and pal.max()<=255,'token')
    saved=np.full_like(cmd,-1)
    owner=np.full_like(cmd,-1)
    depth=np.empty_like(cmd)
    for i,word in enumerate(cmd.tolist()):
        stack=[-1]
        for t,u in enumerate(word):
            if u<24:
                stack[-1]=t
            elif u<48:
                check(len(stack)<=5,'overflow')
                stack.append(t)
            elif u==48:
                check(len(stack)>1,'underflow')
                stack.pop()
            depth[i,t]=len(stack)-1
            if stack[-1]>=0:
                onset=stack[-1]
                saved[i,t]=pal[i,onset]
                owner[i,t]=word[onset]%24
    return dict(owner=owner,saved=saved,current=pal,nested=depth>0,restored=cmd==48)


def balanced(rules):
    return all(sorted(r[j] for r in rules)==[k//3 for k in range(24)] for j in range(3))


def validate(spec):
    m,p=spec
    check(type(m) is int and m in (0,1,2) and type(p) is list,'language')
    if not m:
        check(len(p)==1 and type(p[0]) is int and 0<=p[0]<8,'binding')
    else:
        check(len(p)==24 and all(type(r) is list and len(r)==5 and
              len(set(r[:3]))==3 and all(type(v) is int and 0<=v<(8 if j<3 else 2)
              for j,v in enumerate(r)) for r in p),'rule language')


def feature(spec,env):
    validate(spec)
    m,p=spec
    owner=env['owner']
    now=env['current']
    if not m:
        return ((now>>p[0])&1).astype('u1')
    a,b,c,s,t=np.array(p)[owner].transpose(2,0,1)
    bits=env['saved'] if m==1 else now
    branch=(bits>>a)&1
    shift=np.where(branch,b,c)
    sign=np.where(branch,s,t)
    return np.where(owner<0,now&1,((bits>>shift)&1)^sign).astype('u1')


@lru_cache(maxsize=1)
def domain():
    rows=[]
    answers=[]
    for a,b,c in itertools.permutations(range(8),3):
        for s,t in itertools.product(range(2),repeat=2):
            rows.append((a,b,c,s,t))
            answers.append([((x>>b)&1)^s if x&(1<<a) else ((x>>c)&1)^t
                           for x in range(256)])
    values=np.array(answers,dtype='u1')
    check(len(rows)==len(set(map(bytes,values)))==1344,'distinct functions')
    return rows,values,{r:i for i,r in enumerate(rows)}


def supports(env,y,n,m):
    _,table,_=domain()
    x=(env['saved'] if m==1 else env['current'])[:n]
    target=np.asarray(y)[:n]^y[0][0]
    ok=np.ones((24,len(table)),bool)
    keys=env['owner'][:n]
    root=keys<0
    check(np.all(target[root]==(env['current'][:n][root]&1)),'structural root')
    for k,p,v in zip(keys[~root],x[~root],target[~root]):
        ok[k]&=table[:,p]==v
    return ok


def agree(spec,domain_mask):
    ids=domain()[2]
    return all(domain_mask[k,ids[tuple(r)]] for k,r in enumerate(spec[1]))


def separator(u,v):
    """Return a short distinguishing order padded with paint, for different full themes."""
    check(u[0]==v[0]!=0 and u!=v,'alternative')
    k=next(i for i,(a,b) in enumerate(zip(u[1],v[1])) if a!=b)
    _,values,ids=domain()
    first,second=ids[tuple(u[1][k])],ids[tuple(v[1][k])]
    x=int(np.flatnonzero(values[first]!=values[second])[0])
    return [[k,x]]+[[49,0]]*7


def alternative(spec,ok):
    """Search one polarity or any two-row exchange. Truth only for evaluator witnesses."""
    rows=spec[1]
    check(balanced(rows) and agree(spec,ok),'true rule retention')
    ids=domain()[2]
    for i,r in enumerate(rows):
        for s,t in itertools.product(range(2),repeat=2):
            other=r[:3]+[s,t]
            if other!=r and ok[i,ids[tuple(other)]]:
                copy=rows.copy()
                copy[i]=other
                return 'polarity',[spec[0],copy]
    for a,b in itertools.combinations(range(24),2):
        for take in range(1,8):
            u,v=rows[a][:3],rows[b][:3]
            for z in range(3):
                if take>>z&1:
                    u[z],v[z]=v[z],u[z]
            if u==rows[a][:3] or min(len(set(u)),len(set(v)))<3:
                continue
            choices=[]
            for i,w in ((a,u),(b,v)):
                start=ids[tuple(w+[0,0])]
                best=np.flatnonzero(ok[i,start:start+4])
                if not len(best):
                    break
                choices.append(list(domain()[0][start+int(best[0])]))
            if len(choices)==2:
                copy=rows.copy()
                copy[a],copy[b]=choices
                return 'exchange',[spec[0],copy]
    return 'none',None


@lru_cache(maxsize=1)
def slots():
    rows,_,_=domain()
    return np.asarray(rows,dtype=np.int16)[:,:3]+np.array([0,8,16])


def complete(allowed,exclude=None,limit=2048):
    """Find one feasible global theme, optionally different from a given feasible one.

    Bounds count expanded partial assignments. An unfinished tree yields 'unknown'.
    """
    triples=slots()
    table,_,ids=domain()
    omit=tuple(ids[tuple(r)] for r in exclude) if exclude is not None else None
    choices=[np.flatnonzero(bits) for bits in allowed]
    assignment=[-1]*24
    remaining=np.full(24,3,int)
    visited=0

    def search():
        nonlocal visited
        if visited>=limit:
            raise StopIteration
        visited+=1
        candidate=None
        supply=np.zeros(24,int)
        left=[]
        for key,rows in enumerate(choices):
            if assignment[key]>=0:
                continue
            live=rows[(remaining[triples[rows]]>0).all(axis=1)]
            if not len(live):
                return None
            support=np.bincount(triples[live].ravel(),minlength=24)>0
            supply+=support
            left.append((key,live,support))
        if not left:
            return None if tuple(assignment)==omit else [list(table[i]) for i in assignment]
        if np.any(remaining>supply):
            return None
        must=(supply==remaining)&(remaining>0)
        for key,live,support in left:
            for role in np.flatnonzero(must&support):
                live=live[(triples[live]==role).any(axis=1)]
            if not len(live):
                return None
            if candidate is None or len(live)<len(candidate):
                which,candidate=key,live
        for i in candidate:
            assignment[which]=int(i)
            remaining[triples[i]]-=1
            achieved=search()
            remaining[triples[i]]+=1
            assignment[which]=-1
            if achieved is not None:
                return achieved
        return None

    try:
        result=search()
        return ('found' if result else 'exhausted'),result,visited
    except StopIteration:
        return 'unknown',None,visited


def marginal(allowed,limit=100000):
    """Count completions and one-key marginals under a fixed timing.

    Two bits record each remaining quota, with 24 separate counters. Rule polarities
    are independent choices even when they consume identical quotas.
    """
    rows=domain()[0]
    order=sorted(range(24),key=lambda j:allowed[j].sum())
    allowed_steps=[]
    for key in order:
        row={}
        for i in np.flatnonzero(allowed[key]):
            a,b,c,_,_=rows[i]
            quota=(1<<(2*a))+(1<<(16+2*b))+(1<<(32+2*c))
            row.setdefault(quota,[]).append(int(i))
        allowed_steps.append(row)
    count=0
    start=(1<<48)-1
    def moves(k,state):
        present=state|(state>>1)
        for mask,indices in allowed_steps[k].items():
            if (mask&present)==mask:
                yield state-mask,indices
    @lru_cache(maxsize=None)
    def suffix(k,state):
        nonlocal count
        if k==24:
            check(state==0,'balance')
            return 1
        count+=len(allowed_steps[k])
        if count>limit:
            raise OverflowError
        return sum(len(ids)*suffix(k+1,z) for z,ids in moves(k,state))
    try:
        total=suffix(0,start)
    except OverflowError:
        suffix.cache_clear()
        return None,None,limit
    reach=Counter({start:1})
    pairs=[Counter() for _ in range(24)]
    for k,key in enumerate(order):
        following=Counter()
        for u,weight in reach.items():
            for v,ids in moves(k,u):
                after=suffix(k+1,v)
                if after:
                    for i in ids:
                        pairs[key][i]+=after*weight
                    following[v]+=weight*len(ids)
        reach=following
        check(sum(pairs[key].values())==total,'row posterior')
    check(reach[0]==total,'posterior normalization')
    suffix.cache_clear()
    return total,pairs,count


def brute(allowed,limit=100000):
    """Direct Cartesian enumeration for small products, separate from quota DP."""
    choices=[np.flatnonzero(row) for row in allowed]
    n=math.prod(map(len,choices))
    if n>limit:
        return None
    which=np.arange(n)
    counts=np.zeros((n,24),dtype='u1')
    options=np.empty((24,n),dtype=np.int32)
    indices=np.arange(n)
    roles=np.array(domain()[0])[:,:3]
    for k,q in enumerate(choices):
        which,z=np.divmod(which,len(q))
        i=q[z]
        options[k]=i
        for j in range(3):
            counts[indices,8*j+roles[i,j]]+=1
    valid=np.all(counts==3,axis=1)
    return n,[Counter(map(int,t)) for t in options[:,valid]]


def upper(allowed,env,mode):
    total,weights,trials=marginal(allowed)
    report=dict(capacity_checks=trials,solutions=total)
    if total is None or not total:
        return report
    # Given the goal tokens and timing, choose the majority bit separately at each tick.
    _,traces=domain()[:2]
    direct=brute(allowed)
    if direct is not None:
        size,verified=direct
        check(weights==verified,'Cartesian count')
        report['enumerated']=size
    report['map_count']=[max(row.values()) for row in weights]
    report['per_key_palette_loss']=[]
    loss=0
    roles=env['owner']
    for k,h in enumerate(weights):
        palettes=(env['current'] if mode==2 else env['saved'])[roles==k]
        counts=np.bincount(palettes,minlength=256)
        estimate=0
        for p,t in enumerate(counts):
            positives=sum(w for i,w in h.items() if traces[i,p])
            miss=min(positives,total-positives)
            loss+=int(t)*miss
            estimate+=miss
        report['per_key_palette_loss'].append(estimate)
    return dict(report,forced=sum(len(h)==1 for h in weights),sum_losses=loss,
                ceiling=1-loss/(roles.size*total))
