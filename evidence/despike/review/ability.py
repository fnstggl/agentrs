"""Synthetic nested median information and reconstruction checks. NumPy 2."""
from functools import lru_cache
from itertools import combinations, product
from math import comb, prod, factorial, log2, fsum
from fractions import Fraction
from collections import Counter
import json
import resource
import time
import numpy as np

WINDOW=32
LAGS=15
LAW={3:'Wide',5:'Deep'}
BINS={'plain':[4]*8,'marks':[13,1,1,1,1,1,1,13],'entropy':[12,2,1,1,1,1,2,12]}
NOISE=.05
P=.95
E=.05/7


def sizes(g):
    w=LAGS//g
    return factorial(15)//factorial(g)//factorial(w)**g


def edge_check(g):
    w=LAGS//g
    blocks=np.arange(15).reshape(g,w).tolist()
    census=Counter()
    n=0
    for i in combinations(blocks,g//2+1):
        for picked in product(*(combinations(q,w//2+1)for q in i)):
            term=sum(picked,())
            assert len(term)==6
            n+=1
            census.update(combinations(term,2))
    same={census[a,b]for a,b in combinations(range(15),2)if a//w==b//w}
    split={census[a,b]for a,b in combinations(range(15),2)if a//w!=b//w}
    assert same=={60 if g==3 else 54} and split=={36}
    return dict(minimal=n,together=same.pop(),apart=split.pop(),partitions=sizes(g),
                structures=sizes(g)*comb(32,15))


@lru_cache(None)
def winning(g):
    """Number of binary wins given exactly t low leaves among 15."""
    w=LAGS//g
    c=[0]*16
    for a in product(range(w+1),repeat=g):
        if sum(2*v>w for v in a)>g//2:
            c[sum(a)]+=prod(comb(w,v)for v in a)
    return c


@lru_cache(None)
def cdf(g):
    """Unconditional and specified-site conditional output CDF by low count."""
    a=np.zeros((33,5))
    for k in range(33):
        for t,p in enumerate(winning(g)):
            if not p or not 0<=k-t<=17:
                continue
            mass=p*comb(17,k-t)/comb(32,k)
            a[k,0]+=mass
            if k:
                a[k,1]+=mass*t/(15*k/32)
                a[k,2]+=mass*(k-t)/(17*k/32)
            if k<32:
                a[k,3]+=mass*(15-t)/(15*(32-k)/32)
                a[k,4]+=mass*(17-k+t)/(17*(32-k)/32)
    return a


def best(g,entropy):
    p=cdf(g)[:,0]
    @lru_cache(None)
    def score(m,k):
        if not m:
            return (0 if not k else -100,())
        def option(j):
            value,bins=score(m-1,j)
            q=p[k]-p[j]
            r=E+(P-E)*q
            increment=-r*log2(r)if entropy else (q if k==j+1 else 0)
            return value+increment,bins+(k-j,)
        return max(option(j)for j in range(k+1))
    s,bins=score(8,32)
    return dict(value=s,bins=bins)


def rank_support(a,y,g=None):
    """Marginal likelihood ratios using only purchased windows. A heuristic."""
    rev=int(np.sum(y[:8]==7-a[:8,0])>np.sum(y[:8]==a[:8,0]))
    v=7-y if rev else y
    mass=np.zeros((*a.shape,2))
    for h in LAW if g is None else (g,):
        for sign,low in [(1,a<=v[:,None]),(-1,a<v[:,None])]:
            t=cdf(h)[low.sum(1)]
            mass+=sign*np.where(low[:,:,None],t[:,None,1:3],t[:,None,3:5])
    dist=E+(P-E)*mass/(1 if g is not None else 2)
    coeff=np.log(dist[:,:,0]/dist[:,:,1]).sum(0)
    return np.argsort(-coeff,kind='stable')[:15],rev


def schedule(rng,mode):
    x=np.empty((32,35),dtype=np.uint8)
    x[0]=0
    x[1]=7
    if mode=='iid':
        x[2:]=rng.integers(8,size=(30,35))
    else:
        base=np.repeat(np.arange(8),BINS[mode])
        for row in x[2:]:
            row[:32]=rng.permutation(base)
            row[32:]=row[:3]
    return x


def windows(x):
    return np.lib.stride_tricks.sliding_window_view(x,32,axis=1)[:,:,::-1].reshape(-1,32)


def response(a,group):
    return np.median(np.median(a[:,np.asarray(group)],axis=2),axis=1).astype('u1')


def fixture(i):
    rng=np.random.default_rng([792663541,i])
    layout=rng.permutation(32)[:15]
    rev=int(rng.integers(2))
    offsets=(rng.random(128)<NOISE)*rng.integers(1,8,size=128)
    for mode in ('iid','plain','marks','entropy'):
        x=schedule(rng,mode)
        a=windows(x)
        for g in LAW:
            s=layout.reshape(g,-1)
            y=response(a,s)
            v=((7-y if rev else y)+offsets)%8
            yield mode,g,s,a,v,rev


def support(count):
    report={}
    stats=Counter()
    for i in range(count):
        for mode,g,s,a,y,rev in fixture(i):
            for n in (16,32):
                ids,h=rank_support(a[:4*n],y[:4*n])
                k=f'{mode}/{LAW[g]}/{n}'
                stats[k,'flip']+=int(h!=rev)
                found=len(set(ids)&set(s.ravel()))
                stats[k,found]+=1
                stats[k,'hits']+=found
                report[k]=None
    for k in report:
        report[k]=dict(exact=stats[k,15],at_least_13=sum(stats[k,i]for i in (13,14,15)),
                       reversal_errors=stats[k,'flip'],mean_recalled=stats[k,'hits']/count)
    return dict(draws=count,results=report)

@lru_cache(maxsize=2)
def partitions(g):
    """Choose the block containing the first unused element, then recurse."""
    w=15//g
    groups=list(combinations(range(15),w))
    index={q:i for i,q in enumerate(groups)}
    @lru_cache(None)
    def build(u):
        if len(u)==w:
            return np.array([[index[u]]],dtype='u2')
        a=np.empty((factorial(len(u))//factorial(w)**(len(u)//w)//factorial(len(u)//w),len(u)//w),dtype='u2')
        n=0
        for v in combinations(u[1:],w-1):
            rest=build(tuple(i for i in u[1:] if i not in v))
            a[n:n+len(rest),0]=index[(u[0],)+v]
            a[n:n+len(rest),1:]=rest
            n+=len(rest)
        assert n==len(a)
        return a
    allrows=build(tuple(range(15)))
    build.cache_clear()
    return np.asarray(groups,dtype='i8'),allrows


def majority(a,b,c,d=None,e=None):
    three=(a&b)|(c&(a|b))
    return three if d is None else (a&b&c)|(three&(d|e))|((a|b|c)&(d&e))


def masks(a,y):
    targets=np.stack([y,7-y])
    table=np.stack([a.T[:,None,:]<=targets,a.T[:,None,:]>=targets],axis=1)
    return np.packbits(table,axis=-1).view('u8')


def score_block(a,groups,rows,y):
    """A match iff both the weak upper and weak lower threshold are reached."""
    gate=majority(*masks(a,y)[groups.T])
    pred=np.zeros((2,len(rows),len(y)//64),dtype='u1')
    for i in range(0,len(rows),16384):
        ids=rows[i:i+16384].T
        for rev in range(2):
            L=majority(*gate[:,0,rev][ids])
            R=majority(*gate[:,1,rev][ids])
            pred[rev,i:i+len(L)]=np.bitwise_count(L&R)
    return pred


def check_partition(a,y,s):
    contest={16:[],32:[]}
    for g in LAW:
        groups,rows=partitions(g)
        tally=score_block(a,groups,rows,y)
        for n in (16,32):
            count=tally[:,:,0] if n==16 else tally[:,:,0]+tally[:,:,1]
            h,j=np.unravel_index(count.argmax(),count.shape)
            champ=groups[rows[j]]
            canon=sorted(tuple(sorted(e))for e in s)
            same=sorted(map(tuple,champ.tolist()))==canon
            total=int(count[h,j])
            assert np.sum(response(a[:4*n],champ)==(7-y if h else y)[:4*n])==total
            report=dict(law=LAW[g],hits=total,polarity=int(h),ties=int((count==total).sum()),
                        identified=same,counts=np.bincount(count.ravel(),minlength=4*n+1).tolist())
            contest[n].append(report)
    return contest


def canonical(matrix):
    return sorted(sorted(map(int,z))for z in matrix)


def neighbors(s):
    """All one-position replacements and cross-block transpositions, in that order."""
    g,w=s.shape
    p=s.ravel()
    spare=np.setdiff1d(np.arange(32),p,assume_unique=True)
    i,j=np.triu_indices(15,1)
    keep=i//w!=j//w
    i,j=i[keep],j[keep]
    used=len(spare)*15
    result=np.tile(p,(used+len(i),1))
    result[np.arange(used),np.repeat(np.arange(15),len(spare))]=np.tile(spare,15)
    row=used+np.arange(len(i))
    result[row,i],result[row,j]=p[j],p[i]
    return result.reshape(-1,g,w)


def local_score(site,mats):
    """Count exact matches under either polarity, one bit for every paid tick."""
    inner=majority(*site[mats.transpose(2,1,0)])
    q=majority(*inner)
    counts=np.bitwise_count(q[:,0]&q[:,1]).sum(-1)
    return counts.max(1)


def high_rows(scores,k=4):
    """Stable top k in enumeration order, without copying all high ties."""
    low=int(np.partition(scores,len(scores)-k)[-k])
    ids=np.flatnonzero(scores>low).tolist()
    ids.sort(key=lambda i:-int(scores[i]))
    for start in range(0,len(scores),1024):
        ids.extend((start+np.flatnonzero(scores[start:start+1024]==low))[:k-len(ids)].tolist())
        if len(ids)==k:
            break
    return ids


def solve(x,y):
    """Public callable. Returns the selected grouped ages and a deterministic audit log."""
    t=np.asarray(x)
    v=np.asarray(y)
    n=len(t)
    if (n not in (16,32) or t.shape!=(n,35) or v.shape!=(n,4) or
            any(u.dtype.kind not in 'iu' or u.min()<0 or u.max()>7 for u in (t,v)) or
            np.any(t[0]!=0) or np.any(t[1]!=7)):
        raise ValueError('order or replies')
    a=windows(t).astype('u1')
    v=v.astype('u1').ravel()
    lag_errors=(a!=v[:,None]).sum(0)
    lag_inverse=(a!=7-v[:,None]).sum(0)
    e=np.minimum(lag_errors,lag_inverse)
    lag=int(e.argmin())
    best=len(v)-int(e[lag])
    winner=[[lag]]
    stop=int(.05*len(v)+3*(.0475*len(v))**.5)
    work=dict(single=e.tolist(),stop_limit=stop,shortcut=int(e[lag])<=stop,
              roots={},proposals=32,polarity_scores=64,hits=best,ticks=32*len(v))
    if work['shortcut']:
        return winner,work
    ids,flip=rank_support(a,v)
    work.update(support=ids.tolist(),flip_probe=flip,marginal_terms=32*len(v)*2)
    field=masks(a,v)
    for g,law in LAW.items():
        groups,rows=partitions(g)
        values=score_block(a[:,ids],groups,rows,v)
        counts=values.sum(-1,dtype='u1').max(0)
        peaks=[]
        edits=0
        for row in high_rows(counts):
            state=ids[groups[rows[row]]]
            hits=int(counts[row])
            trajectory=[dict(partition=row,hits=hits)]
            for _ in range(8):
                neighborhood=neighbors(state)
                edits+=len(neighborhood)
                z=local_score(field,neighborhood)
                candidate=int(z.argmax())
                if z[candidate]<=hits:
                    break
                state=neighborhood[candidate]
                hits=int(z[candidate])
                trajectory.append(dict(edit=candidate,hits=hits))
            spec=canonical(state)
            peaks.append(dict(path=trajectory,spec=spec))
            if hits>best:
                best,winner=hits,spec
        q=len(rows)+edits
        work['proposals']+=q
        work['polarity_scores']+=2*q
        work['ticks']+=len(v)*q
        work['roots'][law]=dict(partitions=len(rows),initial=int(counts.max()),
                                  ties=int((counts==counts.max()).sum()),edits=edits,peaks=peaks)
    work['hits']=best
    return winner,work


if __name__=='__main__':
    if __package__:
        from .ability_bounds import audit
    else:
        from ability_bounds import audit
    print(json.dumps(audit(),sort_keys=True,separators=(',',':')))
