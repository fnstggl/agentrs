"""Independent six-item order simulation, aliases, separators and likelihood checks."""
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations, product
from pathlib import Path
import argparse
import gzip
import json
import math
import numpy as np

START=773400
LAWS=('Keep','Invert','Rebind','Protect','Promote')
OPEN=[[i]*24 for i in (0,1)]
ARCS=tuple(permutations(range(6),2))
INDEX={r:j for j,r in enumerate(ARCS)}
TRANSPOSE=np.array([INDEX[b,a] for a,b in ARCS])
SWAPS=[None,*combinations(range(30),2)]
BITS=np.left_shift(1,np.arange(6)).astype('u1')


def check(v,tag):
    if not v:
        raise ValueError(str(tag))


def canonical(z):
    return json.dumps(z,allow_nan=False,sort_keys=True,separators=(',',':')).encode()


def sha(z):
    return sha256(z if type(z) is bytes else canonical(z)).hexdigest()


def read(root,stem,start=START):
    raw=gzip.decompress((root/(stem+'.json.gz')).read_bytes())
    rows=json.loads(raw)
    check(raw==canonical(rows) and [(r['g'],r['k']) for r in rows]==list(
          product(range(start,start+8),LAWS)),('membership',stem))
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


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def draw(g,k):
    check(k in LAWS,'law')
    if k in LAWS[:2]:
        return [0,[]],int(k=='Invert')
    r=rng(g)
    p=r.permutation(30).tolist()
    flip=int(r.integers(2))
    return ([1,[]] if k=='Rebind' else [LAWS.index(k)-1,p]),flip


@lru_cache(maxsize=16)
def noise(g):
    return (rng(g+100000).random((32,24))<.1).astype('u1')


@lru_cache(maxsize=16)
def future(g):
    r=rng(g+1000000)
    x=r.integers(30,size=(256,36))
    use=r.random(x.shape)<.2
    lag=r.integers(1,9,size=x.shape)
    for j in range(1,x.shape[1]):
        rows=np.flatnonzero(use[:,j]&(lag[:,j]<=j))
        x[rows,j]=x[rows,j-lag[rows,j]]
    return x


def valid(spec):
    mode,p=spec
    check(type(mode) is int and mode in range(6) and type(p) is list and
          all(type(v) is int for v in p) and sorted(p)==(list(range(30)) if mode>=2 else []),
          'program syntax')


def orders(mode,layouts,words):
    """Reflexive reachability as six row bit masks. Return layouts × scripts × ticks."""
    n,t=words.shape
    m=len(layouts)
    rows=np.arange(n*m)
    reach=np.broadcast_to(BITS,(len(rows),6)).copy()
    out=np.empty((m*n,t),dtype='u1')
    lookup=np.array(ARCS,dtype='u1')[layouts]
    for j,keys in enumerate(words.T):
        a,b=lookup[:,keys].reshape(-1,2).T
        mask=BITS[a]
        bad=(reach[rows,b]&mask)!=0
        out[:,j]=bad
        if mode%2:
            # Clear the column and restore the diagonal before forming the outer product.
            reach&=~(bad*mask)[:,None]
            reach|=BITS
        if mode>=4:
            direct=~bad if mode==4 else np.ones_like(bad)
            reach[rows,a]|=direct*BITS[b]
            continue
        sources=(reach&mask[:,None])!=0
        if mode==2:
            sources[bad]=False
        reach|=sources*reach[rows,b,None]
    return out.reshape(m,n,t)


def simulate(spec,x):
    valid(spec)
    w=np.asarray(x)
    check(w.ndim==2 and w.dtype.kind=='i' and 0<=w.min() and w.max()<30,'word')
    mode,p=spec
    if mode<2:
        gap=mode+1
        out=np.zeros(w.shape,dtype='u1')
        out[:,gap:]=w[:,gap:]==w[:,:-gap]
        return out
    return orders(mode,np.array([p]),w)[0]


@lru_cache(maxsize=1)
def orbits():
    actions=np.array([[INDEX[v[a],v[b]] for a,b in ARCS] for v in permutations(range(6))])
    all_actions=np.concatenate([actions,TRANSPOSE[actions]])
    check(len(np.unique(all_actions,axis=0))==1440,'faithful')
    moved=(all_actions!=np.arange(30)).sum(1)
    check(moved[1:720].min()==18 and moved[720:].min()==24,'action support')
    return all_actions


def align(s,t):
    """Return maximal matching assignments, within item names and allowing reversal."""
    if min(s[0],t[0])<2:
        return -1,-1
    agreement=(orbits()[:,s[1]]==t[1]).sum(1)
    return int(agreement[:720].max()),int(agreement[720:].max())


def equivalent(s,t):
    if s[0]!=t[0]:
        return False
    if s[0]<2:
        return True
    if s[0]==4:
        return np.array_equal(*(np.argsort(p)[TRANSPOSE[p]] for _,p in (s,t)))
    same,reverse=align(s,t)
    return same==30 or (s[0]==2 and reverse==30)


def triangles(p):
    keys=np.argsort(p).tolist()
    return {tuple(sorted((keys[INDEX[i,j]],keys[INDEX[j,k]],keys[INDEX[k,i]])))
            for i,j,k in permutations(range(6),3)}


def separator(s,t):
    """A shortest distinguishing prefix, or None exactly for behavioral equivalence."""
    if min(s[0],t[0])<2:
        if s[0]==t[0]:
            return None
        if min(s[0],t[0])==0:
            return [0,0]
        keys=(s if s[0]>=2 else t)[1]
        return [0,keys.index(int(TRANSPOSE[keys[0]]))]
    inv=[]
    for mode,p in (s,t):
        inv.append(np.argsort(p)[TRANSPOSE[p]])
    delta=np.flatnonzero(inv[0]!=inv[1])
    if len(delta):
        i=int(delta[0])
        return [i,int(inv[0][i])]
    if s[0]%2!=t[0]%2:
        return [0,int(inv[0][0]),0]
    if s[0]!=t[0]:
        return list(min(triangles((s if s[0]<4 else t)[1])))
    if s[0]>=4:
        if equivalent(s,t):
            return None
        for i,j in combinations(range(30),2):
            if len({ARCS[p[i]][1]==ARCS[p[j]][1] for _,p in (s,t)})==2:
                return [i,j,int(inv[0][i]),int(inv[0][j])]
        raise ValueError('unresolved incoming classes')
    different=triangles(s[1])^triangles(t[1])
    if different:
        return list(min(different))
    if equivalent(s,t):
        return None
    check(s[0]==3 and align(s,t)[1]==30,'cycle reconstruction')
    key=np.argsort(s[1]).tolist()
    return [key[INDEX[u,v]] for u,v in ((0,1),(1,2),(2,0),(0,1))]


def local(spec):
    mode,p=spec
    layouts=np.broadcast_to(p,(len(SWAPS),30)).copy()
    for j,(a,b) in enumerate(SWAPS[1:],1):
        layouts[j,a],layouts[j,b]=p[b],p[a]
    if mode==3:
        layouts=np.concatenate((layouts,TRANSPOSE[layouts]))
    return layouts


@lru_cache(maxsize=4)
def masses(bits):
    """Numerators for the likelihood with a fair, unknown constant polarity."""
    return [9**e+9**(bits-e) for e in range(bits+1)]


def evidence(spec,h,t):
    """Evaluator only. Compare the true dictionary to its one-swap neighbors."""
    mode,p=spec
    layouts=local(spec)
    truth=simulate(spec,future(t['g']))
    word=np.array(t['x'])
    raw=orders(mode,layouts,word)
    observed=np.array(t['y'])
    out={}
    for n in (16,32):
        a=raw[:,:n]
        size=n*24
        direct=(a!=observed[:n]).sum((1,2))
        error=np.minimum(direct,size-direct)
        likelihood=masses(size)
        gap=(a!=a[0]).sum((1,2))
        check(np.array_equal(raw[0]^h^noise(t['g']),observed),'noise')
        candidates=range(1,len(layouts))
        j=min(candidates,key=lambda i:(error[i],gap[i],i))
        alt=[mode,layouts[j].tolist()]
        probe=separator(spec,alt)
        check(probe and len(probe)<=4 and not equivalent(spec,alt),'alias')
        test=[probe+[0]*(24-len(probe))]
        where=np.flatnonzero((simulate(spec,test)!=simulate(alt,test))[0])
        check(len(where) and where[0]==len(probe)-1,'separator')
        predictions=simulate(alt,future(t['g']))
        weight=likelihood[direct[0]]
        total=sum(likelihood[i] for i in direct)
        e=error[1:]
        out[str(n)]=dict(classes=len(layouts),installed_errors=int(error[0]),
                    mass_upper=weight/total,other_lower=(total-weight)/total,
                    better=int((e<error[0]).sum()),equal=int((e==error[0]).sum()),
                    identical_clean=int((gap[1:]==0).sum()),nearest_clean=int(gap[1:].min()),
                    alternative_index=int(j),swap=SWAPS[j%len(SWAPS)],reversed=bool(j>=len(SWAPS)),
                    errors=int(error[j]),disagreements=int(gap[j]),separator=probe,
                    changed_goals=int((predictions!=truth).sum()))
        exact=np.flatnonzero(gap[1:]==0)+1
        if len(exact):
            i=int(exact[0])
            other=[mode,layouts[i].tolist()]
            w=separator(spec,other)
            diff=int((simulate(other,future(t['g']))!=truth).sum())
            check(w and np.array_equal(simulate(other,word[:n]),a[0]),'identical evidence')
            out[str(n)]['clean_pair']=dict(swap=SWAPS[i%len(SWAPS)],reversed=bool(i>=len(SWAPS)),
                separator=w,changed_goals=diff,pair_ceiling=1-diff/(2*truth.size))
    return out


def diagnosis(root,buyers):
    orbits()
    data={}
    for buyer in buyers:
        cases={}
        for t in read(root,'buy-'+buyer):
            if t['k'] in LAWS[-2:]:
                spec,flip=draw(t['g'],t['k'])
                cases[f"{t['g']}/{t['k']}"]=evidence(spec,flip,t)
        data[buyer]=cases
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--buyers',nargs='+',required=True)
    args=p.parse_args()
    print(canonical(diagnosis(args.root,args.buyers)).decode())
