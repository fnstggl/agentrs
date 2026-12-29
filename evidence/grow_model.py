"""Induce sequence rewrites from a small observed transition graph. No
access to simulator parameters, score targets, or test installation ID.
"""
from itertools import product,permutations
from functools import lru_cache
from word_mine import explore
import numpy as np


@lru_cache(None)
def codes(k,n):
    return tuple(w for length in range(n+1) for w in product(range(k),repeat=length))


def access(t):
    # Search for the smallest command vocabulary whose shortest paths
    # label all observed states as a complete prefix tree.
    from itertools import combinations
    for k in range(1,5):
        for alphabet in combinations(range(4),k):
            seen={0:()}
            queue=[0]
            for i in queue:
                for j,a in enumerate(alphabet):
                    dest=t[i][a]
                    if dest not in seen:
                        seen[dest]=seen[i]+(j,)
                        queue.append(dest)
            n=max(map(len,seen.values()))
            if len(seen)==len(t)==len(codes(k,n)) and n>0:
                return alphabet,n,tuple(seen[i] for i in range(len(t)))
    return None


def parts(x,k):
    return ((),x,x[::-1],x[1:],x[:-1],x[:1],x[-1:])+tuple((i,) for i in range(k))


def rewrite(x,k,n,program):
    i,j,policy=program
    a=parts(x,k)
    u=a[i]+a[j]
    if len(u)<=n:return u
    return (u[:n],u[-n:],x)[policy]


def encode(x,n,program):
    # A length test can hide the readout. Other states expose a position.
    mask,place=program
    if len(x)==n and mask==0 or len(x)==1 and mask==1:
        return (-1,)
    return (x[:1],x[-1:],x[1:2],x[-2:-1])[place]


def normalize(xs):
    ids={}
    return tuple(ids.setdefault(v,len(ids)) for v in xs)


@lru_cache(None)
def rules(k,n):
    return tuple(product(range(7+k),range(7+k),range(3)))


@lru_cache(None)
def solve(t,lamps):
    result=access(t)
    if result is None:return None
    alpha,n,paths=result
    k=len(alpha)
    # Alternatives still equivalent on this source can diverge later.
    acts=[]
    for a in range(4):
        expect=[paths[row[a]] for row in t]
        fits=[p for p in rules(k,n) if all(rewrite(x,k,n,p)==y for x,y in zip(paths,expect))]
        if not fits:return None
        acts.append(tuple(fits))
    obs=[p for p in product(range(3),range(4))
         if normalize(encode(x,n,p) for x in paths)==normalize(lamps)]
    if not obs:return None
    return k,n,tuple(acts),tuple(obs)


def learn(runs,seed):
    learned=set()
    cost=[]
    for i,run in enumerate(runs):
        t,log=explore(run,seed+i)
        if t is not None:
            shortest=[()]
            for j,row in enumerate(t):
                for a,v in enumerate(row):
                    if v==len(shortest):shortest.append(shortest[j]+(a,))
            obs=tuple(run(w)[-1] for w in shortest)
            log["actions"]+=sum(map(len,shortest))
            log["resets"]+=len(shortest)
            fit=solve(t,obs)
            if fit is not None:
                learned.add(fit)
        cost.append(log)
    return sorted(learned),cost


@lru_cache(None)
def expand(k,n,acts,obs):
    paths=codes(k,n)
    ids={w:i for i,w in enumerate(paths)}
    def command(p):
        return tuple(ids[rewrite(w,k,n,p)] for w in paths)
    options=[sorted({command(p) for p in choices}) for choices in acts]
    outputs=sorted({normalize(encode(w,n,p) for w in paths) for p in obs})
    return options,outputs


def variants(learned,depths,commit=False):
    found=set()
    for k,old,acts,obs in learned:
        for n in depths:
            opts,lamps=expand(k,n,acts,obs)
            if commit:
                # Shortest descriptions, breaking equal complexities in
                # lexicographic order, keep all compatible readout maps.
                def cost(p):
                    i,j,h=p
                    return (int(i>0)+int(j>0),p)
                reduced=tuple((min(v,key=cost),) for v in acts)
                opts,_=expand(k,n,reduced,obs)
            for columns in product(*opts):
                for y in lamps:
                    for perm in permutations(columns):
                        found.add((perm,y))
    return sorted(found)


@lru_cache(maxsize=16)
def compile_bank(learned,depths=(2,3,4,5),commit=False):
    blocks=[]
    for n in depths:
        forms=variants(learned,[n],commit)
        if forms:blocks.append(forms)
    if not blocks:return None
    total=sum(map(len,blocks))
    width=max(len(y) for block in blocks for _,y in block)
    trans=np.zeros((total,width,4),np.int16)
    groups=np.zeros((total,width),np.int8)
    pri=np.zeros(total)
    sizes=np.zeros(total,int)
    i=0
    for block in blocks:
        for cols,y in block:
            size=len(y)
            trans[i,:size]=np.asarray(cols).T
            groups[i,:size]=y
            sizes[i]=size
            pri[i]=1/len(block)
            i+=1
    return trans,groups,sizes,pri/pri.sum()
