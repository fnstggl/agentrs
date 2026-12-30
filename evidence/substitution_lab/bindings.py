"""Bind previously unseen actions to paths through inferred control states."""
from .induction import compile_actions
from itertools import permutations,combinations
from collections import Counter
from time import process_time_ns as clock
import numpy as np
from lab.merge_transducer import predict

def catalog(m,depth=4):
    paths=compile_actions(m,max(2,depth))
    ids={}
    code={w:ids.setdefault(h,len(ids)) for w,h in paths.items()}
    return np.array(list(ids),np.int16),np.array(m['Y'],np.int8),code

def search(model,rows,old,depth=4):
    # Condition a factorized binding distribution, expanding the two
    # high-arity variables only where needed. Never access the donor API.
    T,Y,P=model
    work=Counter()
    z=next(i for i in range(6) if old[0][i][0]==0)
    known=set(x for w,y in rows[:8] for x in w)-{z}
    if len(known)!=1:raise ValueError('setup')
    u=known.pop()
    free=sorted(set(range(6))-{u,z})
    weights=Counter()
    signatures={}
    group=[]
    for x,s in permutations(range(5),2):
        proto=[-1]*6
        proto[u]=P[x,]
        proto[z]=P[s,x]
        valid=True
        for w,y in rows[:8]:
            q=0
            for a,b in zip(w,y):
                work['setup']+=1
                q=T[proto[a],q]
                if Y[q]!=b:
                    valid=False;break
            if not valid:break
        if not valid:continue
        for j,k in permutations(sorted(set(range(5))-{x,s}),2):
            mask={(x,),(s,x),(j,),(k,)}
            # All remaining short paths excluding duplicate *words*.
            sig=Counter(v for w,v in P.items() if 0<len(w)<=depth and (depth==1 or w not in mask))
            group.append((proto,P[j,],P[k,],sig))
    # For each possible pair of macro positions, group equivalent
    # primitive placements. Conditionally count the remaining paths.
    for a,b in combinations(free,2):
        c,d=sorted(set(free)-{a,b})
        F=[];mass=[]
        for proto,j,k,sig in group:
            h=proto.copy();h[c],h[d]=j,k
            F.append(h)
            mass.append([sig[i] for i in range(len(T))])
        if not F:continue
        M=np.array(mass,np.int64)
        F=np.array(F,np.int16)
        live=np.arange(len(F))
        layouts=F.copy()
        pending={a,b}
        for w,y in rows[8:]:
            q=np.zeros(len(live),np.int16)
            for key,target in zip(w,y):
                if key in pending:
                    pending.remove(key)
                    idx,values=np.nonzero(M[live])
                    layouts=layouts[idx]
                    layouts[:,key]=values
                    q=q[idx];live=live[idx]
                    work['expanded']+=len(q)
                work['steps']+=len(q)
                q=T[layouts[:,key],q]
                valid=Y[q]==target
                if not valid.all():
                    work['rejected']+=int(len(q)-valid.sum())
                    q=q[valid];live=live[valid];layouts=layouts[valid]
                if not len(q):break
            if not len(live):break
        for key in pending:
            idx,values=np.nonzero(M[live])
            layouts=layouts[idx];layouts[:,key]=values;live=live[idx]
        if not len(live):continue
        left,right=layouts[:,a],layouts[:,b]
        count=M[live,left]*(M[live,right]-((left==right) if depth>1 else 0))
        for h,v in zip(layouts,count):
            if v:weights[tuple(map(int,h))]+=int(v)
    work['survivors']=len(weights)
    return weights,work

def bank(models,rows,old,depth=4):
    bill=Counter()
    live=[]
    for j,m in enumerate(models):
        weights,cost=search(m,rows,old,depth)
        bill.update(cost)
        if len(weights):live.extend((j,k,v) for k,v in weights.items())
    return sorted(live),bill

def prune(models,live,records,bill):
    if not live:return []
    output=[]
    for j,(T,Y,_) in enumerate(models):
        source=[r for r in live if r[0]==j]
        if not source:continue
        H=np.array([r[1] for r in source])
        idx=np.arange(len(H))
        for w,y in records:
            q=np.zeros(len(idx),int)
            for a,z in zip(w,y):
                q=T[H[idx,a],q]
                bill['steps']+=len(q)
                ok=Y[q]==z
                idx=idx[ok];q=q[ok]
                if not len(idx):break
            if not len(idx):break
        output.extend(source[i] for i in idx)
    bill['rejected']+=len(live)-len(output)
    return output

def table(models,entry):
    j,h,_=entry
    T,Y,_=models[j]
    return [[(int(Y[k]),int(k)) for k in row] for row in T[list(h)].T]

def pick(models,live,rows,old,backup):
    for z in (0,1):
        g=[[(y^z,q) for y,q in row] for row in old]
        if all(predict(g,w)==list(y) for w,y in rows):return g,'old'
    if not live:return backup,'merge'
    # Choose a single binding from the largest prior mass.
    winner=min(live,key=lambda t:(-t[2],t[0],t[1]))
    return table(models,winner),winner
