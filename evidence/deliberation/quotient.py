"""Learn which states can share an address, then probe holes in that partition."""
from collections import Counter
import numpy as np
from memory import B,D,X,branch,apply,execute
from induction import induce,predict,train
from experiment import challenge
from exact import solve

def bits(v):
    return int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little')
def ids(b):
    while b:
        r=b&-b
        yield r.bit_length()-1
        b^=r

# Only field identities are supplied. Construct all projection masks and their
# separating constraints, not a table of keys, target functions or branch labels.
legal=[bits((X&i)!=0) for i in X]
cost=[bits(B.sum(1)==i) for i in range(D+1)]
class Space:
    def __init__(self):
        self.live=(1<<len(X))-1
        self.old=[set(),set()]
        self.constraints=set()
        self.checks=0
    def update(self,x,y):
        for q,v in zip(x.tolist(),y.tolist()):
            if q in self.old[v]:
                continue
            for a in self.old[1-v]:
                d=q^a
                self.checks+=1
                if d not in self.constraints:
                    self.live &= legal[d]
                    self.constraints.add(d)
            self.old[v].add(q)
        if not self.live:
            raise ValueError('inconsistent key observations')
        m=next(c&self.live for c in cost if c&self.live)
        return list(ids(m))

def rename(t,bind):
    if isinstance(t,int):
        return t
    return branch(bind[t[0]],rename(t[1],bind),rename(t[2],bind))

def compile_key(m,x,y,model=None,ledger=None,exact=False):
    # Project evidence before proposing edges. The exported graph only uses
    # ordinary conditional instructions over sensor bits.
    u,idx=np.unique(x&m,return_index=True)
    v=y[idx]
    if exact:
        return solve(u,v,ledger)
    return induce(u,v,model,ledger=ledger)

def hole(m,x,rng):
    # Pick distinct untested classes, then vary all omitted fields.
    u=X[(X&m)==X]
    q=np.setdiff1d(u,x&m)
    q=rng.permutation(q)[:7]
    if len(q)<7:
        q=np.r_[q,rng.choice(u,7-len(q))]
    return q|(rng.integers(len(X),size=7)&~int(m))

def design(ms,x,y,rng):
    # No fixed number of relevant dimensions. Build candidate interventions
    # from competing partitions and explicitly search for a contradiction.
    pool=rng.permutation(ms)[:12].tolist()
    words=[]
    for _ in range(2):
        words.append(rng.choice(X,7,replace=False))
    for _ in range(2):
        a=rng.choice(x)
        words.append(a^(1<<rng.choice(D,7,replace=False)))
    for i in range(4):
        words.append(hole(pool[i%len(pool)],x,rng))
    for i in range(4):
        # Select two examples with opposite addresses. Mutate one field at a
        # time between them, or attack an untested coordinate on agreement.
        if y.max()==0:
            a=rng.choice(X)
            words.append(a^(1<<rng.choice(D,7,replace=False)))
        else:
            a,b=int(rng.choice(x[y==0])),int(rng.choice(x[y==1]))
            flips=rng.permutation(list(ids(a^b)))
            path=[a]
            for j in flips:
                path.append(path[-1]^(1<<int(j)))
            if len(path)<7:
                path.extend(rng.choice(X,7-len(path)).tolist())
            words.append(rng.choice(path,7,replace=False))
    return np.column_stack((np.zeros(len(words),int),words)),pool

def describe(menu,ms,x,y,body,sign):
    # Candidate cover and full counterfactual readout predictions for all offers.
    fresh=[]
    rivals=[]
    for m in ms:
        occ=np.zeros(len(X),bool)
        occ[x&m]=True
        rows=menu&m
        fresh.append([len(np.unique(w[~occ[w]])) for w in rows])
        t=compile_key(m,x,y)
        rivals.append(t)
        if not occ[rows].all():
            missing=int(rows[~occ[rows]][0])
            new=1-int(apply(t,np.array([missing]))[0])
            for j in ids(m):
                new=branch(j,t,new) if missing&(1<<j) else branch(j,new,t)
            rivals.append(new)
    if len(rivals)==1:
        for i in range(D):
            rivals.append(challenge(x,rivals[0],np.random.default_rng(111+i)))
    rivals=list(dict.fromkeys(rivals))
    # Restrict eager forecasts to the actual candidate streams.
    forecasts=np.array([sign*execute(body,apply(t,menu)) for t in rivals])
    variance=(forecasts!=forecasts[:1]).mean((0,2))
    split=np.array([len(set(map(tuple,t))) for t in forecasts.transpose(1,0,2)])
    fields=B[menu[:,1:]].mean(1)
    cover=np.array(fresh)
    bias=np.full(len(menu),1.)
    direct=np.column_stack(((fields*(1-fields)).mean(1),bias*len(x),
        (~np.isin(menu[:,1:],x)).sum(1)))
    features=np.column_stack((direct,cover.min(0),cover.mean(0),cover.max(0),
        bias*B[ms[0]].sum(),bias*len(ms),variance,split,
        bias*len(np.unique(x&ms[0]))/(1<<int(B[ms[0]].sum()))))
    return features,forecasts,rivals

def concept(rng):
    # Stochastic recursive tests. No window queries or target predicates in practice.
    def draw(cols):
        if len(cols)==0 or rng.random()<.22:
            return int(rng.integers(2))
        j=cols[0]
        return branch(j,draw(rng.permutation(cols[1:])),draw(rng.permutation(cols[1:])))
    t=draw(rng.permutation(D)[:int(rng.integers(2,D))])
    a=apply(t,X)
    return a^a[0]

def tuition(count):
    rng=np.random.default_rng(63312)
    f=[]
    target=[]
    ledger=Counter()
    for i in range(count):
        z=concept(rng)
        x=np.unique(np.r_[0,rng.choice(X,7*(i%8),replace=False)])
        y=z[x]
        masks=Space().update(x,y)
        menu,s=design(masks,x,y,rng)
        a,_,_=describe(menu,s,x,y,('x','s'),1)
        hold=np.setdiff1d(X,np.r_[menu.ravel(),x])
        # Compare refitted program performance to a passive stream.
        vals=[]
        for w in menu:
            u=np.union1d(w,x)
            m=Space().update(u,z[u])[0]
            t=compile_key(m,u,z[u],ledger=ledger)
            vals.append(float((apply(t,hold)==z[hold]).mean()))
        target.extend(vals-np.mean(vals[:2]))
        f.extend(a)
    f=np.asarray(f)
    return train(f,target,177),train(f[:,:3],target,178),dict(ledger)
