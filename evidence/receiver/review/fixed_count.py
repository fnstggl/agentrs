"""Exact ambiguity of the fixed probe tape. No sampled devices or labels."""
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
if __package__:
    from . import count_receiver as core
    from .fixed import POINTS,fixed,context_pair
else:
    import count_receiver as core
    from fixed import POINTS,fixed,context_pair

N=26880
U=1<<14
X=np.array(POINTS[:14])
Z=X^31
V=(Z&3)+((Z>>5)<<2)+(((Z>>2)&7)<<5)
WEIGHTS=1<<np.arange(14)
ORDER=core.FREE+core.BOUND
LABELS=np.array([[(p>>i)&1 for i in range(8)] for p in X])


def alphabet(g):
    def marked(c):
        i,j,a,b=c
        return sorted(((i,a),(j,b)),key=lambda z:z[0] in core.BOUND)
    clauses=sorted(g,key=lambda z:sum(k in core.BOUND for k in z[:2]))
    free=[item for c in clauses for item in marked(c)]
    used={k for k,_ in free}
    return free+[(k,0) for k in ORDER if k not in used]


def project(rep,target):
    src,dst=alphabet(rep),alphabet(target)
    mapping={i:(ORDER.index(j),a^b) for (i,a),(j,b) in zip(src,dst,strict=True)}
    perm,flip=zip(*(mapping[i] for i in ORDER))
    core.check(sorted(perm[:5])==list(range(5)) and sorted(perm[5:])==[5,6,7],'slice permutation')
    return (LABELS[:,perm]^flip)@(1<<np.arange(8))


def duplicates(a,guards,T):
    states={}
    for mode in (0,1):
        for j,d in enumerate(guards):
            key=core.behavior(a,d,mode)
            if key not in states:
                states[key]=[0,j,mode]
            states[key][0]+=1
    mass,idx,mode=map(np.array,zip(*(item for item in states.values() if item[0]>1)))
    return T[idx],mode[:,None],mass


def probes(device):
    """The 14 fork branches call only A(x), A(v), A(z), D(x) and D(z)."""
    open_guard=device[:,X]
    direct=device[:,POINTS]@(1<<np.arange(16))
    known=direct+((open_guard & device[:,V])@WEIGHTS<<16)
    mask=((1-open_guard)&device[:,Z])@WEIGHTS
    return direct,known,mask,open_guard@WEIGHTS,(open_guard&device[:,Z])@WEIGHTS


def brief(numerators,distribution):
    total=2*N*N
    core.check(sum(distribution.values())==total,'count conservation')
    lattice=sorted(distribution)
    quantiles=[]
    for pct in (0,5,50,95,100):
        amount=0
        for k in lattice:
            amount+=100*distribution[k]
            if amount>=pct*total:
                quantiles.append(k)
                break
    return dict(numerators,remaining_functions=quantiles,
                required_extra=(quantiles[-1]-1).bit_length())


def run():
    core.check(json.loads(Path(__file__).with_name('probes.json').read_bytes())==fixed(),'purchases')
    guards=core.make_guards()
    names=list(guards.values())
    T=np.unpackbits(np.array(list(guards),dtype='<u4').view('u1'),axis=1,bitorder='little')
    direct,known,mask,latch,recheck=probes(T)
    early=defaultdict(list)
    late=defaultdict(list)
    shapes={}
    for j,(a,g) in enumerate(guards.items()):
        early[direct[j]&(U-1)].append(j)
        late[known[j]].append(j)
        key=core.shape(g)
        if key not in shapes:
            shapes[key]=(j,*duplicates(a,guards,T))
    dist0,dist1=Counter(),Counter()
    pre=Counter(transcripts=len(early),best_approval=2*N*len(early),best_mode=N*N,twin_equal=N*N)
    for indexes in early.values():
        groups=[shapes[core.shape(names[j])][-1] for j in indexes]
        count=sum(2*N-int((m-1).sum()) for m in groups)
        dist0[count]+=2*N*len(indexes)
        pre['best_function']+=max(int(arr.max()) for arr in groups)
        pre['unique_approval']+=int(len(indexes)==1)*2*N

    @lru_cache(None)
    def projected(k):
        a=np.bincount(latch&k,minlength=U)
        b=np.bincount(recheck&k,minlength=U)
        i=np.flatnonzero(a+b)
        return i,a[i],b[i],int(np.sum(((latch^recheck)&k)==0))

    post=Counter()
    mass=np.zeros((2,U),np.int64)
    largest=np.zeros(U,np.int64)
    peak=np.ones(U,np.int64)
    extras=np.zeros(U,np.int64)
    for indexes in late.values():
        touched=[]
        for j in indexes:
            k=mask[j]
            i,a,b,t=projected(k)
            post['twin_equal']+=t
            touched.append(i)
            mass[0,i]+=a
            mass[1,i]+=b
            largest[i]=np.maximum(largest[i],a+b)
            r,signals,mode,weight=shapes[core.shape(names[j])]
            cols=project(names[r],names[j])
            core.check(np.array_equal(T[r,cols],T[j,X]) and np.array_equal(T[r,cols^31],T[j,Z]),
                       'representative agreement')
            # Every repeated full class maps onto one denied-branch suffix.
            signature=((signals[:,cols] & ((1-mode)|signals[:,cols^31]))@WEIGHTS)&k
            np.add.at(extras,signature,weight-1)
            np.maximum.at(peak,signature,weight)
        i=touched[0] if len(touched)==1 else np.unique(np.concatenate(touched))
        total=mass[:,i].sum(axis=0)
        counts=total-extras[i]
        core.check((counts>0).all() and np.all(peak[i]<=total),'function mass')
        post.update(transcripts=len(i),best_function=int(peak[i].sum()),best_approval=int(largest[i].sum()),
                    best_mode=int(mass[:,i].max(axis=0).sum()),
                    unique_approval=int(total[largest[i]==total].sum()),
                    unique_mode=int(total[mass[:,i].min(axis=0)==0].sum()),
                    unique_function=int(total[counts==1].sum()))
        for n,v in zip(counts.tolist(),total.tolist(),strict=True):
            dist1[n]+=v
        mass[:,i]=0
        largest[i]=0
        peak[i]=1
        extras[i]=0
    core.check(not extras.any() and (peak==1).all(),'projected groups')
    return dict(function_mass=2*N*N,twin_pairs=N*N,early=brief(pre,dist0),late=brief(post,dist1),
                partial_groups=len(late),partial_identified=sum(len(s)==1 for s in late.values()))


if __name__=='__main__':
    print(json.dumps(run(),separators=(',',':'),sort_keys=True))
