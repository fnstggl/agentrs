"""Episodic structural induction over unnamed streams. Only reads a charged port."""
import numpy as np
from functools import lru_cache
from itertools import combinations
from lab.graph import Program
from . import discovery as d
from .program import pos, factor, value, rebind, leaves
from .experiment import terminal

pairs=tuple(combinations(range(6),2))

def relational(words):
    return np.stack([words[:,i]==words[:,j] for i,j in pairs],axis=1).astype(np.uint8)

def compile_tree(tree):
    """Generate only registers feeding used comparisons. 0..5 are time slots."""
    nodes=[['input'],['constant',0],['constant',1]]
    def add(op,*args):
        nodes.append([op,*args])
        return len(nodes)-1
    lag=5-min(min(pairs[i]) for i in leaves(tree))
    slots=[0]
    for i in range(lag):
        add('write',i,slots[-1])
        slots.append(add('read',i))
    @lru_cache(None)
    def lower(t):
        if type(t) is int:
            i,j=pairs[t]
            return add('select',add('compare',slots[5-i],slots[5-j]),2,1)
        a=lower(t[1])
        if t[0]=='!': return add('affine',a,-1,1)
        b=lower(t[2])
        if t[0]=='^': return add('select',add('compare',a,b),1,2)
        return add('select',add('compare',a,2),b,1) if t[0]=='&' else add('select',add('compare',a,2),2,b)
    out=lower(tree)
    if pos(tree)[1]:
        out=add('affine',out,-1,1)
    return Program(dict(initial=[0]*lag,nodes=nodes,out=out)).dump()

def build(s,ids,y):
    support,C,errors=s.bank(ids,y)
    k=s.k[support]
    lookup=s.sig[support]
    # Analogical prior on as-yet empty regions. The learned choice among
    # regions is trained on later predictive utility, not on true wiring.
    out,F,z=d.filled(s,support,C,None)
    n=np.arange(len(k))[:,None]
    valid=s.valid[support]
    known=C.sum(2)>0
    M=z[n,lookup]
    M[abs(M)<1e-7]=0
    H=out[n,lookup]
    masses=np.bincount((16*n+lookup).ravel(),minlength=len(n)*16).reshape(-1,16)
    reach=(masses>0)
    rate=(H.mean(1)-.5)**2
    miss=(~known&reach).sum(1)
    total=(~known*masses).sum(1)/s.n
    # Fraction of predictions which are forced by the transcript.
    info=np.column_stack([F,k==k.min(),rate,miss/16,total,reach.sum(1)/16,
                abs(np.mean(y)-.5)*np.ones(len(k)),np.abs(M).mean(1)])
    return support,out,info,M,H,errors

def train(N=1000):
    rng=np.random.default_rng(831)
    s=d.Space(d.cube(8))
    features=[]; returns=[]; cost=0
    for i in range(N):
        nx=rng.integers(1,3)
        ports=rng.choice(8,nx,replace=False)
        truth=rng.integers(2,size=2**nx)[s.X[:,ports]@(1<<np.arange(nx))]
        ids=rng.choice(s.n,int(rng.integers(6,26)),False)
        y=truth[ids]
        q=rng.choice(np.setdiff1d(np.arange(s.n),ids),32,False)
        r,out,F,M,H,_=build(s,ids,y)
        take=rng.choice(len(r),min(48,len(r)),False)
        rew=(H[take][:,q]==truth[q]).mean(1)
        features.append(F[take])
        returns.extend(rew)
        cost+=len(q)+len(ids)
    x=np.vstack(features)
    ys=np.asarray(returns)
    return (d.Network(x,ys,44,epochs=23),d.Network(x,rng.permutation(ys),44,epochs=23)),dict(
        lessons=N,purchases=cost,training_rows=len(ys))

def rank(s,a,net):
    r,out,F,M,H,_=a
    if net is None: return -.04*s.k[r]-.025*F[:,-4]
    return net(F)

def export(s,a,j):
    r,out=a[:2]
    ports=s.cols[r[int(j)]]
    return rebind(factor(out[j,:(1<<len(ports))],len(ports)),ports)

def votes(s,a,net):
    r,out,F,M,H,_=a
    score=rank(s,a,net)
    # One contribution per distinct forecast. No duplicate votes.
    _,cls=np.unique(np.ascontiguousarray(M).view('V'+str(M.strides[0])).ravel(),return_inverse=True)
    order=np.argsort(-score,kind='stable')
    keep=order[np.unique(cls[order],return_index=True)[1]]
    weights=np.exp(np.maximum(-40,16*(score[keep]-score.max())))
    return M[keep],weights/weights.sum(),int(score.argmax())

def query(s,a,net,used):
    M,w,best=votes(s,a,net)
    mean=w@M
    # Risk that the picked projection erases a distinction. Seek a
    # counterexample even if all the retained hard completions agree.
    curr=a[4][best]*2.-1.
    contradiction=(1-curr*mean)/2
    score=(1-mean**2)*.5+contradiction
    score[list(used)]=-np.inf
    choice=int(score.argmax())
    return choice,float(.5+.5*mean[choice])

class View:
    def __init__(self,words):
        x=relational(words)
        features,self.rep,self.rev=np.unique(x,axis=0,return_index=True,return_inverse=True)
        self.space=d.Space(features)
        self.all=x

def ask(view,first,read,net=None,chooser=query):
    ids=list(map(int,first))
    y=[read(i) for i in ids]
    trace=[]
    for t in range(8,32):
        seen=view.rev[ids]
        state=build(view.space,seen,y)
        j,p=chooser(view.space,state,net,set(seen))
        i=int(view.rep[j])
        if j in seen:raise ValueError("repeated orbit")
        trace.append([i,round(p,9),len(state[0])])
        ids.append(i)
        y.append(read(i))
    return ids,y,trace
