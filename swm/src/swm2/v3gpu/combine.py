"""Induce a tree from a memory of learned instructions, with paid experiments."""
import itertools
from dataclasses import dataclass
from functools import lru_cache

import torch

from . import assembly as A


@dataclass(frozen=True)
class Search:
    shapes: tuple=('pair','left3','left4','balanced')
    mixed: bool=True
    active: bool=True
    forced: tuple=()
    stop: bool=False
    ridge: float=.03
    temper: float=1.
    controller: object=None


@dataclass(frozen=True)
class Program:
    tree: tuple
    ops: tuple
    ridge: float


def calc(op,a,b):
    return A.step(op,a[None],b[None])[0]


def evaluate(P,X):
    def visit(t):
        if isinstance(t,int):
            return X[:,t]
        op,u,v=t
        return calc(P.ops[op],visit(u),visit(v))
    return visit(P.tree)


def deploy(P,h,query):
    _,a,b=A.fit(evaluate(P,h.X),h.y,P.ridge)
    return a*evaluate(P,query)+b


SHAPES={'pair':(0,1),'left3':((0,1),2),'left4':(((0,1),2),3),'balanced':((0,1),(2,3))}


@lru_cache(None)
def specs(d,n,shapes,mixed):
    out=[]
    for shape in shapes:
        def count(t):
            return 1 if isinstance(t,int) else count(t[0])+count(t[1])
        arity=count(SHAPES[shape])
        if arity>d:
            continue
        g=A.graphs(d,arity)
        for names in itertools.product(range(n),repeat=arity-1):
            if not mixed and len(set(names))!=1:
                continue
            ids=iter(names)
            def emit(t):
                return t if isinstance(t,int) else (next(ids),emit(t[0]),emit(t[1]))
            out.append((emit(SHAPES[shape]),g))
    return out


def compile_all(ops,X,policy):
    # Each descriptor stands for all input permutations of one tree.
    D=specs(X.shape[1],len(ops),policy.shapes,policy.mixed)
    z=[]
    def visit(t,g):
        if isinstance(t,int):
            return X.T[g[:,t]]
        op,u,v=t
        return calc(ops[op],visit(u,g),visit(v,g))
    for t,g in D:
        z.append(visit(t,g))
    return D,torch.cat(z)


def write(D,ops,ridge,i):
    for t,g in D:
        if i<len(g):
            names=g[i].tolist()
            def bind(t):
                return names[t] if isinstance(t,int) else (t[0],bind(t[1]),bind(t[2]))
            return Program(bind(t),ops,ridge)
        i-=len(g)
    raise IndexError(i)


@torch.no_grad()
def run(ops,h,policy,budget):
    if hasattr(policy,"policies"):
        if not policy.policies or len(policy.policies)!=len(policy.settings) or any(p!=policy.policies[0] for p in policy.policies):
            raise ValueError("inconsistent alternatives")
    check_policy=policy.policies[0] if hasattr(policy,"policies") else policy
    if budget<0 or budget>len(h.offers) or (check_policy.forced and len(check_policy.forced)!=budget):
        raise ValueError("bad budget")
    context=torch.cat((h.X,h.offers))
    if hasattr(policy,'settings'):
        views=[compile_all(option,context,p) for option,p in zip(policy.settings,policy.policies)]
        Z=torch.cat([z for _,z in views])
        if len(set(len(z) for _,z in views))!=1:
            raise ValueError('all views must share the grammar')
        def emit(j,policy=policy):
            k,idx=divmod(j,len(views[0][1]))
            return write(views[k][0],policy.settings[k],policy.policies[k].ridge,idx)
        policy=policy.policies[0]
    else:
        D,Z=compile_all(ops,context,policy)
        def emit(j,policy=policy):
            return write(D,ops,policy.ridge,j)
    past,offers=Z.split((len(h.y),len(h.offers)),1)
    used=torch.zeros(len(h.offers),dtype=torch.bool)
    trace=[]
    for k in range(budget+1):
        loss,a,b=A.fit(past,h.y,policy.ridge)
        j=int(loss.argmin())
        P=emit(j)
        if k==budget:
            break
        temp=policy.temper*max(.006,1.8*float(loss[j])/(len(h.y)-2))
        prob=torch.softmax(-loss/temp,0)
        yhat=a*offers+b
        mu=prob@yhat
        sigma=(prob@yhat.square()-mu.square()).masked_fill(used,-torch.inf)
        if policy.controller is not None:
            # Only pre-purchase evidence. Neither the host nor the offers'
            # hidden replies, query distribution or task generator are accessible.
            alive=~used
            best=loss[j]
            nearest=torch.topk(loss,min(8,len(loss)),largest=False).values
            residual=(a[j]*past[j]+b[j]-h.y).abs()
            signal=[k,float(sigma[alive].max()),float(sigma[alive].mean()),
                    float(best/len(h.y)),float(prob[j]),float(prob.square().sum()),
                    float(nearest[-1]-best),float((mu[alive]-yhat[j,alive]).square().mean()),
                    float(a[j].abs().item()),float(h.y.std()),float(residual.max()),
                    float(residual.mean()),abs(trace[-1]['error']) if trace else 0.,
                    float((yhat[j,alive]-h.y.mean()).abs().max())]
            if policy.controller(signal):
                break
        if policy.stop and k>=4 and float(sigma.max())<.001 and float(loss[j])/len(h.y)<.006:
            break
        row=policy.forced[k] if policy.forced else int(sigma.argmax()) if policy.active else k
        if not 0<=row<len(h.offers) or used[row]:
            raise ValueError("invalid offer")
        trace.append(dict(before=P,row=row,forecast=float(yhat[j,row]),alternative=float(mu[row]),
                          variance=float(sigma[row]),p=float(prob[j])))
        used[row]=True
        reply=h.buy(row)
        trace[-1]['error']=float(yhat[j,row]-reply)
        past=torch.cat([past,offers[:,row:row+1]],1)
    torch.testing.assert_close(evaluate(P,h.X),past[j],rtol=2e-5,atol=2e-6)
    return P,trace,dict(proposals=len(Z),fits=(len(trace)+1)*len(Z))
