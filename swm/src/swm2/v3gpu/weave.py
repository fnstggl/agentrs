"""Learn which operand position accepts a subprogram from input/output pairs.

All ordered binary trees up to four instructions. Score every wiring once.
Only the surviving wirings earn extra coarse parameter proposals. No tree
identity, mapping between namespaces or preferred input order is observed.
"""
import itertools
from functools import lru_cache
from dataclasses import dataclass
import torch
from . import assembly as A, combine as C, conventions as CV, edit_basis as E


def trees(leaves):
    if len(leaves)==1:
        yield leaves[0]
        return
    for i in range(1,len(leaves)):
        for u in trees(leaves[:i]):
            for v in trees(leaves[i:]):
                for op in (0,1):
                    yield (op,u,v)


@lru_cache(None)
def catalogue(d,depths):
    plans=[]
    bindings=[]
    counts=[]
    for n in depths:
        if not 2<=n<=min(5,d):
            raise ValueError("tree size")
        for tree in trees(tuple(range(n))):
            # Record edge counts once per template. Keep all bindings.
            freq=torch.zeros(2,2,2)
            def walk(t):
                if isinstance(t,int):
                    return
                for side,c in enumerate(t[1:]):
                    if isinstance(c,tuple):
                        freq[t[0],c[0],side]+=1
                        walk(c)
            walk(tree)
            for cols in itertools.permutations(range(d),n):
                seq=[]
                def bind(t):
                    if isinstance(t,int):
                        return cols[t],cols[t]
                    a,u=bind(t[1])
                    b,v=bind(t[2])
                    seq.append((t[0],a,b))
                    return d+len(seq)-1,(t[0],u,v)
                bindings.append(bind(tree)[1])
                plans.append(seq+[(2,0,0)]*(max(3,max(depths)-1)-len(seq)))
                counts.append(freq)
    # The two instruction outputs have independent global sign conventions.
    sign=torch.tensor([[1.,1.],[-1.,1.],[1.,-1.],[-1.,-1.]])
    return (torch.tensor(plans).repeat(4,1,1),tuple(bindings),
            torch.stack(counts).flatten(1).repeat(4,1),
            sign.repeat_interleave(len(plans),dim=0))


def evaluate(bank,x,delta,cat,ix=None):
    plans,_,_,sign=cat
    if ix is not None:
        plans=plans[ix]
        sign=sign[ix]
    gate=E.move(bank[1],delta)
    cols=x.T.expand(len(delta),len(plans),-1,-1)
    ids=torch.arange(len(plans))
    for slot in plans.transpose(0,1):
        k,i,j=slot.T
        u,v=cols[:,ids,i],cols[:,ids,j]
        val=torch.where(k[:,None]==0,A.step(bank[0],u,v)*sign[:,0,None],
                        torch.where(k[:,None]==1,A.step(gate,u,v)*sign[:,1,None],cols[:,:,-1]))
        cols=torch.cat([cols,val[:,:,None]],2)
    return cols[:,:,-1]


@dataclass(frozen=True)
class Routing:
    counts: torch.Tensor

    @classmethod
    def empty(cls):
        return cls(torch.zeros(2,2,2))

    @torch.no_grad()
    def observe(self,bank,x,y):
        cat=catalogue(x.shape[1],(3,))
        scores=A.fit(evaluate(bank,x,E.universal(),cat),y,.03)[0]
        temp=max(.005,1.6*float(scores.min())/(len(y)-2))
        mass=(-scores.flatten()/temp).softmax(0).view_as(scores).sum(0)
        return Routing(self.counts+(mass@cat[2]).reshape(2,2,2)),scores.numel()

    def prepare(self,bank,d):
        cat=catalogue(d,(2,3,4))
        if d!=5:
            raise ValueError("screening budget is set for five inputs")
        t=self.counts+.5
        bias=cat[2]@(2*t/t.sum(2,keepdim=True)).log().flatten()
        center=(bank[0],E.move(bank[1],E.universal()[:1]))
        def emit(j):
            bits,i=divmod(j,len(cat[1]))
            return C.Program(cat[1][i],CV.signs(center,bits),.03)
        def screen(x,y):
            moves=E.universal()
            initial=A.fit(evaluate(bank,x,moves[:1],cat)[0],y,.03)[0]
            temp=max(.005,1.6*float(initial.min())/(len(y)-2))
            ids=(initial-temp*bias).topk(6720,largest=False).indices
            extra=A.fit(evaluate(bank,x,moves[1:],cat,ids),y,.03)[0]
            initial[ids]=torch.minimum(initial[ids],extra.amin(0))
            return initial,initial.numel()+extra.numel()
        return screen,emit,bias


@dataclass(frozen=True)
class Restart(Routing):
    """Trade two interactive screens for six views on every graph at once."""
    def prepare(self,bank,d):
        _,emit,bias=super().prepare(bank,d)
        cat=catalogue(d,(2,3,4))
        def screen(x,y):
            scores=[]
            for move in E.universal()[1:]:
                scores.append(A.fit(evaluate(bank,x,move[None],cat)[0],y,.03)[0])
            return torch.stack(scores).amin(0),sum(len(z) for z in scores)
        return screen,emit,bias


class Quantiles:
    def __init__(self,n=8):
        self.n=n

    def __call__(self,offers,programs,ops,a,b,prob,pred,winner):
        from .compact import Council
        idx=torch.searchsorted(prob.cumsum(0),(torch.arange(self.n)+.5)/self.n)
        out=[]
        for j in idx.clamp(max=len(prob)-1).tolist():
            i,q=divmod(j,len(ops.weights))
            base=programs[i]
            op=CV.Oriented(ops.take(q),base.ops[1].sign)
            out.append(C.Program(base.tree,(base.ops[0],op),base.ridge))
        return Council(tuple(out))
