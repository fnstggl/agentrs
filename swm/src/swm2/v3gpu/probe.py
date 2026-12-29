"""Learning an uncertain shared split from measurements inside new tasks.

The host is the same buy-only interface as for graph induction. There are
no true coordinate names, operation IDs, teacher outputs or query results.
"""
from dataclasses import dataclass
import torch
from . import assembly as A, branch as B


@dataclass(frozen=True)
class Memory:
    surfaces: torch.Tensor
    evidence: torch.Tensor
    expert: B.Piece
    seen: int=0

    def mean(self):
        return self.evidence.softmax(0) @ self.surfaces

    def export(self):
        w=self.expert.weights.clone()
        w[0,:3]=self.mean()
        return B.Piece(w,400.)


def normalize(op):
    if not isinstance(op,B.Piece) or len(op.weights)!=1:
        raise ValueError('one learned conditional required')
    u=op.weights[0,:3]
    return u/u[1:].norm().clamp_min(.0001)


def start(op,seed,n=2048):
    """Perturb the direction and offset in normal coordinates at several scales."""
    base=normalize(op)
    z=torch.randn(n,2,generator=torch.Generator().manual_seed(seed))
    z*=torch.tensor([.003,.012,.04,.12])[torch.arange(n)%4,None]
    z[0]=0.
    d=z[:,1]+torch.atan2(base[2],base[1])
    return Memory(torch.stack((base[0]+z[:,0],d.cos(),d.sin()),1),torch.zeros(n),op)


@dataclass(frozen=True)
class Probe:
    kind: str='adaptive'
    forced: tuple=()
    draws: int=64


def features(w,x):
    return torch.cat((torch.ones_like(x[:,:1]),x),1), (x@w[4:6]+w[3]).tanh(), (x@w[7:9]+w[6]).tanh()


def response(surfaces,inputs):
    Q,l,r=inputs
    return torch.where(surfaces@Q.T>0,l,r)


def fits(z,y):
    """Log-like support score with bounded influence for missing structure."""
    _,a,b=A.fit(z,y,.002)
    error=(a*z+b-y).square()
    return -torch.log1p(error/.012).sum(1),a,b


@torch.no_grad()
def run(mem,h,policy,budget):
    if policy.kind not in ('adaptive','open','nearest','random','replay'):
        raise ValueError('policy')
    if budget<0 or budget>len(h.offers) or (policy.forced and len(policy.forced)!=budget):
        raise ValueError('budget')
    # Infer local wiring before the first purchase. Do not revisit the
    # wiring in this experiment, so exactly the same nuisance parameters
    # are open to all methods at the start of a task.
    pairs=A.graphs(h.X.shape[1],2)
    w=mem.expert.weights[0]
    z=A.execute(mem.export(),h.X[None],pairs)[0,0]
    j=int(A.fit(z,h.y,.002)[0].argmin())
    cols=pairs[j]
    support=response(mem.surfaces,features(w,h.X[:,cols]))
    offer=features(w,h.offers[:,cols])
    margin=(offer[0]@normalize(mem.expert)).abs()
    used=torch.zeros(len(h.offers),dtype=torch.bool)
    trace=[]
    ranks=(torch.arange(policy.draws)+.5)/policy.draws
    for step in range(budget+1):
        fit,a,b=fits(support,h.y)
        total=mem.evidence+fit
        prob=total.softmax(0)
        if step==budget:
            break
        ix=torch.searchsorted(prob.cumsum(0),ranks).clamp_max(len(prob)-1)
        draws=a[ix]*response(mem.surfaces[ix],offer)+b[ix]
        v=draws.var(0,unbiased=False)
        if not step:
            first=v.clone()
        if policy.forced:
            row=policy.forced[step]
        elif policy.kind in ('random','replay'):
            row=step
        else:
            benefit={'open':first,'adaptive':v,'nearest':-margin}[policy.kind]
            row=int(benefit.masked_fill(used,-torch.inf).argmax())
        if not 0<=row<len(used) or used[row]:
            raise ValueError('invalid purchase')
        used[row]=True
        p=draws[:,row]
        trace.append(dict(row=row,pred=float(p.mean()),low=float(p.min()),high=float(p.max()),
                          variance=float(v[row]),ess=float(1/prob.square().sum())))
        reply=h.buy(row)
        trace[-1]['residual']=float(reply-p.mean())
        support=torch.cat((support,response(mem.surfaces,tuple(x[row:row+1] for x in offer))),1)
    updated=Memory(mem.surfaces,total,mem.expert,mem.seen+len(h.y))
    return updated,trace,dict(cols=cols.tolist(),ess=float(1/prob.square().sum()))

def calibrate(op,X,Y,steps=64):
    """Hold the inferred gate fixed. Use the original nested tasks to
    relearn the branch outputs in the coordinates consumed by later nodes.
    """
    w=op.weights
    leaves=w[:,3:].clone().requires_grad_()
    opt=torch.optim.Adam([leaves],lr=.01)
    for i in range(steps):
        now=B.Piece(torch.cat((w[:,:3],leaves),1),op.sharp)
        loss=A.profile(now,X,Y,3)
        obj=loss.amin(-1).mean()
        opt.zero_grad()
        obj.backward()
        opt.param_groups[0]['lr']=.01*(1-i/steps)
        opt.step()
    return B.Piece(torch.cat((w[:,:3],leaves.detach()),1),op.sharp)
