"""Meta-learn an updater for ranking paid observations, then test teaching.

The counterfactual data records the true deployment result after one more
observation with the current beam. Only practice episodes supply gradients.
The same coordinate rule updates a question policy and updates another rule.
"""
import torch
from . import selfteach as S


def loss(w,episode):
    X,Y=episode
    logits=(X@w).masked_fill(Y<0,-torch.inf)
    return (logits.softmax(1)*Y).sum(1).mean()


def fit(editor,archive,rng,length=4):
    w=(torch.randn(19,generator=rng)*.1).requires_grad_()
    state=None
    for _ in range(length):
        ep=archive[int(torch.randint(len(archive),(1,),generator=rng))]
        g=torch.autograd.grad(loss(w,ep),w,create_graph=True)[0]
        # Keep derivatives of the current gradient and variance. Smooth
        # normalization is required for a second derivative at zero.
        w,state=step(editor,w,g,state,.15)
    return w


def step(editor,w,g,state,scale):
    m,v,t=state if state is not None else (torch.zeros_like(w),torch.zeros_like(w),0)
    m=.8*m+.2*g
    v=.95*v+.05*g.square()
    denom=(v/(1-.95**(t+1))+1.e-10).sqrt()
    z=(m/(1-.8**(t+1)))/denom
    h=g/denom
    X=torch.stack([z,h,w.tanh(),z*h,z.tanh(),(denom.log()+7).tanh(),torch.ones_like(z)],1)
    u=editor[:7*S.WIDTH].reshape(7,S.WIDTH)
    residual=((X@u).tanh()@editor[7*S.WIDTH:-1]+editor[-1]).tanh()
    return w-scale*(z+1.5*residual),(m,v,t+1)


def train(teacher,student,archive,seed,n):
    rng=torch.Generator().manual_seed(seed)
    p=student.detach().clone().requires_grad_()
    state=None
    for _ in range(n):
        i=int(torch.randint(len(archive),(1,),generator=rng))
        w=fit(p,archive[:i]+archive[i+1:],rng)
        g=torch.autograd.grad(loss(w,archive[i]),p)[0]
        p,state=step(teacher,p.detach(),g,state,.023)
        p=p.detach().requires_grad_()
        if not p.isfinite().all():
            raise ArithmeticError('unstable editor')
    return p.detach()


def lineage(archive,seed):
    base=S.initial(torch.Generator().manual_seed(seed))
    root=train(base,base,archive,seed+1,32)
    out={'adam':base,'root':root}
    for arm in ('self','frozen','ordinary'):
        cur=root
        for j in range(1,4):
            teacher={'self':cur,'frozen':root,'ordinary':base}[arm]
            cur=train(teacher,cur,archive,seed+1+j,16)
            out[arm+str(j)]=cur
    assert torch.equal(out['self1'],out['frozen1'])
    return out
