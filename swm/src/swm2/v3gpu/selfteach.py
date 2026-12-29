"""A learned optimizer can write its own successor. No environment IDs enter it."""
import torch

# Every coordinate of an editor and of a recipient uses the same update
# function. The bounded residual can reverse the conventional direction.
WIDTH=12
DIM=WIDTH*8+1

def initial(rng):
    return torch.cat((torch.randn(7*WIDTH,generator=rng)*.25,torch.zeros(WIDTH+1)))


def step(editor,weights,g,state,scale):
    g=g.detach()
    w=weights.detach()
    m,v,t=state if state is not None else (torch.zeros_like(w),torch.zeros_like(w),0)
    m=.8*m+.2*g
    v=.95*v+.05*g.square()
    denom=(v/(1-.95**(t+1))).sqrt()+1e-8
    z=(m/(1-.8**(t+1)))/denom
    h=g/denom
    signals=torch.stack([z,h,w.tanh(),z*h,z.sign(),(denom.log()+7).tanh(),torch.ones_like(z)],1)
    a=editor[:7*WIDTH].reshape(7,WIDTH)
    b=editor[7*WIDTH:-1]
    residual=((signals@a).tanh()@b+editor[-1]).tanh()
    return weights-scale*(z+1.5*residual),(m,v,t+1)


def start(rng,hidden):
    return torch.randn(15 if not hidden else 16*8+1,generator=rng)*.1


def values(w,x):
    if len(w)==15:
        return x@w[:14]+w[14]
    return (x@w[:112].reshape(14,8)+w[112:120]).tanh()@w[120:128]+w[-1]


def risk(w,x,cost):
    buy=values(w,x).sigmoid()
    survival=torch.cat((torch.ones_like(buy[:,:1]),buy.cumprod(1)),1)
    prob=survival-torch.cat((survival[:,1:],survival[:,:1]*0),1)
    return (prob*cost).sum(1).mean()


def fit(editor,x,y,rng,hidden=False,length=5):
    w=start(rng,hidden).requires_grad_()
    s=None
    for _ in range(length):
        ids=torch.randint(len(x),(12,),generator=rng)
        grad=torch.autograd.grad(risk(w,x[ids],y[ids]),w)[0]
        w,s=step(editor,w,grad,s,.075 if hidden else .18)
    return w


def train(teacher,student,groups,seed,steps):
    """Teacher changes the editor that will later teach fresh investigators.

    The inner gradients are detached (first-order approximation), while
    the gradient through the updates reaches the student's parameters.
    Reset moment state at every boundary, including practice controls.
    """
    rng=torch.Generator().manual_seed(seed)
    p=student.detach().clone().requires_grad_()
    state=None
    for j in range(steps):
        i,k=torch.randperm(len(groups),generator=rng)[:2].tolist()
        w=fit(p,*groups[i],rng)
        g=torch.autograd.grad(risk(w,*groups[k]),p)[0]
        p,state=step(teacher,p,g,state,.023)
        p=p.detach().requires_grad_()
    return p.detach()


def descendants(groups,seed):
    rng=torch.Generator().manual_seed(seed)
    base=initial(rng)
    root=train(base,base,groups,seed+100,40)
    snapshots=dict(adam=base,I0=root)
    for name in ('self','fixed_teacher','ordinary'):
        p=root
        for j in range(1,4):
            teacher={'self':p,'fixed_teacher':root,'ordinary':base}[name]
            p=train(teacher,p,groups,seed+100+j,20)
            snapshots[name+str(j)]=p
    assert torch.equal(snapshots['self1'],snapshots['fixed_teacher1'])
    return snapshots
