"""Separate from evaluation. Learn one-step intervention and commitment values."""
import gzip,json,sys
from io import BytesIO
import numpy as np
import torch
from . import choice,classroom,train
from .records import (CACHE,measure,path,digest,require,pack,commit_once)

NAMES=('true','shuffle','blind')
BATCH=25


def location(h,n):
    return CACHE/'prior'/f'choice-{h}-{n}.pt'


def reset(h):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    nets=[]
    for _ in NAMES:
        torch.manual_seed(81522+h)
        nets.append(choice.Choice())
    return torch.nn.ModuleList(nets)


def restore(h,n=10000):
    z=torch.load(location(h,n),map_location='cpu',weights_only=True)
    model=reset(h)
    model.load_state_dict(z['weights'])
    require(h==z['h'] and n==z['n'] and train.fingerprint(model.parameters())==z['sha'],'load')
    return model,z


def store(h,n,nets,a,b):
    sha=train.fingerprint(nets.parameters())
    f=BytesIO()
    torch.save(dict(h=h,n=n,sha=sha,weights=nets.state_dict(),a=a,b=b),f)
    commit_once(location(h,n),f.getvalue())
    return dict(sha=sha,storage=f.tell())


def step(h,j,prior,nets,a,b):
    public,bill=classroom.setup(h,j,BATCH)
    n,first,y0,withheld,x,y,test,trial=public
    anchor=np.zeros(BATCH,dtype=int)
    d=choice.evidence(prior,n,first,y0,anchor)
    mask=choice.packet(d,withheld)
    q=choice.evidence(prior,n,x,y,anchor)
    inputs=choice.inputs(q,x,y,mask)
    fixed=choice.inputs(q,x,y,mask,True)
    nets.zero_grad(set_to_none=True)
    ids=np.arange(BATCH)[:,None]
    predicted=torch.stack([net(f[ids,test])for net,f in zip(nets,[inputs,inputs,fixed],strict=True)])
    initial=np.where(q[ids,test]>0,4,8)
    before=digest(b''.join(u.tobytes()for u in [*public[1:],mask,d,q,initial])+
                  train.fingerprint([predicted]).encode())
    v=bill()
    r=classroom.reward(initial,v)
    shuffle=np.random.default_rng([81523,h,j]).permutation(BATCH)
    target=torch.from_numpy(np.stack([r,r[shuffle],r]))
    err=(target-predicted).square().mean((1,2))
    err.sum().backward()
    grads=train.fingerprint([p.grad for p in nets.parameters()])
    with torch.no_grad():
        t=j+1
        rate=.008*(1-.75*j/400)
        for p,u,w in zip(nets.parameters(),a,b,strict=True):
            u.lerp_(p.grad,.1)
            w.mul_(.999).addcmul_(p.grad,p.grad,value=.001)
            p.addcdiv_(u,w.sqrt().div_((1-.999**t)**.5).add_(1e-8),value=-rate/(1-.9**t))
    return dict(step=t,n=n,pre=before,replies=digest(v.tobytes()),loss=err.detach().tolist(),
                targets=digest(target.numpy().tobytes()),grad=grads,post=train.fingerprint(nets.parameters()))


def section(h,prior,nets,a,b,lo,hi):
    return [step(h,j,prior,nets,a,b)for j in range(lo//BATCH,hi//BATCH)]


def run(h,end=10000):
    require(0<=h<8 and end in train.STOPS,'selection')
    target=path('choices-'+str(h))
    if target.exists():
        return
    (prior,receipt),start=measure(train.restore,h,False,10000)
    nets,init=measure(reset,h)
    a=[torch.zeros_like(p)for p in nets.parameters()]
    b=[torch.zeros_like(p)for p in nets.parameters()]
    out=[]
    lo=0
    for n in train.STOPS:
        if n>end:
            break
        stage=CACHE/'choices'/f'{h}-{n}.json.gz'
        if stage.exists():
            v=json.loads(gzip.decompress(stage.read_bytes()))
            (nets,w),fee=measure(restore,h,n)
            require(w['sha']==v['sha'],'resume')
            a,b=w['a'],w['b']
            v['resume']=fee
        else:
            rows,cost=measure(section,h,prior,nets,a,b,lo,n)
            descriptor,fee=measure(store,h,n,nets,a,b)
            v=dict(descriptor,n=n,write=fee,cost=cost,rows=rows,orders=(n-lo)*47,
                   moves=(n-lo)*47*26)
            stage.parent.mkdir(parents=True,exist_ok=True)
            commit_once(stage,pack(v))
        print(h,n,v['sha'][:10],flush=True)
        out.append(v)
        lo=n
    if end==10000:
        commit_once(target,pack(dict(history=out,h=h,prior=receipt['sha'],start=start,init=init)))


if __name__=='__main__':
    for s in sys.argv[1:]:
        run(int(s))
