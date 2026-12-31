"""Reconstruct all four policies and their paid practice decisions."""
from pathlib import Path
from hashlib import sha256
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from . import credit_audit as c
else:
    import credit_audit as c

a=c.a
ARMS=('delayed','short','blind','rotated')


def init():
    random=torch.Generator().manual_seed(82446)
    p={}
    for layer,d,width in [(0,44,48),(2,48,32),(4,32,1)]:
        prefix=f'mlp.{layer}.'
        w=torch.empty(width,d)
        b=torch.empty(width)
        torch.nn.init.kaiming_uniform_(w,a=math.sqrt(5),generator=random)
        b.uniform_(-1/math.sqrt(d),1/math.sqrt(d),generator=random)
        p[prefix+'weight']=w.requires_grad_()
        p[prefix+'bias']=b.requires_grad_()
    return p


def logits(p,x):
    for j in (0,2,4):
        name=f'mlp.{j}.'
        x=F.linear(x,p[name+'weight'],p[name+'bias'])
        if j!=4:
            x=F.silu(x)
    return x[:,:,0]


def center(x):
    return x-x.mean(1,keepdim=True)


def examples(arm,train,held):
    v,y=train
    avg=v.mean((0,1))
    std=v.std((0,1),correction=1).clamp_min(.01)
    def normalize(data):
        z=((data-avg)/std).clamp(-6.,6.)
        if arm=='blind':
            z=torch.cat((z[:,:,:1],torch.zeros_like(z[:,:,1:])),dim=2)
        return z
    y=100*center(y[:,:,0 if arm=='short' else 1])
    if arm=='rotated':
        y=y[:,(torch.arange(10)-3)%10]
    return avg,std,normalize(v),y,normalize(held[0])


def update(p,state,x,y,j):
    output=logits(p,x)
    errors=center(output)-y
    loss=(errors**2).mean()
    grads=torch.autograd.grad(loss,list(p.values()))
    norm=torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
    clip=(3/(norm+1.e-6)).clamp_max(1.)
    with torch.no_grad():
        for name,grad in zip(p,grads,strict=True):
            first,second=state[name]
            g=grad*clip
            first.lerp_(g,1.-.9)
            second.mul_(.999).addcmul_(g,g,value=1.-.999)
            denom=second.sqrt().div_(math.sqrt(1-.999**j)).add_(1.e-8)
            p[name].mul_(1-.002*.01).addcdiv_(first,denom,value=-.002/(1.-.9**j))
    return [float(loss.detach()),float(norm)]


def checkpoint(cache,record,avg,std,p,m):
    model=torch.load(cache/'credit'/(record['arm']+'.pt'),map_location='cpu',weights_only=True)
    a.check(all(model[key]==record[key] for key in ('arm','trace','hash','times')),'checkpoint metadata')
    a.check(model['step']==2000 and torch.equal(avg,model['center']) and
            torch.equal(std,model['scale']),'checkpoint normalization')
    a.parameters_match(model['model'],p)
    opt=model['optimizer']
    group,=opt['param_groups']
    a.check(group['lr']==.002 and group['betas']==(.9,.999) and group['eps']==1.e-8
            and group['weight_decay']==.01 and not group['amsgrad'] and not group['maximize']
            and len(opt['state'])==6 and group['params']==list(range(6)),'optimizer')
    for i,name in enumerate(p):
        state=opt['state'][i]
        a.check(int(state['step'])==2000 and torch.equal(state['exp_avg'],m[name][0]) and
                torch.equal(state['exp_avg_sq'],m[name][1]),'optimizer state '+name)


@torch.no_grad()
def evaluate(p,x,labels):
    value=center(logits(p,x)/100)
    choice=value.max(1).indices
    selected=(torch.arange(len(labels)),choice)
    diff=center(labels)
    residual=value[:,:,None]-diff
    scores=dict(predicted=value[selected],positions=choice,achieved=labels[selected],
                gain=diff[selected],average=labels[selected].mean(0),
                advantage=diff[selected].mean(0),mse=residual.square().mean((0,1)),
                null=diff.square().mean((0,1)),oracle=labels.max(1).values.mean(0))
    return {k:v.tolist() for k,v in scores.items()},value


def policy(record,data,cache):
    train,held=data
    arm=record['arm']
    p=init()
    state=a.adam(p)
    avg,std,x,y,h=examples(arm,train,held)
    a.check(len(record['trace'])==2000 and sum(z.numel() for z in p.values())==record['parameters'],'size')
    idx=sha256()
    count=torch.zeros(len(x),dtype=torch.int64)
    for j,stored in enumerate(record['trace'],1):
        ids=np.random.default_rng(281000+j).integers(0,len(x),64)
        idx.update(ids.astype('<i8').tobytes())
        count.index_add_(0,torch.from_numpy(ids),torch.ones(64,dtype=torch.int64))
        computed=update(p,state,x[ids],y[ids],j)
        if computed!=stored:
            raise ValueError(('step',arm,j,computed,stored))
    a.check(a.signature(p)==record['hash'],'final weights')
    if cache:
        checkpoint(cache,record,avg,std,p,state)
    checks,values=evaluate(p,h,held[1])
    for key,value in checks.items():
        a.check(record['checks'][key]==value,'held '+key)
    times=record['times']
    a.check(len(times)==8 and all(min(t)>0 for t in times),'clocks')
    scalar={k:v for k,v in checks.items() if len(v)<5}
    identity=a.digest(a.canonical(checks))
    ties=((values==values.max(1,keepdim=True).values).sum(1)>1).sum()
    return dict(weights=record['hash'],summary=scalar,checks=identity,examples=int(count.sum()),
                distinct=int((count>0).sum()),schedule=idx.hexdigest(),tied_episodes=int(ties),
                clipped=sum(n>3. for loss,n in record['trace']),
                stored_cpu=sum(v[0] for v in times),stored_wall=sum(v[1] for v in times),
                stored_peak_kib=max(v[2] for v in times),
                moments=a.digest(b''.join(z.numpy().tobytes() for pair in state.values() for z in pair)))


def paired(records,held):
    raw=held[1].numpy().astype(np.float64)
    first=raw[:,0]
    reference=np.array(records[0]['checks']['achieved'],dtype=np.float64)
    results={}
    for baseline in records[1:]+['first',None]:
        if baseline=='first':
            name='fixed_zero_first'
            value=reference-first
            same=records[0]['checks']['positions'].count(0)
        elif baseline:
            name=baseline['arm']
            value=reference-np.asarray(baseline['checks']['achieved'])
            same=sum(i==j for i,j in zip(records[0]['checks']['positions'],baseline['checks']['positions']))
        else:
            name='uniform'
            value=reference-raw.mean(axis=1)
            same=None
        results[name]=dict(mean=value.mean(0).tolist(),same=same,
                           descriptive_se=(value.std(0,ddof=1)/np.sqrt(len(value))).tolist(),
                           wins=(value>0).sum(0).tolist(),losses=(value<0).sum(0).tolist())
    return results


def all_policies(root,data,cache=None):
    records,digest,_=a.unpack(root,'preferences')
    a.check(tuple(v['arm'] for v in records)==ARMS,'arms')
    summaries={record['arm']:policy(record,data,cache) for record in records}
    a.check(len({s['schedule'] for s in summaries.values()})==1,'shared samples')
    return dict(preferences=digest,policies=summaries,delayed_minus=paired(records,data[1]),
                fixed_zero_first=data[1][1][:,0].double().mean(0).tolist())


def run(root,cache=None):
    c.configure()
    reports,data=c.all_data(root,cache)
    return all_policies(root,data,cache)


if __name__=='__main__':
    print(a.canonical(run(*map(Path,sys.argv[1:]))).decode())
