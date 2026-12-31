"""Reconstruct writer features, forward scores and candidate beams from state tensors."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as fn
from runoff.review.check_flows import check,sha

SNAPSHOTS={'start':('real',0),'hundred':('real',100),'thousand':('real',1000),
           'live':('real',10000),'within':('shuffled',10000),'cross':('cross',10000)}


def object_sha(v):
    if torch.is_tensor(v):
        return sha(v.numpy().tobytes())
    if isinstance(v,dict):
        return sha([[k,object_sha(w)] for k,w in v.items()])
    if isinstance(v,(list,tuple)):
        return sha([object_sha(w) for w in v])
    return sha(v)


def load(source,folder=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    weights={}
    nets={}
    for name,(mode,n) in SNAPSHOTS.items():
        summary=json.loads((source/f'{mode}.json').read_bytes())
        record=summary['training'][n//100-1]['save'] if n else summary['initial']
        weights[name]=record['weights']
        if folder is None:
            continue
        state=torch.load(folder/mode/f'{n}.pt',map_location='cpu',weights_only=True)
        check(state['mode']==mode and state['count']==n,'checkpoint identity')
        check(record['sha']==state['sha']==object_sha([state['net'],state['opt']]),'state hash')
        check(weights[name]==object_sha(state['net']),'parameter hash')
        nets[name]=state['net']
    return weights,nets


def inputs(x,y):
    check(10<=len(x)==len(y)<=32 and x[:2]==[[4],[22]],'net prefix')
    sums=torch.zeros(8,8)
    count=torch.zeros_like(sums)
    a=torch.zeros(8)
    covered=set()
    for step,(w,reading) in enumerate(zip(x[2:],y[2:])):
        u,v=w[0]//18,w[1]//18
        check(w==[18*u+17,18*v+17]*3 and 0<=u<8 and 0<=v<8,'schedule')
        if step<8:
            check(u==v and u not in covered,'solo schedule')
            covered.add(u)
            a[u]=reading
        else:
            check(u!=v,'pair schedule')
            sums[u,v]+=reading
            count[u,v]+=1
    sign=-1 if a.sum()<0 else 1
    g=(sign*a).sort(descending=True).values[:4].mean().div(39).clamp(.85,1.15)*sign
    normalized=a/g
    u=normalized[:,None].expand(8,8)
    obs=sums/count.clamp_min(1)/g
    seen=(count!=0).float()
    joint=(obs-27)*seen/8
    shift=(obs-u-u.T+46)/5*seen
    raw=[(u-35)/6,(u.T-35)/6,(u-u.T)/10,(g.abs()-1).expand(8,8),torch.eye(8),
         count,count.T,joint,joint.T,shift,shift.T]
    return torch.stack(raw,dim=-1)[None],g[None]


@torch.no_grad()
def forward(w,x,y):
    def affine(key,h):
        return fn.linear(h,w[key+'.weight'],w[key+'.bias'])
    def normal(h):
        return fn.layer_norm(h,(48,),w['norm.weight'],w['norm.bias'])
    initial,anchor=inputs(x,y)
    h=affine('start.2',fn.silu(affine('start.0',initial)))
    params=[w['cell.'+key] for key in ('weight_ih','weight_hh','bias_ih','bias_hh')]
    for _ in range(2):
        normalized=normal(h)
        blocks=[normalized,normalized.transpose(1,2)]
        for v in (normalized.mean(dim=2),normalized.amax(dim=2)):
            blocks.extend([v.unsqueeze(2).expand_as(h),v.unsqueeze(1).expand_as(h)])
        messages=torch.cat(blocks,dim=-1).reshape(64,288)
        h=torch.gru_cell(messages,h.reshape(64,48),*params).reshape(1,8,8,48)
    u=normal(h)
    context=affine('context',u.mean((1,2)))
    scale=(anchor.abs()+.095*context[:,1].tanh()).clamp(.85,1.15)*anchor.sign()
    raw=affine('bind',u).squeeze(-1)
    z=raw.clamp(-12,12)
    diag=torch.eye(8,dtype=torch.bool)
    z=torch.where(diag,z,torch.logaddexp(z,z.transpose(1,2)))
    for _ in range(12):
        factor=.5*torch.logsumexp(z,dim=-1)
        z=(z-factor.unsqueeze(2))-factor.unsqueeze(1)
    route=z+fn.logsigmoid(raw-raw.transpose(1,2)).masked_fill(diag,0)
    storage=affine('storage',u).reshape(1,8,8,2,25)
    detached=affine('single',u.diagonal(dim1=1,dim2=2).transpose(1,2))
    return route,storage,detached,context[:,0],scale


def estimate(output,table):
    weight,storage,detached,delay,scale=output
    mass=weight.exp()
    free=mass.diagonal(dim1=1,dim2=2).unsqueeze(-1)*detached.softmax(-1)
    timing=torch.stack((-delay*.5,delay*.5),1).softmax(-1)
    permit=mass.masked_fill(torch.eye(8,dtype=torch.bool),0)
    binding=storage.softmax(-1)*timing[:,None,None,:,None]*permit[...,None,None]
    mix=torch.cat((binding.transpose(2,3).transpose(1,2).reshape(1,-1),free.reshape(1,-1)),dim=1)
    return ((mix@table)*scale).flatten().tolist()


def expand(weight,storage,lag):
    paths=[(0.,[],255)]
    steps=[]
    for n in range(4):
        choices=[]
        for prev,pairs,bits in paths:
            i=(bits&-bits).bit_length()-1
            rest=bits^(1<<i)
            for j in range(i+1,8):
                if rest>>j&1:
                    for u,v in ((i,j),(j,i)):
                        choices.append((prev+float(weight[u,v]),pairs+[[u,v]],rest^(1<<j)))
        order=np.argsort([-z[0] for z in choices],kind='stable')
        paths=[choices[idx] for idx in order[:32]]
        serialized=[[s,p,[i for i in range(8) if r>>i&1]] for s,p,r in paths]
        steps.append(dict(tested=len(order),survived=len(paths),order=sha(serialized)))
    options=[(s+shift,p,law) for s,p,_ in paths for law,shift in enumerate((-lag/2,lag/2))]
    ordered=np.argsort([-z[0] for z in options],kind='stable')[:32]
    rows=[]
    for idx in ordered:
        _,pairs,law=options[idx]
        row=[]
        for a,b in sorted(pairs):
            probs=storage[a,b,law]
            # Use the public binary64 dot order for the discrete half-even rule.
            u=round(float(np.dot(probs,np.repeat(np.arange(5),5))))
            v=round(float(np.dot(probs,np.tile(np.arange(5),5))))
            row.append((law*64+8*a+b)*25+u*5+v)
        rows.append(row)
    return dict(binding=steps,timings=len(options),score=[options[j][0] for j in ordered],lag=lag,codes=rows)


def replay(tag,params,x,y,table):
    if tag=='normal':
        rng=np.random.default_rng(31709435)
        w=rng.standard_normal((8,8))
        c=torch.as_tensor(rng.standard_normal((8,8,2,25))).softmax(-1)
        lag=float(rng.standard_normal())
        extra={'source':'normal'}
    else:
        key='live' if tag in ('drop8','solo','repeat') else tag
        result=forward(params[key],x,y)
        w=result[0][0]
        c=result[1][0].softmax(-1)
        lag=float(result[3][0])
        extra=dict(state=sha(b''.join(t.numpy().tobytes() for t in result)),estimate=estimate(result,table))
    return dict(expand(w,c.double().numpy(),lag),**extra,prefix=sha([x,y]))
