"""Independent delayed rewards, policy masses, gradients and full Adam trajectory."""
from collections import Counter
from math import sqrt
from pathlib import Path
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
from prefill.review import learn_check as network
if __package__:
    from . import options_check as c
else:
    import options_check as c

FILES=('lab/link_credit.py','lab/bindings.py','lab/prefill.py','lab/infix.py',
       'prefill/retain.py','prefill/options.md','prefill/delayed.md','prefill/options.py',
       'lab/select_writes.py','aggregate/train.py')
MODES=('live','blind','individual','shuffled','predictive')
SNAPS=(0,5,50,500)


def init():
    torch.manual_seed(17296350)
    params={}
    modules=[('embed.0',14,24)]
    for name in ('writers','readers'):
        modules += [(name+'.message',24,24),(name+'.read.0',48,24),(name+'.read.2',24,1)]
    modules += [('update.0',72,24),('update.2',24,24),('link.0',24,24),('link.2',24,1),
                ('temporal.0',14,24),('temporal.2',24,1)]
    for layer,din,dout in modules:
        t=torch.nn.Linear(din,dout)
        prefix='' if layer.startswith('temporal') else 'edges.'
        params[prefix+layer+'.weight']=t.weight
        params[prefix+layer+'.bias']=t.bias
    return params


def batch(rows):
    signals,actions,outcomes=[],[],[]
    for row in rows:
        visible={name:row[name] for name in ('slots','x','y')}
        a=network.matrix(visible)
        a/=(6,2,1,1,1,6,1)
        signals.append(a.reshape(*a.shape[:2],14))
        actions.append([[w[1]//7-1,w[2]//7-1,w[-1]-154] for w in row['q']])
        pred=[c.alternatives(word,row['y'][0]==5)[0] for word in row['q']]
        c.same(pred,row['forecast'],'options')
        outcomes.append([[int(v==y) for v in a] for a,y in zip(pred,row['future'],strict=True)])
    data=np.clip(np.stack(signals),-3,3).astype('<f4')
    return torch.from_numpy(data),torch.tensor(actions),torch.tensor(outcomes,dtype=torch.float32)


def rotated(lesson):
    a,b,y=lesson
    return a,b,y[(torch.arange(20)+10)%20]


def stamps(lesson):
    x,indices,y=lesson
    return dict(features=c.digest(x.numpy().astype('<f4').tobytes()),
                indices=c.digest(indices.tolist()),labels=c.digest(y.numpy().astype('<f4').tobytes()))


def outputs(p,mode,x,alternate=False):
    edges={k[6:]:v for k,v in p.items() if k.startswith('edges.')}
    links=(network.separate if alternate else network.output)(edges,mode,x)[0]
    if mode=='blind':
        mask=torch.zeros(14,dtype=x.dtype)
        mask[[1,8]]=1
        x=x*mask
    def affine(j,t):
        w=p[f'temporal.{j}.weight']
        b=p[f'temporal.{j}.bias']
        return t@w.T+b if alternate else F.linear(t,w,b)
    hidden=affine(0,x)
    state=hidden*hidden.sigmoid() if alternate else F.silu(hidden)
    value=affine(2,state)[...,0].sum(1)
    if mode!='individual':
        value=value+value.mean(-1,keepdim=True)
    return links,value


def distribution(logits,indices):
    e,t=logits
    i=torch.arange(len(e))[:,None]
    u,v,r=indices.unbind(-1)
    a=torch.sigmoid(e[i,u,r])
    b=torch.sigmoid(e[i,v,r])
    g=torch.sigmoid(t[i,r])
    one=torch.stack((1-a,torch.zeros_like(a),torch.zeros_like(a),a),-1)
    two=torch.stack(((1-a)*(1-b),(1-a)*b,a*(1-b),a*b),-1)
    same=(u==v).unsqueeze(-1)
    q=torch.where(same,one,two)
    return torch.cat((q*(1-g.unsqueeze(-1)),q*g.unsqueeze(-1)),dim=2)


def enumeration(logits,indices):
    e,t=logits
    u,v,r=indices.unbind(-1)
    i=torch.arange(len(e))[:,None]
    weights=[]
    for action in range(8):
        def take(z,on):
            return (z if on else -z).sigmoid()
        first=take(e[i,u,r],action&2)
        other=take(e[i,v,r],action&1)
        permitted=int(action%4 in (0,3))
        conditional=torch.where(u==v,permitted,other)
        weights.append(take(t[i,r],action&4)*first*conditional)
    return torch.stack(weights,-1)


def objective(policy,outcomes,mode):
    p=(policy*outcomes).sum(-1)
    nll=-torch.clamp_min(p,1e-6).log().mean()
    value=nll if mode=='predictive' else 1-p.mean()+nll*.15
    return value,p


def audit_gradient(p,mode,lesson):
    x,idx,y=lesson
    w={k:v.detach().double().requires_grad_() for k,v in p.items()}
    first=distribution(outputs(w,mode,x.double()),idx)
    second=enumeration(outputs(w,mode,x.double(),True),idx)
    c.check(torch.allclose(first,second,atol=1e-11,rtol=0.),'double policy')
    f=objective(first,y,mode)[0]
    prob=(second*y).sum(-1)
    logscore=-prob.clamp(min=1e-6).log()
    g=logscore.mean() if mode=='predictive' else (1-prob+.15*logscore).mean()
    gradients=[torch.autograd.grad(loss,tuple(w.values())) for loss in (f,g)]
    delta=max((a-b).abs().max().item() for a,b in zip(*gradients,strict=True))
    c.check(abs(f.item()-g.item())<1e-10 and delta<1e-9,'double objective and gradient')
    return delta


def reward_support(idx,y):
    allowed=torch.ones_like(y,dtype=torch.bool)
    repeated=idx[...,0]==idx[...,1]
    allowed[repeated]=torch.tensor([1,0,0,1,1,0,0,1],dtype=torch.bool)
    earns=(y.bool()&allowed)
    return Counter(questions=repeated.numel(),repeat=int(repeated.sum()),
                   legal_successes=int(earns.sum()),no_success=int((~earns.any(-1)).sum()),
                   unanimous=int((earns==allowed).all(-1).sum()),
                   update_contrast=int((earns[...,:4]!=earns[...,4:]).any(-1).sum()))


def update(p,m,v,mode,lesson,t,stats):
    x,idx,reward=lesson
    weights=distribution(outputs(p,mode,x),idx)
    rep=idx[...,0]==idx[...,1]
    c.check(not weights[rep][:,[1,2,5,6]].count_nonzero().item(),'impossible options')
    c.check((weights>=0).all() and (weights.sum(2)-1).abs().max()<5e-7,'probability')
    val,prob=objective(weights,reward,mode)
    grad=torch.autograd.grad(val,tuple(p.values()))
    norm=torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(e) for e in grad]))
    stats.update(clipped=int(norm.item()>2),clamped=int((prob<1e-6).sum()))
    factor=(2/(norm+1e-6)).clamp(max=1.)
    with torch.no_grad():
        for (k,w),z in zip(p.items(),grad,strict=True):
            z.mul_(factor)
            m[k].lerp_(z,1-.9)
            v[k].mul_(.999).addcmul_(z,z,value=1-.999)
            denom=v[k].sqrt().div_(sqrt(1-.999**t)).add_(1e-8)
            w.addcdiv_(m[k],denom,value=-.003/(1-.9**t))
    return dict(block=t-1,loss=val.item(),grad=norm.item(),key=network.fingerprint(p))


def read(path):
    return json.loads(path.read_bytes())


def run(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    index=read(root/'options/index')
    c.check(len(index)==500,'practice size')
    source={k:c.digest(Path(k).read_bytes()) for k in FILES}
    groups={}
    summaries={}
    support={'measured':Counter(),'shuffled':Counter()}
    initial=network.fingerprint(init())
    for mode in MODES:
        p=init()
        m={k:torch.zeros_like(v) for k,v in p.items()}
        v={k:torch.zeros_like(v) for k,v in p.items()}
        records={}
        for label in (('live','parity') if mode=='live' else (mode,)):
            folder=root/f'select-{label}'
            c.same(read(folder/'lock'),dict(mode=mode,history=c.digest(index),files=source),'source lock')
            network.identical(p,network.load(folder/'0.pt'))
            ledger=read(folder/'steps.json')
            state=network.load(folder/'state.pt')
            c.same(state['lock'],read(folder/'lock'),'final lock')
            c.same(ledger,state['steps'],'steps')
            c.check(len(ledger)==500,'step count')
            records[label]=(folder,ledger,state)
        groups[mode]=(p,m,v,records)
        summaries[mode]=dict(controls=list(records),stats=Counter(),checkpoints=[initial],
                             differential=0.,losses=[])
    for j in range(500):
        rows=read(root/f'options/{j}.json')[0]
        c.check(c.digest(rows)==index[j] and [z['i'] for z in rows]==list(range(j*20,j*20+20)),
                'block history')
        for row in rows:
            c.check(c.digest({k:v for k,v in row.items() if k not in ('before','future')})==row['before'],
                    'outcome commitment')
        measured=batch(rows)
        shifted=rotated(measured)
        support['measured'].update(reward_support(*measured[1:]))
        support['shuffled'].update(reward_support(*shifted[1:]))
        for mode,(p,m,v,records) in groups.items():
            report=summaries[mode]
            samples=shifted if mode=='shuffled' else measured
            if j in (0,4,49,99,499):
                delta=audit_gradient(p,mode,samples)
                report['differential']=max(report['differential'],delta)
            step=update(p,m,v,mode,samples,j+1,report['stats'])
            step.update(stamps(samples))
            if j+1 in SNAPS:
                report['checkpoints'].append(step['key'])
                report['losses'].append(step['loss'])
            for label,(folder,ledger,_) in records.items():
                row=ledger[j]
                c.same({a:row[a] for a in step},step,f'{label} update {j+1}')
                c.check(all(0<=z<float('inf') for z in row['read']+row['update']) and row['peak']>0,
                        'timing')
                if j+1 in SNAPS:
                    network.identical(p,network.load(folder/f'{j+1}.pt'))
    for p,m,v,records in groups.values():
        for folder,ledger,state in records.values():
            network.identical(p,state['net'])
            saved=state['opt']['state']
            c.check(len(saved)==len(p),'Adam size')
            for i,k in enumerate(p):
                c.check(saved[i]['step'].item()==500 and torch.equal(saved[i]['exp_avg'],m[k])
                        and torch.equal(saved[i]['exp_avg_sq'],v[k]),'Adam accumulators')
    return dict(index=c.digest(index),source=c.digest(source),support=support,updates=2500,
                compared=3000,alternative_gradients=25,runs=summaries)


if __name__=='__main__':
    print(c.encode(run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('prefill/.cache'))).decode())
