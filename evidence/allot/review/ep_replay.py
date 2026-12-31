"""Independent double precision replay of the paid-comparison update."""
import io
import json
import math
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .normal_replay import check, configure, digest, plain, prepare, token
    from . import normal_inputs
else:
    from allot.review.normal_replay import check, configure, digest, plain, prepare, token
    from allot.review import normal_inputs


def arrays_at(root,cache):
    old=json.loads((root/'review'/'normal_inputs.json').read_bytes())
    if cache is None:
        report,arrays=normal_inputs.load(root)
        check(report==old,'prior input reconstruction')
    else:
        blocks=[]
        meta=json.loads((root/'features.json').read_bytes())
        check(digest(plain(meta))==old['features'],'price receipts')
        for i,m in zip(range(0,10500,500),meta,strict=True):
            head,block=(cache/'prices'/f'{i}.npz').read_bytes().split(b'\n',1)
            check(json.loads(head)==m and digest(block)==m['sha'],'price archive')
            with np.load(io.BytesIO(block),allow_pickle=False) as f:
                blocks.append(tuple(f[k] for k in normal_inputs.NAMES))
        arrays=tuple(np.concatenate(v) for v in zip(*blocks))
    check({k:digest(v.tobytes()) for k,v in zip(normal_inputs.NAMES,arrays)}==old['arrays'],
          'input arrays')
    return old['arrays'],arrays


def initial():
    gen=torch.Generator().manual_seed(67707)
    first=[torch.empty(*shape,dtype=torch.float32).uniform_(-1/3,1/3,generator=gen)
           for shape in [(20,9),(20,)]]
    layers=first+[torch.zeros(2,20),torch.zeros(2)]
    p={'patterns':torch.tensor(list(product([0.,1.],repeat=3)),dtype=torch.float64)}
    for name,t in zip(('0.weight','0.bias','2.weight','2.bias'),layers,strict=True):
        p['transform.'+name]=t.double().requires_grad_()
    return p


def posterior(h,ridge,force):
    gram=h.transpose(1,2)
    cov=torch.linalg.inv(torch.eye(16,dtype=h.dtype).unsqueeze(0)+gram@(h*ridge.unsqueeze(-1)))
    return (cov@(gram@force.unsqueeze(-1))).squeeze(-1),cov


def regress(p,z,prices,rounds=6,adjust=True,initial_sites=None):
    faces,w,b,v,d=p.values()
    B,R,W,D=z.shape
    h=z.double().reshape(B,R*W,D)/4
    logweight=prices.double().clamp_min(1.e-24).log()
    if initial_sites is None:
        ridge,force=[h.new_zeros(B,R*W) for _ in range(2)]
    else:
        ridge,force=[F.pad(s,(0,R*W-s.shape[1])) for s in initial_sites]
    mu,cov=posterior(h,ridge,force)
    path=[]
    for i in range(rounds):
        variance=((h@cov)*h).sum(-1).clamp_min(1.e-10)
        centre=(h@mu.unsqueeze(-1)).squeeze(-1)
        divisor=(1-variance*ridge).clamp_min(1.e-8)
        sd=(variance/divisor).sqrt()
        q=((centre-variance*force)/divisor/sd).clamp(-14,14)
        log_up=torch.special.log_ndtr(q)
        log_low=torch.special.log_ndtr(-q)
        extra=(log_up-log_low).reshape(B,R,W)@faces.transpose(0,1)
        mixture=torch.softmax(logweight+extra,dim=2)
        up=(mixture@faces).flatten(1)
        logpdf=-.5*q.square()-.5*math.log(math.tau)
        delta=up*(logpdf-log_up).exp()-(1-up)*(logpdf-log_low).exp()
        shrink=(delta*(delta+q)).clamp(0,.97)
        if adjust:
            statistics=torch.stack((q.abs(),sd,delta.abs(),delta*q,shrink,
                2*(up-.5).abs(),variance*ridge,centre.abs(),torch.full_like(sd,i/rounds)),-1)
            out=F.linear(torch.tanh(F.linear(statistics,w,b)),v,d)
            scales=.7*torch.tanh(out)
            cp,cf=scales[...,0].exp(),scales[...,1].exp()
        r=shrink/((1-shrink)*sd.square())
        f=(delta+q*shrink)/((1-shrink)*sd)
        if adjust:
            r,f=r*cp,f*cf
        ridge,force=(ridge+r)*.5,(force+f)*.5
        mu,cov=posterior(h,ridge,force)
        path.append(mu)
    return torch.stack(path),cov,(ridge,force)


def logits_of(result,questions):
    mu,cov,_=result
    x=questions.double()/4
    mean=(x@mu[-1].unsqueeze(-1)).squeeze(-1)
    var=((x@cov)*x).sum(-1)
    q=(mean/torch.sqrt(var+.025)).clamp(-10,10)
    return torch.special.log_ndtr(q)-torch.special.log_ndtr(-q)


def update(p,opt,batch,step):
    z,prices,q,y=batch
    logits=logits_of(regress(p,z,prices),q)
    loss=F.binary_cross_entropy_with_logits(logits,y.double())
    trainable=list(p.values())[1:]
    gradient=torch.autograd.grad(loss,trainable)
    norm=torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gradient]))
    check(torch.isfinite(norm),'gradient norm')
    clip=(1/(norm+1.e-6)).clamp_max(1.)
    with torch.no_grad():
        for value,g,(m,v) in zip(trainable,gradient,opt,strict=True):
            g.mul_(clip)
            m.lerp_(g,1.-.9)
            v.mul_(.999).addcmul_(g,g,value=1.-.999)
            denom=v.sqrt().div_(math.sqrt(1.-.999**step)).add_(1.e-8)
            value.addcdiv_(m,denom,value=-.003/(1.-.9**step))
    return float(loss.detach()),float(norm)


def exact(values):
    return digest(b''.join(t.detach().numpy().astype('<f8').tobytes() for t in values))


def verify_file(path,p,opt,entry,step):
    raw=torch.load(path,map_location='cpu',weights_only=True)
    check(path.stat().st_size==entry['bytes'] and raw['cost']==entry['cost'],'epoch metadata')
    check(raw['report']=={k:entry[k] for k in ['losses','order','steps']},'epoch record')
    check(list(raw['net'])==list(p),'parameter names')
    for name,val in p.items():
        x=raw['net'][name]
        check(x.dtype==torch.float64 and exact([x])==exact([val]),'value '+name)
    options,=raw['opt']['param_groups']
    check(options['lr']==.003 and options['params']==[0,1,2,3] and options['eps']==1.e-8
          and options['betas']==(.9,.999) and not options['amsgrad'] and not options['maximize']
          and options['weight_decay']==0,'optimizer settings')
    check(set(raw['opt']['state'])==set(range(4)),'optimizer indices')
    for i,pair in enumerate(opt):
        cache=raw['opt']['state'][i]
        moments=[cache[k] for k in ('exp_avg','exp_avg_sq')]
        check(cache['step'].item()==step and all(t.dtype==torch.float64 for t in moments)
              and exact(moments)==exact(pair),'optimizer moments '+str(i))


@torch.no_grad()
def evaluate(p,held,rounds=6,learned=True):
    z,prices,q,y=held
    result=regress(p,z,prices,rounds,learned)
    logits=logits_of(result,q)
    stats=dict(total=y.numel(),right=int(((logits>=0)==y.bool()).sum()),
               brier=float((logits.sigmoid()-y).square().mean()),
               loss=float(F.binary_cross_entropy_with_logits(logits,y.double())))
    return stats,exact([logits]),result


def trial(root,cache,arrays,held,arm,n,bases):
    report=json.loads((root/f'ep-{arm}-{n}.json').read_bytes())
    p=initial()
    check(report['init']==token(p) and report['arm']==arm and report['n']==n,'fit identity')
    check(report['params']==sum(v.numel() for v in p.values() if v.requires_grad)==242,'parameter count')
    batch=prepare([x[:n*9//10] for x in arrays],arm=='rotate')
    opt=[(torch.zeros_like(v),torch.zeros_like(v)) for v in p.values() if v.requires_grad]
    norms=[]; snapshots=[]; step=0
    for epoch,entry in enumerate(report['epochs'],1):
        perm=torch.randperm(len(batch[0]),generator=torch.Generator().manual_seed(8171+epoch))
        check(digest(perm.numpy().tobytes())==entry['order'],'permutation')
        weights=[]
        for ids,truth,h in zip(perm.split(90),entry['losses'],entry['steps'],strict=True):
            step+=1
            loss,norm=update(p,opt,tuple(b[ids] for b in batch),step)
            check(loss==truth and token(p)==h,('update',arm,n,epoch,step,loss,truth,token(p),h))
            weights.append(exact(p.values()))
            norms.append(norm)
        if cache:
            verify_file(cache/'ep'/f'{arm}-{n}-{epoch}.pt',p,opt,entry,step)
        snapshots.append(dict(weights=weights[-1],trajectory=digest(plain(weights)),
                              moments=exact(t for pair in opt for t in pair)))
    check(len(snapshots)==6 and report['final']==token(p),'last fit')
    held_scores={}
    for k,r,u in [('trained',6,True),('base',6,False),('extended',48,False)]:
        metrics,h,result=evaluate(p,held,r,u) if u else bases[k]
        check(metrics==report['validation'][k],('held',arm,n,k,metrics))
        s=result[-1]
        dummy=max(float(t[:,1:3].abs().max()) for t in s)
        held_scores[k]=dict(**metrics,logits=h,max_dummy=dummy)
    return dict(n=n,arm=arm,rows=len(batch[0]),updates=step,weights32=token(p),
                epochs=snapshots,norms=digest(plain(norms)),largest_norm=max(norms),
                clipped=sum(t>1 for t in norms),validation=held_scores,
                stored_cpu=sum(e['cost']['cpu'] for e in report['epochs']),
                stored_bytes=sum(e['bytes'] for e in report['epochs']))


def run(root,cache=None):
    configure()
    keys,arrays=arrays_at(root,cache)
    held=prepare([t[9000:] for t in arrays])
    bases={k:evaluate(initial(),held,t,False) for k,t in [('base',6),('extended',48)]}
    result=[trial(root,cache,arrays,held,arm,n,bases) for n in (100,1000,10000)
            for arm in ('trained','rotate')]
    return dict(arrays=keys,initial64=exact(initial().values()),runs=result,
                steps=sum(r['updates'] for r in result),epochs=sum(len(r['epochs']) for r in result))


if __name__=='__main__':
    print(plain(run(*map(Path,sys.argv[1:]))).decode())
