"""Reconstruct three training conditions independently of the original network and training loop."""
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F


def check(x,label):
    if not x:
        raise ValueError(label)


def plain(x):
    return json.dumps(x,allow_nan=False,sort_keys=True,separators=(',',':')).encode()


def digest(data):
    return sha256(data).hexdigest()


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def decode(matrix):
    bits=matrix[...,None]&(1<<np.arange(16))
    return torch.tensor(np.where(bits>0,1.,-1.),dtype=torch.float32)


def prepare(arrays,rotate=False):
    ids,prob,questions,answers=arrays
    if rotate:
        answers=np.concatenate([answers[-1:],answers[:-1]])
    return decode(ids),torch.from_numpy(prob),decode(questions),torch.from_numpy(answers)


def parameters():
    g=torch.Generator().manual_seed(280284)
    p=dict(temperature=torch.tensor(.5,requires_grad=True),
           strength=torch.tensor(.5,requires_grad=True),
           masks=torch.tensor(list(product((0.,1.),repeat=3))))
    shapes=[('cell.weight_ih',(48,9)),('cell.weight_hh',(48,16)),('cell.bias_ih',(48,)),
            ('cell.bias_hh',(48,)),('update.weight',(1,16)),('update.bias',(1,))]
    for k,shape in shapes:
        p[k]=torch.empty(*shape).uniform_(-.25,.25,generator=g).requires_grad_()
    return p


def token(p):
    return digest(b''.join(v.detach().numpy().astype('<f4').tobytes() for v in p.values()))


def forward(p,z,prob,q,steps,baseline=False):
    B,N,K,D=z.shape
    M=p['masks']
    init=2*(prob@M)-1
    evidence=torch.log(prob.clamp_min(1.e-20))
    normal=torch.zeros(B,D)
    design=z.reshape(B,N*K,D)
    hidden=torch.zeros(B*N*K,16)
    outputs=[]
    for t in range(steps):
        if baseline:
            coef=init
        else:
            projection=torch.bmm(design,normal.unsqueeze(-1)).view(B,N,K)
            scaled=projection*1.8
            weights=torch.softmax(evidence+scaled@M.T,dim=-1)
            target=2*(weights@M)-1
            prior=torch.tanh(scaled*.5)
            diff=target-prior
            stage=torch.full_like(diff,t/3)
            incoming=torch.stack([init,init.abs(),projection,prior,target,diff,
                                  torch.abs(diff),init*projection,stage],dim=-1)
            hidden=torch._VF.gru_cell(incoming.view(-1,9),hidden,p['cell.weight_ih'],
                                      p['cell.weight_hh'],p['cell.bias_ih'],p['cell.bias_hh'])
            message=F.linear(hidden,p['update.weight'],p['update.bias'])
            coef=diff+message.view(B,N,K)
        # Match the c,p order of the two contracted indices in the published
        # einsum. Reversing that order changes low bits of the gradient.
        values=z.transpose(1,2).reshape(B,N*K,D).transpose(1,2)
        messages=coef.transpose(1,2).reshape(B,N*K,1)
        direction=torch.bmm(values,messages).squeeze(-1)/math.sqrt(N*K)
        latent=direction+(p['strength']*2)*normal
        normal=latent/torch.linalg.vector_norm(latent,dim=1,keepdim=True).clamp_min(1.e-6)
        outputs.append(normal)
    path=torch.stack(outputs).transpose(0,1)
    logits=torch.bmm(path,q.transpose(1,2)).transpose(0,1)
    return logits*torch.exp(p['temperature']).clamp(.1,10.)


@torch.no_grad()
def held(p,batch,steps,baseline=False):
    x,prob,q,y=batch
    scores=[]
    logits=forward(p,x,prob,q,steps,baseline)
    for z in logits:
        scores.append(dict(total=y.numel(),correct=int(((z>=0)==(y>0)).sum()),
                           log_loss=float(F.binary_cross_entropy_with_logits(z,y)),
                           brier=float(((z.sigmoid()-y)**2).mean())))
    return scores,digest(logits.numpy().astype('<f4').tobytes())


@torch.no_grad()
def padding(p,batch,steps):
    # Post hoc sensitivity on the same measured practice labels.
    x,prob,q,y=batch
    base=forward(p,x,prob,q,steps)[-1]>=0
    altered=x.clone()
    altered[:,0,1:]=0
    other=forward(p,altered,prob,q,steps)[-1]>=0
    return dict(changes=int((other!=base).sum()),correct=int((other==y.bool()).sum()))


def update(p,states,batch,steps,j):
    x,prob,q,y=batch
    logits=forward(p,x,prob,q,steps)
    target=y.unsqueeze(0).expand_as(logits)
    loss=F.binary_cross_entropy_with_logits(logits,target)
    trainable=[v for v in p.values() if v.requires_grad]
    gradient=torch.autograd.grad(loss,trainable)
    norm=torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gradient]))
    check(torch.isfinite(norm),'finite gradients')
    clip=(1/(norm+1.e-6)).clamp_max(1.)
    with torch.no_grad():
        for value,g,(m,v) in zip(trainable,gradient,states,strict=True):
            g.mul_(clip)
            m.lerp_(g,1.-.9)
            v.mul_(.999).addcmul_(g,g,value=1.-.999)
            denom=v.sqrt().div_(math.sqrt(1.-.999**j)).add_(1.e-8)
            value.addcdiv_(m,denom,value=-.003/(1.-.9**j))
    return float(loss.detach()),float(norm)


def check_file(file,p,opt,report,step):
    data=torch.load(file,map_location='cpu',weights_only=True)
    check(file.stat().st_size==report['bytes'] and data['cost']==report['cost'],'epoch metadata')
    check(data['report']=={k:report[k] for k in ('losses','steps','order')},'epoch record')
    check(list(data['net'])==list(p) and all(torch.equal(data['net'][k],v) for k,v in p.items()),
          'weights')
    config,=data['opt']['param_groups']
    check(config['lr']==.003 and config['betas']==(.9,.999) and config['eps']==1.e-8
          and config['weight_decay']==0 and not config['amsgrad'] and not config['maximize']
          and config['params']==list(range(8)),'optimizer settings')
    for i,(m,v) in enumerate(opt):
        s=data['opt']['state'][i]
        check(int(s['step'])==step and torch.equal(m,s['exp_avg']) and
              torch.equal(v,s['exp_avg_sq']),'moments')


def trial(root,cache,n,arm,arrays,held_set):
    path=root/f'train-{arm}-{n}.json'
    record=json.loads(path.read_bytes())
    p=parameters()
    batch=prepare([s[:n*9//10] for s in arrays],arm=='rotate')
    steps=1 if arm=='once' else 4
    check(len(batch[0])==n*9//10,'training count')
    check(record['arm']==arm and record['n']==n and record['start']==token(p) and
          len(record['epochs'])==8,'identity')
    check(record['params']==sum(x.numel() for x in p.values() if x.requires_grad),'params')
    trainable=[x for x in p.values() if x.requires_grad]
    opt=[(torch.zeros_like(t),torch.zeros_like(t)) for t in trainable]
    j=0
    norms=[]
    charges=[]
    for epoch in range(1,9):
        path_local=cache/'nets'/f'{arm}-{n}-{epoch}.pt' if cache else None
        report=record['epochs'][epoch-1]
        schedule=torch.Generator().manual_seed(8171+epoch)
        perm=torch.randperm(len(batch[0]),generator=schedule)
        check(digest(perm.numpy().tobytes())==report['order'],'order')
        for ix,expected,identity in zip(perm.split(90),report['losses'],report['steps'],strict=True):
            j+=1
            loss,norm=update(p,opt,tuple(t[ix] for t in batch),steps,j)
            if loss!=expected or token(p)!=identity:
                raise ValueError((arm,n,epoch,j,loss,expected,token(p),identity))
            norms.append(norm)
        if path_local:
            check_file(path_local,p,opt,report,j)
        charges.append((report['bytes'],report['cost']['cpu'],report['cost']['wall'],report['cost']['kib']))
    scores,h=held(p,held_set,steps)
    check(record['trained']==token(p) and scores==record['validation'],'held validation')
    check(held(parameters(),held_set,4)[0]==record['initial'],'initial')
    check(held(parameters(),held_set,1,True)[0]==record['analytic'],'analytic')
    return dict(arm=arm,n=n,updates=j,rows=len(batch[0]),validation=scores,logits=h,weights=token(p),
                omit_dummy=padding(p,held_set,steps),
                moments=digest(b''.join(z.numpy().tobytes() for pair in opt for z in pair)),
                gradients=digest(plain(norms)),clipped=sum(z>1 for z in norms),max_norm=max(norms),
                epoch_bytes=sum(x[0] for x in charges),stored_cpu=sum(x[1] for x in charges),
                stored_wall=sum(x[2] for x in charges),stored_kib=max(x[3] for x in charges))


def report(features,held_set,results):
    return dict(arrays=features['arrays'],initial=held(parameters(),held_set,4)[0],
                analytic=held(parameters(),held_set,1,True)[0],
                initial_weights=token(parameters()),updates=sum(x['updates'] for x in results),
                epoch_bytes=sum(x['epoch_bytes'] for x in results),
                stored_cpu=sum(x['stored_cpu'] for x in results),runs=results)


def run(root,cache=None):
    if __package__:
        from . import normal_inputs as inputs
    else:
        import normal_inputs as inputs
    configure()
    features,arrays=inputs.load(root,cache)
    holdout=prepare([s[9000:] for s in arrays])
    experiments=[trial(root,cache,n,arm,arrays,holdout)
                 for n in (100,1000,10000) for arm in ('trained','once','rotate')]
    return report(features,holdout,experiments)


if __name__=='__main__':
    print(plain(run(*map(Path,sys.argv[1:]))).decode())
