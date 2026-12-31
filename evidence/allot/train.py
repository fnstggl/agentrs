"""Deterministic optimizer with one atomic checkpoint per epoch."""
import json
from pathlib import Path
from io import BytesIO
import sys
import numpy as np
import torch
from torch.nn import functional as f
from lab.allot_normal import Normal,forecasts
from .learning_data import load
from .evidence import signs
from .collect import CACHE,ROOT,measure
from work.route import canonical,digest,require,commit_once

INIT = 280284
ARMS = ('trained','once','rotate')


def create():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(INIT)
    return Normal()


def token(net):
    return digest(b''.join(v.detach().numpy().astype('<f4').tobytes()
                           for v in net.state_dict().values()))


def batches(lo,hi,rotate):
    ids,p,q,y = load(lo,hi)
    return tuple(map(torch.from_numpy,(signs(ids),p,signs(q),np.roll(y,1,axis=0) if rotate else y)))


def filename(arm,n,epoch):
    return CACHE/'nets'/f'{arm}-{n}-{epoch}.pt'


def accuracy(net,batch,steps=4,analytic=False):
    with torch.no_grad():
        z,p,q,y = batch
        logits = forecasts(net,z,p,q,steps,analytic)
        return [dict(correct=int(((v>=0)==y.bool()).sum()),
                     total=y.numel(),log_loss=float(f.binary_cross_entropy_with_logits(v,y)),
                     brier=float((v.sigmoid()-y).square().mean())) for v in logits]


def epoch(net,opt,batch,n,arm,iteration):
    steps = 1 if arm=='once' else 4
    generator = torch.Generator().manual_seed(8171+iteration)
    indices = torch.randperm(len(batch[0]),generator=generator)
    losses,hashes = [],[]
    for ids in indices.split(90):
        z,p,q,y = [v[ids] for v in batch]
        opt.zero_grad(set_to_none=True)
        logits = forecasts(net,z,p,q,steps)
        loss = f.binary_cross_entropy_with_logits(logits,y[None].expand_as(logits))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        hashes.append(token(net))
    return dict(losses=losses,steps=hashes,order=digest(indices.numpy().tobytes()))


def restore(arm,n,iteration=8):
    net = create()
    if iteration:
        raw = torch.load(filename(arm,n,iteration),map_location='cpu',weights_only=True)
        net.load_state_dict(raw['net'])
        require(token(net)==raw['report']['steps'][-1],'checkpoint')
    net.eval()
    return net


def run(arm,n,limit=8):
    require(arm in ARMS and n in (100,1000,10000) and 1<=limit<=8,'run')
    folder = CACHE/'nets'
    folder.mkdir(parents=True,exist_ok=True)
    net = create()
    init = token(net)
    opt = torch.optim.Adam(net.parameters(),lr=.003)
    training = batches(0,n,arm=='rotate')
    reports = []
    for i in range(1,limit+1):
        path = filename(arm,n,i)
        if not path.exists():
            report,cost = measure(epoch,net,opt,training,n,arm,i)
            buffer = BytesIO()
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),report=report,cost=cost),buffer)
            commit_once(path,buffer.getvalue())
        payload = torch.load(path,map_location='cpu',weights_only=True)
        opt.load_state_dict(payload['opt'])
        net.load_state_dict(payload['net'])
        require(token(net)==payload['report']['steps'][-1],'serialization')
        reports.append(dict(**payload['report'],cost=payload['cost'],bytes=path.stat().st_size))
    if limit<8:
        return
    val = batches(10000,10500,False)
    result = dict(epochs=reports,arm=arm,n=n,start=init,trained=token(net),
                  params=sum(p.numel() for p in net.parameters()),
                  validation=accuracy(net,val,1 if arm=='once' else 4),
                  analytic=accuracy(create(),val,1,True),initial=accuracy(create(),val))
    print(arm,n,result['validation'][-1],sum(r['cost']['cpu'] for r in reports),flush=True)
    commit_once(ROOT/f'train-{arm}-{n}.json',canonical(result)+b'\n')


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 8)
