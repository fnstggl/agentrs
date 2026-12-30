"""CPU-only practice. Resume from whole deterministic blocks, keep checkpoints local."""
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lab.scoped_net import Buyer
from .practice import example
from .route import HERE, atomic, canonical, digest, require

CACHE = HERE/'.cache'
BLOCKS = (0,100,1000,10000)
SEED = 577
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def pack(rows):
    b = len(rows)
    arrays = [np.zeros((b,*s),dtype='f') for s in
              [(16,9),(64,14),(24,68),(),(24,),(64,), (64,2),(24,)]]
    seq,f,p,n,rvalid,valid,y,r = arrays
    for i,(a,feat,stats,actions,deltas,values,_) in enumerate(rows):
        seq[i,:len(a)] = a
        f[i] = feat
        p[i,:len(stats)] = stats
        n[i] = len(a)
        rvalid[i,:len(stats)] = 1
        valid[i] = actions
        y[i] = deltas*10
        r[i,:len(stats)] = np.asarray(values)*10
    data = [torch.from_numpy(a) for a in arrays]
    data[3:6] = [data[3].long(),data[4].bool(),data[5].bool()]
    return data


def loss(model,batch):
    q,r = model(*batch[:5])
    return ((q-batch[6])[batch[5]]**2).mean()+((r-batch[7])[batch[4]]**2).mean()


def hash_model(model):
    h = hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def diagnostics(model,b):
    q,r = model(*b[:5])
    flags = b[4]
    def lift(pred,target,valid):
        best = pred.masked_fill(~valid,-torch.inf).argmax(1)
        return float(target[torch.arange(len(best)),best].mean()/10)
    return dict(probe=[lift(q[:,:,i],b[6][:,:,1],b[5]) for i in (0,1)],
                fixed=lift(b[1][:,:,7],b[6][:,:,1],b[5]),
                retention=lift(r,b[7],flags), first=float(b[7][:,0].mean()/10),
                mse=float(loss(model,b)/100),
                calibration=[float(a[b[5]].mean()/10) for a in (q[:,:,1],b[6][:,:,1])],
                retention_mse=float(((r-b[7])[flags]**2).mean()/100),
                zero_mse=float((b[7][flags]**2).mean()/100))


def optimizer_step(model, opt, batch):
    opt.zero_grad()
    err = loss(model,batch)
    err.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    opt.step()
    return float(err.detach()), float(norm)


def gradient_check(model,b):
    model.zero_grad()
    loss(model,b).backward()
    p = model.action[-1].bias
    index = int(p.grad.abs().argmax())
    exact = float(p.grad[index])
    with torch.no_grad():
        old = p[index].clone()
        def f(h):
            p[index] = old+h
            return float(loss(model,b))
        approx = (f(.002)-f(-.002))/.004
        p[index] = old
    require(abs(exact-approx)<.002 and abs(exact)>1e-6, 'gradient')
    return [exact,approx]


def path(kind,n):
    return CACHE/f'{kind}-{n}.pt'


def load(kind,n):
    data = torch.load(path(kind,n),map_location='cpu',weights_only=True)
    model = Buyer(**data['config'])
    model.load_state_dict(data['weights'])
    require(hash_model(model)==data['hash'], 'weights')
    return model.eval()


def train(kind, stop):
    config = dict(recurrent=kind!='flat',iterations=2 if kind=='iterate' else 1,
                  width=64 if kind=='narrow' else 128)
    torch.manual_seed(SEED)
    model = Buyer(**config)
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    val = pack([example(1000000+i) for i in range(96)])
    desc = digest(b''.join(Path(p).read_bytes() for p in
                      ['lab/scoped.py','lab/g2_live.py','lab/scoped_net.py','work/practice.py','work/teach.py']))
    for j,n in enumerate(BLOCKS):
        start,wall = time.process_time(),time.monotonic()
        file = path(kind,n)
        if file.exists():
            previous = torch.load(file,map_location='cpu',weights_only=True)
            require(previous['source']==desc,'stale training checkpoint')
            model.load_state_dict(previous['weights'])
            opt.load_state_dict(previous['optimizer'])
            report = previous['log']
        else:
            report = dict(episodes=n,params=sum(p.numel() for p in model.parameters()),
                          config=config,source=desc,kind=kind)
            if n == 0:
                report['grad'] = gradient_check(model,val)
            else:
                lo = BLOCKS[j-1]
                # Use the last frozen investigator to refresh practice prefixes.
                # Paired continuation uses the identical conventional second buyer.
                samples = [example(seed, model if lo else None) for seed in range(lo,n)]
                batch = pack(samples)
                details = [r[-1] for r in samples]
                report['unique'] = len(set(r['signature'] for r in details))
                report['work'] = {k:sum(r[k] for r in details)
                                  for k in ('choices','second','inspections','prefix','retentions')}
                report['joint'] = float(np.mean([r['joint'] for r in details]))
                report['setup_cpu'] = time.process_time()-start
                rng = torch.Generator().manual_seed(SEED+n)
                if kind == 'scrambled':
                    perm = torch.randperm(len(samples),generator=rng)
                    batch[6],batch[7] = batch[6][perm],batch[7][perm]
                # Learned schedule uses no evaluation replies.
                with torch.no_grad():
                    means = batch[6][:,:,1].sum(0)/batch[5].sum(0).clamp_min(1)
                    model.blind.copy_(means[None].expand(24,-1))
                curve = []
                for epoch in range(12 if n==100 else 5 if n==1000 else 2):
                    for idx in torch.randperm(len(samples),generator=rng).split(64):
                        curve.append(optimizer_step(model,opt,[x[idx] for x in batch]))
                report['steps'] = len(curve)
                report['first_last'] = [curve[0],curve[-1]]
            report.update(hash=hash_model(model), validation=diagnostics(model,val),
                          cpu=time.process_time()-start,wall=time.monotonic()-wall)
            buf = io.BytesIO()
            torch.save(dict(config=config,weights=model.state_dict(),optimizer=opt.state_dict(),
                            log=report,hash=report['hash'],source=desc),buf)
            atomic(file,buf.getvalue())
        print(json.dumps(report),flush=True)
        if n == stop:
            return


if __name__ == '__main__':
    train(sys.argv[1],int(sys.argv[2]))
