"""CPU-only unrolled solver training, saved at complete deterministic blocks."""
from pathlib import Path
from time import process_time,monotonic
import io
import json
import sys
import resource
import torch
import numpy as np

from lab.path_learn import Inverse
from lab.graph import check
from work.route import canonical,atomic,digest,commit_once
from work.teach import hash_model
from .experience import panel,matrix
from .pilot import ROOT,TMP

STEPS=(0,100,1000,10000)
CASES=range(20,28)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def dataset(h):
    f=TMP/f'paid-{h}.npz'
    if not f.exists():
        t=process_time()
        keys,ys,cost=panel(h,0,10000)
        val,vys,vfee=panel(h,16000,96)
        buf=io.BytesIO()
        np.savez(buf,keys=keys,ys=ys,cost=cost,val=val,vys=vys,vfee=vfee,elapsed=process_time()-t)
        atomic(f,buf.getvalue())
    with np.load(f,allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def batch(keys,ys,n,shuffle=False):
    idx=keys.astype(np.int64)
    data=matrix()
    z=(ys-ys[:,:1])/(ys[:,1:2]-ys[:,:1])
    target=z[:,32:]
    if shuffle:
        target=np.roll(target,1,axis=0)
    return [torch.tensor(x,dtype=torch.float32) for x in
            (data[idx[:,:n]],z[:,:n],data[idx[:,32:]],target)]


def errors(model,tensors):
    x,y,future,target=tensors
    w=model(x,y)
    pred=(future@w.unsqueeze(-1)).squeeze(-1)
    return pred-target


def loss(model,tensors):
    # Smooth absolute prediction loss on independently paid future responses.
    return torch.sqrt(errors(model,tensors)**2+.0001).mean()


@torch.no_grad()
def assess(model,b):
    e=errors(model,b).abs()
    return [float(e.mean()),float((e<=.02).float().mean())]


def finite(model,b):
    # Probe one nonzero learned update parameter independently of the optimizer.
    ref=Inverse(**model.config).double()
    ref.load_state_dict(model.state_dict())
    example=[v[:6].double() for v in b]
    loss(ref,example).backward()
    layer=ref.local[0].weight
    index=int(layer.grad.abs().argmax())
    actual=float(layer.grad.flatten()[index])
    with torch.no_grad():
        w=layer.flatten()
        init=float(w[index])
        def value(d):
            w[index]=init+d
            return float(loss(ref,example))
        numerical=(value(1.e-5)-value(-1.e-5))/2.e-5
    check(abs(actual)>1.e-9 and abs(actual-numerical)<1.e-6)
    return [actual,numerical]


def path(h,mode,n):
    return TMP/f'model-{mode}-{h}-{n}.pt'


def create(config):
    model=Inverse(**config)
    model.config=config
    return model


def load(h,mode='live',n=10000):
    bundle=torch.load(path(h,mode,n),weights_only=True,map_location='cpu')
    model=create(bundle['config'])
    model.load_state_dict(bundle['weights'])
    check(hash_model(model)==bundle['hash'])
    return model.eval()


def train(h,mode,stop):
    check(h in CASES and mode in ('live','flat','shuffle','narrow','once','four') and stop in STEPS)
    TMP.mkdir(exist_ok=True)
    data=dataset(h)
    torch.manual_seed(32516+h)
    config=dict(width=64 if mode=='narrow' else 128,flat=mode=='flat',
                rounds={'once':1,'four':4}.get(mode,2))
    model=create(config)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    val=batch(data['val'],data['vys'],16)
    signature=digest(b''.join(Path(f).read_bytes() for f in ('lab/path_learn.py','lab/path_memory.py',
         'rheology/teach.py','rheology/experience.py','rheology/host.py')))
    start=0
    for last in STEPS:
        if last>stop:
            break
        file=path(h,mode,last)
        if file.exists():
            bundle=torch.load(file,weights_only=True,map_location='cpu')
            check(bundle['source']==signature and bundle['config']==config)
            model.load_state_dict(bundle['weights'])
            opt.load_state_dict(bundle['optimizer'])
            check(bundle['hash']==hash_model(model))
        else:
            t,w=process_time(),monotonic()
            costs=[]
            for j in range(start,last,25):
                n=(8,12,16,16,24,32)[(j//25)%6]
                b=batch(data['keys'][j:j+25],data['ys'][j:j+25],n,mode=='shuffle')
                opt.zero_grad()
                value=loss(model,b)
                value.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                check(bool(torch.isfinite(norm)))
                opt.step()
                costs.append([float(value.detach()),float(norm)])
            stats=dict(group=h,mode=mode,start=start,n=last,source=signature,config=config,
                    validation=assess(model,val),gradient=finite(model,val) if last==0 else None,
                    hash=hash_model(model),mean=np.mean(costs,axis=0).tolist() if costs else None,
                    cpu=process_time()-t,wall=monotonic()-w,peak=resource.getrusage(0).ru_maxrss,
                    collected=float(data['elapsed']),full_price=int(data['cost']),vfee=int(data['vfee']),
                    data=digest(data['keys'][:last].tobytes()+data['ys'][:last].tobytes()))
            bundle=dict(source=signature,weights=model.state_dict(),optimizer=opt.state_dict(),
                        config=config,hash=stats['hash'],stats=stats)
            buf=io.BytesIO()
            torch.save(bundle,buf)
            atomic(file,buf.getvalue())
        commit_once(TMP/f'meta-{mode}-{h}-{last}.json',canonical(bundle['stats']))
        print(h,mode,last,bundle['stats']['validation'],flush=True)
        start=last


if __name__=='__main__':
    for h in map(int,sys.argv[3:]):
        train(h,sys.argv[1],int(sys.argv[2]))
