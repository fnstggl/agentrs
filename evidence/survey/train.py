"""Fit one predictive updater per history on paid, later relative observations."""
from io import BytesIO
import json,sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from work.route import atomic
from .records import CACHE,digest,canonical,commit_once,require,measure,pack,path
from .practice import batch

LEVELS=(0,100,1000,10000)
ROOT=CACHE/'learn'


class Propagate(nn.Module):
    def __init__(self,width=16,steps=3):
        super().__init__()
        self.steps=steps
        self.width=width
        self.start=nn.Conv2d(2,width,1)
        self.mix=nn.Conv2d(width+2,width,3,padding=1,padding_mode='circular')
        self.end=nn.Conv2d(width,1,1)

    def forward(self,known):
        f=torch.stack([known,known.abs()],1)
        h=F.silu(self.start(f))
        for i in range(self.steps):
            h=F.silu(self.mix(torch.cat([h,f],1))+.5*h)
        return self.end(h)[:,0]


def init(seed,width=16,steps=3):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(819023+seed)
    return Propagate(width,steps)


def checkpoint(net):
    weights={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}
    seal=digest(b''.join(k.encode()+weights[k].tobytes() for k in sorted(weights)))
    z=BytesIO()
    np.savez(z,**weights)
    return z.getvalue(),seal


def cost_fn(logits,target):
    mask=target!=0
    return F.softplus(-target[mask]*logits[mask]).mean()


def evaluate(net,a,b):
    with torch.no_grad():
        scores=(net(a)-net(-a))*.5
        loss=cost_fn(scores,b)
        return dict(ce=float(loss),hits=int((scores*b>0).sum()),
                    size=int((b!=0).sum()),logits=digest(scores.numpy().tobytes()))


def experience(group,index):
    base=ROOT/f'paid-{group}'
    base.mkdir(exist_ok=True,parents=True)
    p=base/f'{index}.npz'
    if not p.exists():
        (a,b,info),fee=measure(batch,group,index)
        stream=BytesIO()
        np.savez(stream,a=a,b=b,info=np.frombuffer(canonical(dict(info,cost=fee)),np.uint8))
        commit_once(p,stream.getvalue())
    with np.load(p,allow_pickle=False) as z:
        a,b,info=z['a'],z['b'],json.loads(z['info'].tobytes())
    require(info['inputs']==digest(a.tobytes()) and info['future']==digest(b.tobytes()),'paid data')
    return a,b,info


def step(net,opt,group,index,kind):
    x,y,info=experience(group,index)
    a,b=map(lambda v:torch.from_numpy(v).float(),(x,y))
    before=evaluate(net,a,b)
    rng=np.random.default_rng([931057,group,index])
    if kind=='scramble':
        # Shift whole future / mask pairs to a different installation.
        b=torch.roll(b,1,0)
    losses,grad=[],[]
    for _ in range(2):
        for chosen in rng.permutation(len(a)).reshape(-1,20):
            opt.zero_grad(set_to_none=True)
            pred=net(a[chosen])
            loss=cost_fn(pred,b[chosen])
            loss.backward()
            g=nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
            grad.append(float(g))
    return dict(block=index,pre=before,loss=losses,gradient=grad,experience=info)


def run(group,kind,limit=100,tag=''):
    require(kind in ('live','scramble'),'training')
    loc=ROOT/f'{kind}{tag}-{group}'
    loc.mkdir(parents=True,exist_ok=True)
    p=loc/'resume.pt'
    net=init(group)
    opt=torch.optim.Adam(net.parameters(),lr=.002)
    records=[]
    if p.exists():
        data=torch.load(p,weights_only=True,map_location='cpu')
        net.load_state_dict(data['net'])
        opt.load_state_dict(data['opt'])
        records=data['records']
        require(data['kind']==kind and data['group']==group,'identity')
    while True:
        n=len(records)*100
        if n in LEVELS:
            raw,h=checkpoint(net)
            commit_once(loc/f'{n}.npz',raw)
            commit_once(loc/f'{n}.sha',h.encode())
        if len(records)>=limit:
            break
        v,cost=measure(step,net,opt,group,len(records),kind)
        records.append(dict(v,train=cost))
        if len(records)%5==0 or len(records)==1 or len(records)==limit:
            buf=BytesIO()
            torch.save(dict(kind=kind,group=group,net=net.state_dict(),opt=opt.state_dict(),
                            records=records),buf)
            atomic(p,buf.getvalue())
        if len(records) in (1,10,50,100):
            print(group,kind,len(records),records[-1]['pre']['ce'],cost,flush=True)
    return records


def load_net(group,kind,n,tag=''):
    loc=ROOT/f'{kind}{tag}-{group}'
    net=init(group)
    with np.load(loc/f'{n}.npz',allow_pickle=False) as z:
        net.load_state_dict({k:torch.from_numpy(z[k]) for k in z})
    net.eval()
    h=checkpoint(net)[1]
    require((loc/f'{n}.sha').read_text()==h,'weights')
    return net,h


def collect(kind):
    out=[]
    for g in range(8):
        loc=ROOT/f'{kind}-{g}'
        data=torch.load(loc/'resume.pt',weights_only=True,map_location='cpu')
        require(len(data['records'])==100 and data['group']==g and data['kind']==kind,'coverage')
        out.append(dict(group=g,kind=kind,records=data['records'],
                        hashes={str(n):load_net(g,kind,n)[1] for n in LEVELS}))
    commit_once(path('training-'+kind),pack(out))


if __name__=='__main__':
    if sys.argv[1]=='collect':
        collect(sys.argv[2])
    else:
        for g in map(int,sys.argv[3:]):
            run(g,sys.argv[1],int(sys.argv[2]))
