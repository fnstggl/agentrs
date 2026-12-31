"""Fit a purchase value from the public context and counterfactual clone loss."""
from io import BytesIO
import json,sys
import torch
from torch import nn
import numpy as np
from .records import CACHE,path,commit_once,pack,canonical,measure,require,digest
from .probe import BLIND,block
from .train import checksum

TRAINED=('horizon','myopic','scrambled','blind')
POLICIES=(*TRAINED,'variance','joint')
ROOT=CACHE/'action'


def init(g,d):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(952180+g)
    return nn.Sequential(nn.Linear(d,32),nn.Tanh(),nn.Linear(32,1))


def inputs(g):
    rows=[block(g,i)[1] for i in range(12)]
    return tuple(np.concatenate([r[m] for r in rows]) for m in ('features','value','variance'))


def assess(v,s):
    ix=s.argmax(1)
    actual=v[np.arange(len(v)),ix]
    return dict(choices=ix.tolist(),hits=int((actual[:,1]==v[:,:,1].max(1)).sum()),
                utility=actual.mean(0).tolist(),outcomes=actual.tolist(),
                forecasts=s.tolist(),lock=digest(s.tobytes()))


def train(g,m,d):
    x,v,_=d
    if m=='blind':
        x=x[:,:,:BLIND]
    mu=x[:1000].astype(np.float64).mean((0,1)).astype(np.float32)
    sd=np.maximum(x[:1000].astype(np.float64).std((0,1)),.0001).astype(np.float32)
    a=torch.from_numpy(np.clip((x-mu)/sd,-6,6))
    y=v[:1000,:,0 if m=='myopic' else 1]
    if m=='scrambled':
        y=np.roll(y,1,1)
    y=torch.from_numpy(y.astype(np.float32))*100
    net=init(g,x.shape[2])
    opt=torch.optim.Adam(net.parameters(),lr=.004)
    rng=np.random.default_rng([472499,g])
    curve=[]
    for epoch in range(10):
        for ix in rng.permutation(1000).reshape(-1,50):
            opt.zero_grad(set_to_none=True)
            diff=net(a[ix]).squeeze(-1)-y[ix]
            loss=(diff-diff.mean(1,keepdim=True)).square().mean()+.05*diff.square().mean()
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            curve.append([float(loss.detach()),float(norm)])
    with torch.no_grad():
        pred=net(a[1000:]).squeeze(-1).numpy()/100
    report=assess(v[1000:],pred)
    w,h=checksum(net)
    buf=BytesIO()
    np.savez(buf,**w,mu=mu,sd=sd)
    commit_once(ROOT/f'{g}-{m}.npz',buf.getvalue())
    return dict(sha=h,normalization=digest(mu.tobytes()+sd.tobytes()),curve=curve,held=report)


def run(g):
    ROOT.mkdir(exist_ok=True,parents=True)
    p=ROOT/f'{g}.json'
    if p.exists():
        return
    data,c=measure(inputs,g)
    h=data[1][1000:]
    rows={}
    for m in TRAINED:
        v,b=measure(train,g,m,data)
        rows[m]=dict(v,fee=b)
    rows['variance']=dict(held=assess(h,data[2][1000:]))
    print(g,[r['held']['hits'] for r in rows.values()],flush=True)
    commit_once(p,canonical(dict(group=g,fee=c,arms=rows,random=h.mean((0,1)).tolist(),
            best=h.max(1).mean(0).tolist())))


def load(g,m):
    info=json.loads((ROOT/f'{g}.json').read_bytes())
    r=info['arms'][m]
    with np.load(ROOT/f'{g}-{m}.npz',allow_pickle=False) as z:
        mu,sd=z['mu'],z['sd']
        net=init(g,len(mu))
        net.load_state_dict({k:torch.from_numpy(z[k]) for k in net.state_dict()})
    require(info['group']==g and checksum(net)[1]==r['sha'] and
            digest(mu.tobytes()+sd.tobytes())==r['normalization'],'action parameters')
    return net.eval(),mu,sd,r['sha']


def predict(policy,x):
    net,mu,sd,h=policy
    with torch.no_grad():
        data=torch.from_numpy(np.clip((x[...,:len(mu)]-mu)/sd,-6,6))
        return net(data).squeeze(-1).numpy()/100


if __name__=='__main__':
    if len(sys.argv)==1:
        commit_once(path('action'),pack([json.loads((ROOT/f'{g}.json').read_bytes()) for g in range(8)]))
    for g in map(int,sys.argv[1:]):
        run(g)
