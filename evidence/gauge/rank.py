"""Predict paired loss reductions for typed edits before later probes arrive."""
from io import BytesIO
import json,sys
import numpy as np
import torch
from torch import nn
from .records import commit_once,require,digest,measure,pack,canonical,path,CACHE
from .returns import read_block,SIZE
from .train import checksum

VARIANTS=('both','early','misplaced')
STORE=CACHE/'ranking'


def start(g):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(10019+g)
    return nn.Sequential(nn.Linear(67,48),nn.SiLU(),nn.Linear(48,16),nn.SiLU(),nn.Linear(16,1))


def target(scores,mask,method):
    y=scores[...,0] if method=='early' else scores.mean(2)
    advantage=y[:,:1]-y
    if method=='misplaced':
        for d,m in zip(advantage,mask):
            d[m]=np.roll(d[m],1)
    return (100*advantage).astype(np.float32)


def assess(out,mask,loss):
    q=np.where(mask,out,-np.inf).argmax(1)
    truth=loss.mean(2)
    j=np.arange(len(q))
    err=truth[j,q]
    best=np.where(mask,truth,1).min(1)
    return dict(choices=q.tolist(),ceiling=best.tolist(),error=err.tolist(),first=truth[:,0].tolist(),
                best=int((err==best).sum()),regret=float(np.mean(err-best)),
                correct=int((err<truth[:,0]).sum()),worse=int((err>truth[:,0]).sum()),
                seal=digest(out.tobytes()))


def arrays(g):
    blocks=[read_block(g,i)[0] for i in range(SIZE)]
    x,m,l=[np.concatenate([b[k] for b in blocks]) for k in ('features','mask','loss')]
    selected=x[:2000][m[:2000]].astype(np.float64)
    mu=selected.mean(0).astype(np.float32)
    sd=np.maximum(selected.std(0),.001).astype(np.float32)
    return np.clip((x-mu)/sd,-8,8),m,l,mu,sd


def train(g,d,method):
    x,m,l,mu,sd=d
    net=start(g)
    first=checksum(net)[1]
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    rng=np.random.default_rng([85215,g])
    z=target(l[:2000],m[:2000],method)
    samples=[]
    X=torch.from_numpy(x)
    mask=torch.from_numpy(m)
    y=torch.from_numpy(z)
    for j in range(8):
        for ix in rng.permutation(2000).reshape(-1,100):
            opt.zero_grad(set_to_none=True)
            active=mask[ix]
            pred=net(X[ix]).squeeze(-1)
            delta=pred-y[ix]
            err=(delta.square()*active).sum(1)/active.sum(1)
            loss=err.mean()
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),10.,error_if_nonfinite=True)
            opt.step()
            samples.append([loss.item(),grad.item()])
    with torch.no_grad():
        forecast=net(X[2000:]).squeeze(-1).numpy()
    stat=assess(forecast,m[2000:],l[2000:])
    values,h=checksum(net)
    buf=BytesIO()
    np.savez(buf,**values,mu=mu,sd=sd)
    commit_once(STORE/f'{g}-{method}.npz',buf.getvalue())
    return dict(start=first,net=h,scaling=digest(mu.tobytes()+sd.tobytes()),
                practice=digest(z.tobytes()),held=stat,steps=samples)


def run(g):
    STORE.mkdir(parents=True,exist_ok=True)
    p=STORE/f'{g}.json'
    if p.exists():
        return
    d,cost=measure(arrays,g)
    arms={}
    for m in VARIANTS:
        v,c=measure(train,g,d,m)
        arms[m]=dict(v,cost=c)
        print(g,m,round(v['held']['regret'],6),v['held']['best'],flush=True)
    commit_once(p,canonical(dict(group=g,load=cost,methods=arms)))


def load(g,m):
    a=json.loads((STORE/f'{g}.json').read_bytes())
    ref=a['methods'][m]
    net=start(g)
    with np.load(STORE/f'{g}-{m}.npz',allow_pickle=False) as w:
        net.load_state_dict({k:torch.from_numpy(w[k]) for k in net.state_dict()})
        mu,sd=w['mu'],w['sd']
    require(a['group']==g and checksum(net)[1]==ref['net'] and
            digest(mu.tobytes()+sd.tobytes())==ref['scaling'],'selector')
    return net.eval(),mu,sd,ref['net']


def predict(features,model):
    net,mu,sd,_=model
    x=np.clip((features-mu)/sd,-8,8)
    with torch.no_grad():
        return net(torch.from_numpy(x)).squeeze(-1).numpy()


if __name__=='__main__':
    if len(sys.argv)==1:
        commit_once(path('ranking'),pack([json.loads((STORE/f'{j}.json').read_bytes()) for j in range(8)]))
    for g in map(int,sys.argv[1:]):
        run(g)
