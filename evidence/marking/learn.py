"""Estimate the conditional harm of completing each location on a measured parent."""
import json,sys
from io import BytesIO
import torch
from torch import nn
import numpy as np
from .records import CACHE,canonical,digest,measure,pack,path,commit_once,require
from .value import entries
from gauge.train import checksum

STORE=CACHE/'learn'
ARMS=('live','shift','repeat')
STEPS=24


def new(h):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(528900+h)
    return nn.Sequential(nn.Linear(80,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,3))


def predict(net,features):
    with torch.no_grad():
        return (net(torch.from_numpy(features)*8)*16).numpy()


def intervals(d):
    j=0
    for n in d['coverage'][:,1]:
        require(n>=1,'no parent')
        yield slice(j,j+n)
        j+=n
    require(j==len(d['features']),'members')


def tensors(d,shift):
    loss=d['loss'].copy()
    if shift:
        for s in intervals(d):
            loss[s]=np.roll(loss[s].ravel(),1).reshape(-1,3)
    return torch.from_numpy(d['features'])*8,torch.tensor(loss,dtype=torch.float32)/16


def update(net,opt,d,generator,shift):
    x,y=tensors(d,shift)
    costs=[]
    for _ in range(STEPS):
        ids=torch.randint(len(x),(256,),generator=generator)
        pred=net(x[ids])
        loss=((pred-y[ids])**2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        costs.append([loss.item(),norm.item()])
    return costs


def validate(net,d):
    z=predict(net,d['features'])
    metrics=[]
    for s in intervals(d):
        y=d['loss'][s].ravel()
        j=int(z[s].argmin())
        fit=d['edits'][s,:,1].ravel()
        a=int(fit.argmin())
        metrics.append([j,a,int(y[j]),int(y[a]),float(y.mean()),int(y.min()),float(z[s].min())])
    return dict(rows=metrics,scores=digest(z.tobytes()),mse=float(((z-d['loss'])**2).mean()))


def save(net,h,m,n):
    v,sha=checksum(net)
    p=STORE/f'{h}-{m}-{n}.npz'
    if p.exists():
        with np.load(p,allow_pickle=False) as f:
            require(set(f.files)==set(v) and all(np.array_equal(f[k],t) for k,t in v.items()),'restart')
    else:
        buf=BytesIO()
        np.savez(buf,**v)
        commit_once(p,buf.getvalue())
    return sha


def experiment(h,m):
    net=new(h)
    opt=torch.optim.Adam(net.parameters(),lr=.0025)
    gen=torch.Generator().manual_seed(537100+h)
    hold,_=entries(h,10)
    ratings={}
    logs=[]
    for b in range(11):
        if b in (0,1,10):
            sha=save(net,h,m,b*100)
            ratings[str(b*100)]=dict(sha=sha,**validate(net,hold))
        if b<10:
            d,r=entries(h,0 if m=='repeat' else b)
            vals,c=measure(update,net,opt,d,gen,m=='shift')
            logs.append(dict(block=r['b'],history=r['history'],updates=vals,cost=c))
    return dict(h=h,arm=m,logs=logs,ratings=ratings)


def run(h):
    STORE.mkdir(parents=True,exist_ok=True)
    items={}
    for m in ARMS:
        p=STORE/f'{h}-{m}.json'
        if not p.exists():
            v,c=measure(experiment,h,m)
            commit_once(p,canonical(dict(v,all=c)))
        items[m]=json.loads(p.read_bytes())
    return items


def load(h,m,n):
    ref=json.loads((STORE/f'{h}-{m}.json').read_bytes())['ratings'][str(n)]
    net=new(h)
    with np.load(STORE/f'{h}-{m}-{n}.npz',allow_pickle=False) as f:
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
    require(checksum(net)[1]==ref['sha'],'prior')
    return net.eval(),ref['sha']


if __name__=='__main__':
    for g in map(int,sys.argv[1:]):
        run(g)
        print('trained',g,flush=True)
    if len(sys.argv)==1:
        data=[run(h) for h in range(8)]
        commit_once(path('learn'),pack(data))
        for m in ARMS:
            for p in ('0','100','1000'):
                rows=np.concatenate([v[m]['ratings'][p]['rows'] for v in data])
                print(m,p,rows.mean(0)[2:])
