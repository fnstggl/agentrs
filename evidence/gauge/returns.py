"""Buy fresh analog histories. Price the same proposed structure twice on held orders."""
from io import BytesIO
import sys,json
import numpy as np
import torch
from .practice import schedule,replies,BATCH
from .port import price
from .train import load
from .induce import evidence,nearest
from .buyer import inflate,patterns
from .edits import explore,forecast,fit,predict
from .records import CACHE,pack,canonical,require,measure,digest,path,commit_once

ROOT=CACHE/'returns'
SIZE=22


def purchase(group,i):
    g=900+group
    rng=np.random.default_rng([734905,group,i])
    x=schedule(g,i)
    templates=np.array([[inflate(t,j) for t in patterns()] for j in range(8)],np.int16)
    order=rng.random((BATCH//2,3,8)).argsort(2).reshape(BATCH//2,24)[:,:22]
    x[1::2,2:24]=templates[order,rng.integers(16,size=order.shape)]
    x[:,24:]=rng.integers(36,size=(BATCH,8,8),dtype=np.int16)
    internal=x.copy()
    internal[::5]=32+x[::5]%4
    y=replies(internal,g,i)
    return x,y


def compare(net,x,y):
    with torch.no_grad():
        w=net(evidence(torch.tensor(x[:,:16]).long(),torch.tensor(y[:,:16])))
        weights=nearest(w).numpy().astype(np.int16)
    bank,mask,features,head,_,_,z=explore(weights,x[:,:16],y[:,:16])
    tail=forecast(bank,x[:,16:])
    joint=np.concatenate((z,tail[:,:,:8]),axis=2)
    second,_=fit(joint,y[:,:24])
    def utility(h):
        p=predict(h,tail[:,:,8:])
        return ((p-y[:,None,24:])**2).mean((2,3))
    error=np.stack([utility(head),utility(second)],-1)
    return dict(inputs=x,replies=y,weights=weights,mask=mask,features=features,loss=error)


def run(g):
    root=ROOT/str(g)
    root.mkdir(parents=True,exist_ok=True)
    (net,h),opening=measure(load,g,'live',10000)
    for i in range(SIZE):
        f=root/f'{i}.npz'
        if f.exists():
            continue
        (x,y),buy=measure(purchase,g,i)
        arrays,c=measure(compare,net,x,y)
        info=dict(group=g,block=i,prior=h,load=opening,buy=buy,fit=c,
                  charge={k:BATCH*v for k,v in price(32).items()},
                  seals={name:digest(z.tobytes()) for name,z in arrays.items()})
        buf=BytesIO()
        np.savez(buf,info=np.frombuffer(canonical(info),np.uint8),**arrays)
        commit_once(f,buf.getvalue())
    print(g,flush=True)


def read_block(g,i):
    with np.load(ROOT/str(g)/f'{i}.npz',allow_pickle=False) as f:
        info=json.loads(f['info'].tobytes())
        data={k:f[k] for k in info['seals']}
        require(info['group']==g and info['block']==i and
                all(digest(v.tobytes())==info['seals'][k] for k,v in data.items()),'block')
    return data,info


def collect():
    groups=[]
    for g in range(8):
        blocks=[]
        for i in range(SIZE):
            d,t=read_block(g,i)
            err=d['loss']
            mask=d['mask']
            blocks.append(dict(t,viable=mask.sum(1).tolist(),mean=err[:,0].mean(0).tolist(),
                    floor=np.where(mask[:,:,None],err,1).min(1).mean(0).tolist(),
                    best=err.mean(2).argmin(1).tolist()))
        groups.append(blocks)
    commit_once(path('returns'),pack(groups))


if __name__=='__main__':
    if len(sys.argv)==1:
        collect()
    for g in map(int,sys.argv[1:]):
        run(g)
