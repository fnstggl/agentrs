"""Continue after a sealed value block. Keep the earlier 100/1,000 evidence immutable."""
import json,sys
import numpy as np
from .records import commit_once,canonical,path,pack,require,measure


def buy(h):
    from .value import report
    for b in range(11,101):
        report(h,b)
        if b%10==0:
            print('practice',h,b,flush=True)


def extend(h,m):
    import torch
    from .learn import new,STORE,update,checksum,entries,validate,save
    root=STORE/f'{h}-{m}.json'
    before=json.loads(root.read_bytes())
    net=new(h)
    opt=torch.optim.Adam(net.parameters(),lr=.0025)
    gen=torch.Generator().manual_seed(537100+h)
    logs=[]
    for b in (*range(10),*range(11,101)):
        d,r=entries(h,0 if m=='repeat' else b)
        vals,c=measure(update,net,opt,d,gen,m=='shift')
        if b<10:
            require(before['logs'][b]['updates']==vals and r['history']==before['logs'][b]['history'],'steps')
            if b==9:
                require(before['ratings']['1000']['sha']==checksum(net)[1],'rebuild')
        logs.append(dict(block=r['b'],history=r['history'],updates=vals,cost=c))
    hold,_=entries(h,10)
    sha=save(net,h,m,10000)
    return dict(h=h,arm=m,logs=logs,ratings={'10000':dict(sha=sha,**validate(net,hold))})


def train(h):
    from .learn import ARMS,STORE
    out={}
    for m in ARMS:
        p=STORE/f'{h}-{m}-extended.json'
        if not p.exists():
            v,c=measure(extend,h,m)
            commit_once(p,canonical(dict(v,all=c)))
        out[m]=json.loads(p.read_bytes())
    return out


def collect():
    from .learn import ARMS
    from .practice import block
    from .value import report
    docs=[[[block(h,b)[2],report(h,b)] for b in range(11,101)] for h in range(8)]
    data=[train(h) for h in range(8)]
    commit_once(path('extension'),pack(dict(inputs=docs,training=data)))
    for m in ARMS:
        v=np.concatenate([z[m]['ratings']['10000']['rows'] for z in data])
        print(m,v.mean(0)[2:])


if __name__=='__main__':
    if len(sys.argv)==1:
        collect()
    for h in map(int,sys.argv[1:]):
        buy(h)
        train(h)
        print('extended',h,flush=True)
