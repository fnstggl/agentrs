"""Training diagnostics only. One fixed bank of held practice continuations."""
import numpy as np
import torch
from .train import init,experience,cost_fn,evaluate,load_net,LEVELS
from .records import measure,require,path,pack,commit_once


def tensors(group,index):
    a,b,info=experience(group,index)
    return torch.from_numpy(a).float(),torch.from_numpy(b).float(),info


def gradient():
    a,b,_=tensors(0,0)
    net=init(0).double()
    a,b=a[:3].double(),b[:3].double()
    def loss():
        return cost_fn(net(a),b)
    loss().backward()
    checks=[]
    for p in (net.start.weight,net.mix.weight,net.end.weight):
        j=int(p.grad.abs().argmax())
        analytical=float(p.grad.flatten()[j])
        h=1.e-5
        with torch.no_grad():
            v=p.view(-1)
            old=v[j].item()
            v[j]=old+h
            positive=float(loss())
            v[j]=old-h
            negative=float(loss())
            v[j]=old
        value=(positive-negative)/(2*h)
        require(abs(value-analytical)<1.e-6 and abs(analytical)>1.e-7,'gradient')
        checks.append(dict(index=j,numerical=value,gradient=analytical))
    return checks


def update(net,opt,a,b):
    opt.zero_grad(set_to_none=True)
    z=net(a)
    v=cost_fn(z,b)
    v.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
    opt.step()


def small():
    a,b,_=tensors(0,0)
    net=init(0,32)
    opt=torch.optim.Adam(net.parameters(),lr=.006)
    # Four small records and only their supervised future positions.
    a,b=a[:4],b[:4]
    before=evaluate(net,a,b)
    for _ in range(240):
        update(net,opt,torch.cat([a,-a]),torch.cat([b,-b]))
    return dict(start=before,end=evaluate(net,a,b),updates=240)


def compare(width,steps,lr,unique,test):
    net=init(0,width,steps)
    opt=torch.optim.Adam(net.parameters(),lr=lr)
    for j in range(10):
        a,b,_=tensors(0,j%unique)
        rng=np.random.default_rng([931057,0,j])
        for _ in range(2):
            for rows in rng.permutation(len(a)).reshape(-1,20):
                update(net,opt,a[rows],b[rows])
    return dict(width=width,steps=steps,lr=lr,investigations=100*unique,updates=100,
                result=evaluate(net,*test))


if __name__=='__main__':
    # All choices locked before reading this extra validation panel. No model selection.
    from .train import ROOT
    held,fee=measure(tensors,520,0)
    a,b,info=held
    numerical,cost=measure(gradient)
    tiny,tinycost=measure(small)
    cases=[]
    for w,s,r,n in [(16,3,.002,10),(16,3,.002,1),(8,3,.002,10),(32,3,.002,10),
                    (16,1,.002,10),(16,3,.0005,10),(16,3,.008,10)]:
        row,c=measure(compare,w,s,r,n,(a,b))
        print(w,s,r,n,row['result']['ce'],flush=True)
        cases.append(dict(row,cost=c))
    series=[]
    for g in range(8):
        for k,n in [('live',n) for n in LEVELS]+[('scramble',1000)]:
            (net,h),load=measure(load_net,g,k,n)
            value,c=measure(evaluate,net,a,b)
            series.append(dict(group=g,kind=k,n=n,hash=h,load=load,result=value,cost=c))
    commit_once(path('adequacy'),pack(dict(held=info,get=fee,gradient=numerical,gradcost=cost,
        tiny=tiny,tinycost=tinycost,series=series,comparisons=cases)))
