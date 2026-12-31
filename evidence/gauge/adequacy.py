"""Prewired checks of training quality on a disjoint practice batch."""
import numpy as np
import torch
from .train import model,load,paid,loss,step,LEVELS
from .records import path,pack,commit_once,require,measure


def evaluate(net,x,y):
    with torch.no_grad():
        ce,mse,c=loss(net,x,y,16)
    return dict(ce=ce.item(),mse=mse.item(),active=(c.abs()>=.5).float().mean((0,1,2)).tolist())


def gradient():
    x,y,_=paid(0,0)
    net=model(0)
    def value():
        return loss(net,x[:16],y[:16],16,hard=False)[0]
    value().backward()
    results=[]
    for v in (net.embed.weight,net.mix.weight_hh,net.out.weight):
        i=v.grad.abs().argmax().item()
        d=v.grad.flatten()[i].item()
        with torch.no_grad():
            slot=v.view(-1)
            original=slot[i].item()
            h=.002
            slot[i]=original+h
            hi=value().item()
            slot[i]=original-h
            lo=value().item()
            slot[i]=original
        actual=(hi-lo)/(2*h)
        require(abs(d-actual)<.0002 and abs(d)>.00001,'derivative')
        results.append(dict(i=i,adjoint=d,finite=actual,h=h))
    return results


def tiny():
    net=model(0,96)
    opt=torch.optim.Adam(net.parameters(),lr=.004)
    x,y,_=paid(0,0)
    x,y=x[:4],y[:4]
    init=evaluate(net,x,y)
    for i in range(180):
        opt.zero_grad(set_to_none=True)
        ce,mse,_=loss(net,x,y,16)
        ce.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    return dict(start=init,end=evaluate(net,x,y),steps=180)


def alt(width,steps,rate,x,y):
    net=model(0,width,steps)
    opt=torch.optim.Adam(net.parameters(),lr=rate)
    for i in range(10):
        step(net,opt,0,i,'live')
    return dict(width=width,steps=steps,rate=rate,updates=40,score=evaluate(net,x,y))


def study():
    (x,y,data),cost=measure(paid,761,0)
    check,gradcost=measure(gradient)
    over,tinycost=measure(tiny)
    rows=[]
    for g in range(8):
        for arm,n in [('live',n) for n in LEVELS]+[(a,10000) for a in ('shift','repeat')]:
            (net,h),fee=measure(load,g,arm,n)
            z,c=measure(evaluate,net,x,y)
            rows.append(dict(group=g,arm=arm,n=n,metrics=z,sha=h,load=fee,cost=c))
    extra=[]
    for width,s,r in [(48,2,.003),(24,2,.003),(96,2,.003),(128,2,.003),
                       (48,1,.003),(48,4,.003),(48,2,.001),(48,2,.009)]:
        z,c=measure(alt,width,s,r,x,y)
        print(z,flush=True)
        extra.append(dict(z,cost=c))
    return dict(data=data,acquire=cost,check=check,gradient=gradcost,tiny=over,overfit=tinycost,
                held=rows,extra=extra)


if __name__=='__main__':
    q=study()
    commit_once(path('adequacy'),pack(q))
    print(q['tiny'],q['check'])
    for i in range(6):
        v=q['held'][i::6]
        print(v[0]['arm'],v[0]['n'],np.mean([z['metrics']['ce'] for z in v]))
