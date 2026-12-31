"""Learn marginal and delayed inspection utility with paid counterfactual paths."""
import sys,gzip,json
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from .records import commit_once,measure,canonical,digest,pack,path,require
from .value import BLIND

TRAINED=('short','delayed','miscredit','blindpath')
SCHEDULES=(*TRAINED,'spread','dissent')


def examples(d):
    h=np.array(d['hits'])
    rate=h/np.asarray(d['den'])[:,None]
    first=rate[:,1:5]-rate[:,0:1]-.001
    late=rate[:,5:9]-rate[:,0:1]-.002
    return np.array(d['features'],np.float32),first,late


def predict(params,features):
    a=np.asarray(params['mean'],np.float32)
    u=(features[...,:len(a)].astype(np.float32)-a)/np.asarray(params['std'],np.float32)
    w,b,r,c=[np.asarray(z,np.float32) for z in params['layers']]
    return (np.tanh(u@w.T+b)@r.T+c)[...,0]*.01


def check(p,y):
    pick=p.argmax(1)
    v=y[np.arange(len(y)),pick]
    return dict(predicted=p.tolist(),chosen=pick.tolist(),realized=v.tolist(),
      regret=(y.max(1)-v).tolist(),correct=int((v==y.max(1)).sum()),
      rmse=float(np.sqrt(np.mean((p-y)**2))),best=float(np.mean(y.max(1))),
      average=float(y.mean()),mean=float(v.mean()))


def fit(g,x,first,late,mode,held):
    k=BLIND if mode=='blindpath' else x.shape[2]
    x=x[:,:,:k]
    y=first if mode=='short' else late
    if mode=='miscredit':
        y=np.roll(y,1,axis=1)
    mean=x.mean((0,1))
    std=np.maximum(x.std((0,1)),.03)
    a=torch.from_numpy((x-mean)/std)
    b=torch.tensor(100*y,dtype=torch.float32)
    torch.manual_seed(351014+g)
    net=nn.Sequential(nn.Linear(k,32),nn.Tanh(),nn.Linear(32,1))
    opt=torch.optim.Adam(net.parameters(),lr=.006)
    log=[]
    for j in range(240):
        opt.zero_grad(set_to_none=True)
        p=net(a)[:,:,0]
        delta=p-b
        loss=(delta**2).mean()+2*((delta-delta.mean(1,keepdim=True))**2).mean()
        loss.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        if j in (0,9,29,99,239):
            log.append([j,float(loss.detach()),float(norm)])
    params=dict(mean=mean.tolist(),std=std.tolist(),layers=[p.detach().numpy().tolist() for p in net.parameters()])
    pred=predict(params,held[0])
    with torch.no_grad():
        z=net(torch.tensor((held[0][:,:,:k]-mean)/std))[:,:,0].numpy()/100
    require(np.allclose(pred,z,atol=2.e-7),'export')
    return dict(parameters=params,sha=digest(canonical(params)),curve=log,first=check(pred,held[1]),
                delayed=check(pred,held[2]))


def train(d):
    g=d['group']
    examples_all=[examples(b) for b in d['blocks']]
    x,first,late=[np.concatenate(v) for v in zip(*examples_all[:-1])]
    results={}
    for mode in TRAINED:
        v,c=measure(fit,g,x,first,late,mode,examples_all[-1])
        results[mode]=dict(v,cost=c)
    print(g,[(m,round(r['delayed']['mean'],5),r['delayed']['correct']) for m,r in results.items()],
          flush=True)
    return dict(group=g,weight=d['prior'],history=digest(canonical(d)),fits=results)


@lru_cache(1)
def policies():
    result=json.loads(gzip.decompress(path('policies').read_bytes()))
    require([q['group'] for q in result]==list(range(8)),'complete')
    return result


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data=json.loads(gzip.decompress(path('value').read_bytes()))
    output=[train(d) for d in data]
    commit_once(path('policies'),pack(output))
