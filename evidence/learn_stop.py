"""Train a stopping rule from complete practice traces without peeking forward at use."""
import json
import sys
import time

import numpy as np
import torch
from torch import nn
from stop_traces import run
from summarize import paired

PRICE=.003


def arrays(rows):
    return torch.tensor([r['features'] for r in rows]),torch.tensor([r['loss'] for r in rows])


def fit(data):
    rows=[r for b in data for r in b['rows']]
    X,Y=arrays(rows)
    cost=Y+PRICE*torch.arange(9)
    base=int(cost.mean(0).argmin())
    # Threshold tuned on the same development problems.
    levels=torch.tensor([0.,.00001,.0001,.0003,.001,.003,.01,.03,.1,.3,1.,3.,10.,1000.])
    def threshold(x,t):
        return torch.where(x<t,torch.arange(8),8).amin(1)
    risks=[float(cost[torch.arange(len(X)),threshold(X[:,:,1],v)].mean()) for v in levels]
    best=float(levels[np.argmin(risks)])
    # Robust log scaling for variances, residuals, probabilities and magnitudes.
    normal=lambda x:(x.clamp_min(0)+.00001).log()
    m=normal(X).mean((0,1))
    sd=normal(X).std((0,1)).clamp_min(.1)
    inputs=lambda x:((normal(x)-m)/sd).clamp(-4,4)
    Z=inputs(X)
    def train(seed,linear):
        torch.manual_seed(seed)
        net=nn.Linear(14,1) if linear else nn.Sequential(nn.Linear(14,24),nn.SiLU(),nn.Linear(24,1))
        opt=torch.optim.AdamW(net.parameters(),lr=.02,weight_decay=.05)
        # Integrate over every stopping time along the observed path.
        # There is no policy dependence in the buyer conditional on continuing.
        for i in range(160):
            buy=torch.sigmoid(net(Z).squeeze(-1))
            survival=torch.cat([torch.ones_like(buy[:,:1]),buy.cumprod(1)],1)
            stop=survival-torch.cat([survival[:,1:],survival[:,:1]*0],1)
            loss=(cost*stop).sum(1).mean()+.00001*sum(p.square().sum() for p in net.parameters())
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval().requires_grad_(False)
    linear=train(142,True)
    nets=[train(k,False) for k in (17,50,89)]
    def select(row,models):
        x=inputs(torch.as_tensor(row))
        return float(torch.stack([net(x) for net in models]).mean())<=0.
    return (lambda row:select(row,nets)),(lambda row:select(row,[linear])),base,best


def read(*files):
    return [json.loads(x) for name in files for x in open(name)]


def decisions(row,rule):
    return next((j for j,f in enumerate(row['features']) if rule(f)),8)


def report(data,training):
    rule,linear,base,best=fit(training)
    out=dict(cost=PRICE,constant=base,threshold=best,cpu=sum(b['cpu'] for b in data),
             teaching=sum(b['cpu'] for b in training),timed_live=sum(r['live_s'] for b in data for r in b['rows']))
    for group in ['all','compose','switch','new']:
        rows=[[r for r in b['rows'] if group=='all' or r['case']==group] for b in data]
        if not rows[0]:
            continue
        n=len(rows[0])
        curves=np.array([[r['loss'] for r in g] for g in rows])
        index=lambda fn:np.array([[fn(r) for r in g] for g in rows])
        learned=index(lambda r:r['bought'])
        assert np.array_equal(learned,index(lambda r:decisions(r,rule)))
        schedule=dict(live=learned,blind=learned*0+base,
            linear=index(lambda r:decisions(r,linear)),
            variance=index(lambda r:decisions(r,lambda x:x[1]<best)),
            crossed=np.roll(learned,1,axis=1),none=learned*0,full=learned*0+8)
        # Same total number of purchases within each history, spread as evenly as possible.
        schedule['even']=(learned.sum(1)[:,None]+np.arange(n)[None,:])//n
        read=lambda chosen:np.take_along_axis(curves,chosen[...,None],2)[...,0]
        table={k:(read(j),j) for k,j in schedule.items()}
        table['passive8']=(np.array([[r['passive'][-1] for r in g] for g in rows]),learned*0+8)
        gold=read(learned)+learned*PRICE
        out[group]={k:dict(mse=float(loss.mean()),extra=float(idx.mean()),risk=float((loss+idx*PRICE).mean()),
                           diff=paired((loss+idx*PRICE-gold).mean(1)),tail=int((loss>.10).sum()))
                    for k,(loss,idx) in table.items()}
        out[group]['cost_curve']=np.mean(curves+PRICE*np.arange(9),axis=(0,1)).tolist()
        out[group]['mse_curve']=np.mean(curves,axis=(0,1)).tolist()
        out[group]['histogram']=np.bincount(learned.ravel(),minlength=9).tolist()
    return out


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='run':
        train=read(sys.argv[2])
        t=time.process_time()
        rule,linear,base,best=fit(train)
        print('learning seconds',time.process_time()-t,'blind',base,'threshold',best,file=sys.stderr)
        for i in map(int,sys.argv[3:]):
            block=run(i,1542000,5,rule)
            print(json.dumps(block,separators=(',',':'),allow_nan=False),flush=True)
    elif mode=='read':
        print(json.dumps(report(read(*sys.argv[3:]),read(sys.argv[2])),indent=2))
    else:
        raise ValueError(mode)
