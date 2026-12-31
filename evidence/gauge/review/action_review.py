"""Verify all probe branches and the learned policies from measured records."""
from collections import defaultdict,Counter
from pathlib import Path
import argparse
import json
import math
import numpy as np
import torch
from torch import nn
if __package__:
    from . import probe_review as p
else:
    import probe_review as p

r=p.r
check=p.check
POLICIES=('horizon','myopic','scrambled','blind')


def values(raw,label):
    col=0 if label=='myopic' else 1
    v=raw[:,:,col].astype('f4')
    if label=='scrambled':
        v=v[:,[3,0,1,2]]
    return torch.from_numpy(v)*100


def normalize(features,method):
    observations=features[:,:,:16] if method=='blind' else features
    fit=observations[:1000].astype('f8')
    mu=fit.mean((0,1)).astype('f4')
    sd=np.clip(fit.std((0,1)),.0001,None).astype('f4')
    return torch.from_numpy(np.clip((observations-mu)/sd,-6,6)),mu,sd


def assess(scores,targets):
    picks=[max(range(4),key=s.__getitem__) for s in scores]
    got=targets[np.arange(len(targets)),picks]
    hits=int(np.count_nonzero(got[:,1]==targets[:,:,1].max(1)))
    return dict(choices=picks,hits=hits,utility=got.mean(0).tolist(),
                outcomes=got.tolist(),forecasts=scores.tolist(),lock=r.sha(scores))


def replay(root,g,method,x,u,clean,record):
    X,mu,sd=normalize(x,method)
    y=values(u[:1000],method)
    check(record['normalization']==r.sha(mu.tobytes()+sd.tobytes()),'scaling')
    torch.manual_seed(952180+g)
    net=nn.Sequential(nn.Linear(len(mu),32),nn.Tanh(),nn.Linear(32,1))
    opt=torch.optim.Adam(net.parameters(),lr=.004)
    rng=np.random.default_rng([472499,g])
    j=0
    for epoch in range(10):
        for batch in np.split(rng.permutation(1000),20):
            opt.zero_grad(set_to_none=True)
            delta=net(X[batch])[:,:,0]-y[batch]
            centered=delta-delta.mean(dim=1,keepdim=True)
            loss=centered.pow(2).mean()+.05*delta.pow(2).mean()
            loss.backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            check([loss.item(),norm.item()]==record['curve'][j],('gradients',g,method,j))
            opt.step()
            j+=1
    weights={k:v.detach().numpy() for k,v in net.named_parameters()}
    check(j==len(record['curve'])==200 and r.digest(weights)==record['sha'],'snapshot')
    with np.load(root/'action'/f'{g}-{method}.npz',allow_pickle=False) as z:
        expected=dict(weights,mu=mu,sd=sd)
        check(set(expected)==set(z.files) and all(
            v.dtype==z[k].dtype and v.shape==z[k].shape and v.tobytes()==z[k].tobytes()
            for k,v in expected.items()),'model tensors')
    with torch.no_grad():
        scores=net(X[1000:])[:,:,0].numpy()/100
        check(assess(scores,u[1000:])==record['held'],'held decision')
        # Diagnostic sensitivity with existing tensors. Only training
        # validation offers are replayed. The body and scale remain frozen.
        adjusted=x[1000:].copy()
        adjusted[:,:,30:32]=clean[1000:,None]
        alt=np.clip((adjusted[:,:,:len(mu)]-mu)/sd,-6,6)
        pred=net(torch.from_numpy(alt))[:,:,0].numpy()/100
    return int(np.sum(pred.argmax(1)!=scores.argmax(1)))


def spent(entries):
    return {k:dict(n=len(t),cpu=math.fsum(d['cpu'] for d in t),peak=max(d['kib'] for d in t),
                   cpu_max=max(d['cpu'] for d in t),above_512=sum(int(d['kib']>524288) for d in t))
            for k,t in entries.items()}


def action(root,g,data,report,costs):
    x,u,var,clean=[np.concatenate(col) for col in zip(*data,strict=True)]
    local=json.loads((root/'action'/f'{g}.json').read_text())
    for row in (local,report):
        p.fee(row['fee'])
        check(set(row['arms'])=={*POLICIES,'variance'} and row['group']==g,'action group')
    costs['load'].append(report['fee'])
    held=u[1000:]
    check(held.shape==(200,4,2) and held.mean(axis=(0,1)).tolist()==report['random']==local['random']
          and held.max(axis=1).mean(axis=0).tolist()==report['best']==local['best'],'controls')
    record=report['arms']
    check(assess(var[1000:],held)==record['variance']['held']==local['arms']['variance']['held'],
          'variance')
    changes={}
    for m in POLICIES:
        p.fee(record[m]['fee'])
        p.fee(local['arms'][m]['fee'])
        costs['training'].append(record[m]['fee'])
        check({k:v for k,v in record[m].items() if k!='fee'}==
              {k:v for k,v in local['arms'][m].items() if k!='fee'},'history')
        changes[m]=replay(root,g,m,x,u,clean,record[m])
    return changes


def summarize(rows,stats):
    methods=(*POLICIES,'variance')
    report={}
    for m in methods:
        data=[d['arms'][m]['held'] for d in rows]
        actual=np.vstack([q['outcomes'] for q in data])
        v=np.vstack([q['outcomes'] for q in (s['arms']['horizon']['held'] for s in rows)])
        report[m]=dict(hits=sum(q['hits'] for q in data),
            early=float(np.mean(actual[:,0])),delayed=float(np.mean(actual[:,1])),
            positive=int(np.sum(actual[:,1]>0)),masked_swaps=sum(s[m] for s in stats) if m in POLICIES else 0,
            vs_horizon=float(np.mean(actual[:,1]-v[:,1])))
    for t in ('random','best'):
        e,d=np.mean([q[t] for q in rows],axis=0)
        report[t]=dict(early=float(e),delayed=float(d))
    return report


def run(base,root,groups):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prior,rank,probe,actor=[p.read(base,v) for v in ('training-live','ranking','probe','action')]
    check(len(prior)==len(rank)==len(probe)==len(actor)==8 and all(len(row)==12 for row in probe),'groups')
    counts=defaultdict(Counter)
    costs=defaultdict(list)
    seen=set()
    changes=[]
    for g in groups:
        ids,models=p.checkpoints(root,g,prior,rank)
        data=[]
        for i,row in enumerate(probe[g]):
            for h in ('setup','buy','fit'):
                if h!='setup' or row[h] not in costs['setup']:
                    costs[h].append(row[h])
            kind='held' if i>=10 else 'train'
            data.append(p.validate(root,g,i,row,ids,models,counts[kind],seen))
        changes.append(action(root,g,data,actor[g],costs))
    return dict(orders=counts,fees=spent(costs),action=summarize([actor[g] for g in groups],changes),
                stages=dict(probe=r.sha(probe),action=r.sha(actor)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--cache',type=Path,default=Path('work/.cache/gauge'))
    parser.add_argument('--groups',nargs='+',type=int,default=range(8))
    args=parser.parse_args()
    print(json.dumps(run(args.base,args.cache,args.groups),sort_keys=True,separators=(',',':')))
