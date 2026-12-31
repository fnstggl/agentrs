"""Within-episode repeated pair accounting and independent checkpoint parity."""
import torch
from .train import create,token,batches,epoch,restore
from .collect import ROOT,measure
from .practice import data
from lab.allot_normal import forecasts
from work.route import commit_once,canonical,require
import json


def overlaps(start,end):
    reuse = []
    for x,y in data('weights',start,end):
        seen = {tuple(v) for t in x[:24] for v in zip(t[0],t[1])}
        reuse.append([(a[0],b[0]) in seen for a,b in x[24:]])
    return torch.tensor(reuse,dtype=torch.bool)


def run():
    net = create()
    optimizer = torch.optim.Adam(net.parameters(),lr=.003)
    source = batches(0,100,False)
    actual = [epoch(net,optimizer,source,100,'trained',i) for i in range(1,9)]
    report = json.loads((ROOT/'train-trained-100.json').read_bytes())
    require(all(a=={k:r[k] for k in a} for a,r in zip(actual,report['epochs'],strict=True))
            and token(net)==report['trained'],'uninterrupted optimization')
    train = overlaps(0,10000)
    valid = overlaps(10000,10500)
    z,p,q,label = batches(10000,10500,False)
    configs = {'initial':('trained',100,0),'trained100':('trained',100,8),
               'trained1000':('trained',1000,8),'live':('trained',10000,8),
               'analytic':('trained',100,0),'once':('once',10000,8),'rotate':('rotate',10000,8)}
    rows = {}
    with torch.no_grad():
        for key,args in configs.items():
            model = restore(*args)
            logits = forecasts(model,z,p,q,1 if key in ('analytic','once') else 4,key=='analytic')[-1]
            right = (logits>=0)==label.bool()
            rows[key] = dict(all=int(right.sum()),novel=int(right[~valid].sum()),
                             repeats=int(right[valid].sum()),brier=float(
                                (logits.sigmoid()-label).square()[~valid].mean()))
    return dict(overlap=int(train.sum()),held_overlap=int(valid.sum()),total=label.numel(),
                resumed=token(net),results=rows)


if __name__=='__main__':
    out,c = measure(run)
    print(out,c)
    commit_once(ROOT/'validation.json',canonical(out)+b'\n')
