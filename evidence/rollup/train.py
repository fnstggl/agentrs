"""Resume and audit single-pass learning on verified practice contexts."""
import json
from pathlib import Path
import resource
import sys
import numpy as np
import torch
from aggregate.train import key,serialize,SNAPS
from lab.context_credit import observations
from lab.induce import initialize,describe,loss
from lab.graph import check
from work.route import canonical,digest,atomic,commit_once
from .practice import now,since


def training(rows,mode):
    x,y,reward = [],[],[]
    for row in rows:
        if row['verified'] and row['site'] is not None:
            logs = np.asarray(observations(row['i']))
            check(digest(logs.astype('i1').tobytes())==row['x'])
            x.append(logs[:16])
            y.append(row['y'])
            reward.append(row['shifted' if mode=='shifted' else 'hits'])
    if not x:
        return None
    raw = torch.tensor(np.array(x),dtype=torch.float32).permute(0,3,1,2)
    features,roles,z = describe(raw,torch.tensor(y,dtype=torch.float32))
    check(z.shape == (len(x),135,16,8))
    return features,roles,torch.tensor(reward,dtype=torch.float32)


def train(root,mode,end=500):
    data = root/'practice'
    index = json.loads((data/'index').read_bytes())
    out = root/('train-'+mode)
    out.mkdir(exist_ok=True)
    files = ('lab/induce.py','lab/context_credit.py','lab/rollup.py','rollup/train.py',
             'rollup/writer.md','rollup/practice.py','aggregate/train.py')
    commit_once(out/'lock',canonical(dict(practice=digest(canonical(index)),
        mode='live' if mode=='parity' else mode,files={p:digest(Path(p).read_bytes()) for p in files})))
    net = initialize(mode)
    opt = torch.optim.Adam(net.parameters(),lr=.003)
    ledger = []
    state = out/'state.pt'
    if state.exists():
        prior = torch.load(state,weights_only=True)
        net.load_state_dict(prior['net'])
        opt.load_state_dict(prior['opt'])
        ledger = prior['steps']
        check(not ledger or ledger[-1]['key']==key(net))
    def snapshot():
        n = len(ledger)
        if n in SNAPS:
            dest = out/f'{n}.pt'
            if not dest.exists():
                commit_once(dest,serialize(net.state_dict()))
            recovered = initialize(mode)
            recovered.load_state_dict(torch.load(dest,weights_only=True))
            check(key(recovered)==key(net))
            print(mode,n*20,key(net),flush=True)
    snapshot()
    for j in range(len(ledger),end):
        start = now()
        rows = json.loads((data/f'{j}.json').read_bytes())[0]
        check(digest(canonical(rows))==index[j] and [r['i'] for r in rows]==list(range(20*j,20*j+20)))
        batch = training(rows,mode)
        norm = value = 0.
        size = 0
        if batch:
            size = len(batch[0])
            opt.zero_grad(set_to_none=True)
            obj = loss(net,*batch)
            value = obj.item()
            obj.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True))
            opt.step()
        ledger.append(dict(block=j,eligible=size,key=key(net),loss=value,grad=norm,
                           elapsed=since(start),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        if (j+1)%5==0 or j+1==end:
            atomic(state,serialize(dict(net=net.state_dict(),opt=opt.state_dict(),steps=ledger)))
        snapshot()
    if len(ledger)==500:
        commit_once(out/'steps.json',canonical(ledger))


if __name__ == '__main__':
    train(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
