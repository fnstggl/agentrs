"""One pass through joint delayed intervention investigations, with resumable training."""
import json
from pathlib import Path
import resource
import sys
import numpy as np
import torch
from aggregate.train import key,serialize,SNAPS
from lab.graph import check
from lab.link_credit import features
from lab.select_writes import initialize,loss
from rollup.practice import now,since
from work.route import canonical,digest,atomic,commit_once


def batch(rows,mode):
    feat,idx,utility = [],[],[]
    for a in rows:
        before = {k:v for k,v in a.items() if k not in ('future','before')}
        check(digest(canonical(before))==a['before'] and len(a['x'])==16)
        feat.append(features(a['x'],a['y'],a['slots']))
        idx.append([[(q[1]-7)//7,(q[2]-7)//7,q[4]-154] for q in a['q']])
        reward = np.array(a['forecast'])==np.array(a['future'])[:,None]
        check(reward.shape==(16,8) and reward.any(1).all())
        utility.append(reward.astype('<f4'))
    y = np.stack(utility)
    if mode=='shuffled':
        y = np.roll(y,10,axis=0)
    return torch.from_numpy(np.stack(feat)),torch.tensor(idx),torch.from_numpy(y)


def train(root,run,end=500):
    check(0<=end<=500)
    mode = 'live' if run=='parity' else run
    data = root/'options'
    index = json.loads((data/'index').read_bytes())
    check(len(index)==500)
    out = root/('select-'+run)
    out.mkdir(exist_ok=True)
    files = ('lab/link_credit.py','lab/bindings.py','lab/prefill.py','lab/infix.py','prefill/retain.py',
             'prefill/options.md','prefill/delayed.md','prefill/options.py','lab/select_writes.py','aggregate/train.py')
    source = dict(history=digest(canonical(index)),mode=mode,
                  files={p:digest(Path(p).read_bytes()) for p in files})
    commit_once(out/'lock',canonical(source))
    net = initialize(mode)
    opt = torch.optim.Adam(net.parameters(),lr=.003)
    ledger = []
    state = out/'state.pt'
    if state.exists():
        prior = torch.load(state,weights_only=True)
        check(prior['lock']==source)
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
            print(run,n*20,key(net),flush=True)
    snapshot()
    for j in range(len(ledger),end):
        t = now()
        rows = json.loads((data/f'{j}.json').read_bytes())[0]
        check(digest(canonical(rows))==index[j] and [r['i'] for r in rows]==list(range(20*j,20*j+20)))
        x,idx,utility = batch(rows,mode)
        load = since(t)
        t = now()
        opt.zero_grad(set_to_none=True)
        obj = loss(net,x,idx,utility)
        obj.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        ledger.append(dict(block=j,key=key(net),loss=obj.item(),grad=norm.item(),
                           features=digest(x.numpy().astype('<f4').tobytes()),
                           indices=digest(canonical(idx.tolist())),
                           labels=digest(utility.numpy().astype('<f4').tobytes()),
                           read=load,update=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        if (j+1)%5==0 or j+1==end:
            atomic(state,serialize(dict(lock=source,net=net.state_dict(),opt=opt.state_dict(),steps=ledger)))
        snapshot()
    if len(ledger)==500:
        commit_once(out/'steps.json',canonical(ledger))


if __name__=='__main__':
    train(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
