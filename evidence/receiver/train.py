"""Replay paid smaller investigations for prospective terminal and paired forecasts."""
import json
from pathlib import Path
import resource
import sys
import torch
from aggregate.train import key,serialize,SNAPS
from lab.retry_credit import initialize,forecasts,loss,check
from rollup.practice import now,since
from work.route import canonical,digest,atomic,commit_once

MODES = ('live','parity','single','shuffled','blind','answer')


def arrayhash(t):
    return digest(t.detach().numpy().astype('<f4').tobytes())


def data(block):
    for a in block:
        check(a['commit']==digest(canonical([a['codes'],a['observed']])))
    codes = torch.tensor([a['codes'] for a in block]).repeat_interleave(2,0)
    sides = torch.tensor([a['observed'] for a in block]).reshape(-1,16)
    check((sides[:,0]==sides[:,1]).all())
    reverse = 1-sides[:,:1]
    return codes,(sides[:,2:]^reverse).float(),reverse


def step(net,opt,block,j):
    codes,observed,reverse = data(block)
    opt.zero_grad(set_to_none=True)
    pred,diff = forecasts(net,codes,observed)
    before = [arrayhash(v) for v in (codes,observed,pred,diff)]
    future = (torch.tensor([a['future'] for a in block]).reshape(-1,16)^reverse).float()
    objective,answer,both = loss(net.policy,pred,diff,future)
    objective.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
    opt.step()
    return dict(step=j,key=key(net),before=before,reward=arrayhash(future),
                loss=objective.item(),forecast=answer.item(),paired=both.item(),grad=norm.item())


def train(root,run,end=500):
    check(0<=end<=500 and run in MODES)
    mode = 'live' if run=='parity' else run
    src,out = root/'practice',root/('paired-'+run)
    out.mkdir(exist_ok=True)
    index = json.loads((src/'index').read_bytes())
    check(len(index)==500)
    files = ('receiver/train.py','receiver/practice.md','receiver/lessons.py','lab/retry_credit.py',
             'aggregate/train.py','rollup/practice.py','lab/graph.py','work/route.py')
    lock = dict(index=digest(canonical(index)),mode=mode,practice=digest((src/'key').read_bytes()),
                files={p:digest(Path(p).read_bytes()) for p in files})
    commit_once(out/'lock',canonical(lock))
    net = initialize(mode)
    opt = torch.optim.Adam(net.parameters(),lr=.003)
    state,steps = out/'state.pt',[]
    if state.exists():
        prior = torch.load(state,weights_only=True)
        check(prior['lock']==lock)
        net.load_state_dict(prior['net'])
        opt.load_state_dict(prior['opt'])
        steps = prior['steps']
        check(not steps or steps[-1]['key']==key(net))
    def snapshot():
        n = len(steps)
        if n in SNAPS:
            path = out/f'{n}.pt'
            if not path.exists():
                commit_once(path,serialize(net.state_dict()))
            other = initialize(mode)
            other.load_state_dict(torch.load(path,weights_only=True))
            check(key(other)==key(net))
            print(run,20*n,key(net),flush=True)
    snapshot()
    for j in range(len(steps),end):
        t = now()
        block = json.loads((src/f'{j}.json').read_bytes())[0]
        check(digest(canonical(block))==index[j] and [a['i'] for a in block]==list(range(20*j,20*j+20)))
        load = since(t)
        t = now()
        record = step(net,opt,block,j)
        record.update(read=load,update=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        steps.append(record)
        if (j+1)%5==0 or j+1==end:
            atomic(state,serialize(dict(lock=lock,net=net.state_dict(),opt=opt.state_dict(),steps=steps)))
        snapshot()
    if len(steps)==500:
        commit_once(out/'steps.json',canonical(steps))


if __name__=='__main__':
    train(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
