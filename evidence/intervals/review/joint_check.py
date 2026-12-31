"""Independent one-pass replay, without importing the training or production scorer modules."""
from collections import Counter
from io import BytesIO
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

if __package__:
    from . import joint_features as f
else:
    import joint_features as f

v = f.v
MODES = ('live','separate','blind','shuffled')
STAGES = (0,5,50,500)
FILES = ('lab/joint_credit.py','lab/paired_edits.py','lab/interval_fit.py','intervals/learn.py',
         'intervals/joint.md','intervals/credit.md','intervals/lessons.py','aggregate/train.py')


class Network(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(83,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        self.mode = mode

    def forward(self,x):
        if self.mode=='blind':
            keep = [*range(14),*range(32,46)]
            visible = torch.zeros_like(x)
            visible[...,keep] = x[...,keep]
            x = visible
        if self.mode=='separate':
            left = nn.functional.pad(x[...,:32],(0,51))
            right = nn.functional.pad(x[...,32:64],(32,19))
            return self.layers(left)[...,0]+self.layers(right)[...,0]
        return self.layers(x)[...,0]


def fresh(mode):
    torch.manual_seed(15096350)
    model = Network(mode)
    return model,torch.optim.Adam(model.parameters(),lr=.003)


def key(model):
    return v.sha(b''.join(a.detach().numpy().astype('<f4').tobytes() for a in model.parameters()))


def same(a,b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict):
        return set(a)==set(b) and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return type(a)==type(b) and a==b


def resume(old):
    stream = BytesIO()
    torch.save([module.state_dict() for module in old],stream)
    stream.seek(0)
    restored = fresh('live')
    for a,b in zip(restored,torch.load(stream,weights_only=True),strict=True):
        a.load_state_dict(b)
    return restored


def step(pair,x,reward):
    model,optimizer = pair
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    obj = -(torch.softmax(reward,dim=-1)*torch.log_softmax(logits,dim=-1)).sum(-1).mean()
    obj.backward()
    g = model.layers[0].weight.grad
    if model.mode=='blind':
        v.check(not torch.count_nonzero(g[:,14:32]) and not torch.count_nonzero(g[:,46:]),
                'blind input gradient')
    if model.mode=='separate':
        v.check(not torch.count_nonzero(g[:,64:]),'cross gradient')
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=obj.item(),grad=norm.item(),key=key(model))


def load_runs(root,practice):
    logs,report = {},{}
    files = {name:v.sha((v.ROOT/name).read_bytes()) for name in FILES}
    for mode in (*MODES,'parity'):
        p = root/('joint-'+mode)
        v.equal(v.read(p/'lock'),dict(history=v.sha(practice),mode='live' if mode=='parity' else mode,
                                      files=files),'run lock')
        rows = v.read(p/'steps.json')
        v.check(len(rows)==500,'steps')
        time = Counter()
        prior = 0
        records = []
        for j,r in enumerate(rows):
            if mode=='live' and j==50:
                prior = 0
            peak = r['peak']
            v.check(type(peak) is int and peak>0 and peak>=prior,'peak RSS')
            prior = peak
            time['peak_kib'] = max(time['peak_kib'],peak)
            for op in ('read','update'):
                a,b = r[op]
                v.check(0<=a<float('inf') and 0<=b<float('inf'),'elapsed time')
                time[op+'_cpu'] += a
                time[op+'_wall'] += b
            records.append({k:z for k,z in r.items() if k not in ('read','update','peak')})
        logs[mode] = records
        report[mode] = dict(timings={k:round(z,6) for k,z in time.items()},
                            steps=v.sha(records),clipped=sum(r['grad']>2 for r in records),
                            max_norm=max(r['grad'] for r in records),last_loss=records[-1]['loss'])
    v.equal(logs['live'],logs['parity'],'parity history')
    return logs,report


def snap(path,model,j):
    dest = path/f'{j}.pt'
    if dest.exists():
        v.check(same(model.state_dict(),torch.load(dest,weights_only=True)),'checkpoint values')


def check_final(root,models,initial):
    for mode in (*MODES,'parity'):
        path = root/('joint-'+mode)
        model,optimizer = models['live' if mode=='parity' else mode]
        if (path/'state.pt').exists():
            state = dict(net=model.state_dict(),opt=optimizer.state_dict(),lock=v.read(path/'lock'),
                         steps=v.read(path/'steps.json'))
            v.check(same(state,torch.load(path/'state.pt',weights_only=True)),'final state')
        v.check(all(int(optimizer.state[p]['step'])==500 for p in model.parameters()),'Adam steps')
        w = model.layers[0].weight.detach()
        if mode=='blind':
            v.check(torch.equal(w[:,14:32],initial[:,14:32]) and torch.equal(w[:,46:],initial[:,46:]),
                    'blind parameters')
        if mode=='separate':
            v.check(torch.equal(w[:,64:],initial[:,64:]),'separate parameters')


def run(root,limit=500):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    lessons = root/'lessons'
    index = v.read(lessons/'index')
    v.check(len(index)==500,'investigation groups')
    stored,info = load_runs(root,index)
    models = {k:fresh(k) for k in MODES}
    initial = models['live'][0].layers[0].weight.detach().clone()
    counts = Counter()
    def snapshot(j):
        for label in (*MODES,'parity'):
            model = models['live' if label=='parity' else label][0]
            snap(root/('joint-'+label),model,j)
            info[label].setdefault('snapshots',{})[str(j*20)] = key(model)
    snapshot(0)
    for j in range(limit):
        rows = v.read(lessons/f'{j}.json')[0]
        v.equal([r['i'] for r in rows],list(range(20*j,20*j+20)),'lesson ids')
        v.check(v.sha(rows)==index[j],'lesson commitment')
        x,reward,shuffled = f.batch(rows)
        v.check(np.array_equal(np.sort(reward,axis=1),np.sort(shuffled,axis=1)),'shuffle')
        counts.update(attempts=len(rows),singles=32*len(rows),joint=reward.size,
                      constant_slates=int((np.ptp(reward,axis=1)==0).sum()),
                      changed_shuffles=int((shuffled!=reward).any(1).sum()),
                      zero_parent_loss=sum(r['loss']==0 for r in rows))
        features = v.sha(x.astype('<f4').tobytes())
        tensor = torch.from_numpy(x)
        for mode,pair in models.items():
            credit = shuffled if mode=='shuffled' else reward
            values = step(pair,tensor,torch.from_numpy(credit))
            observed = dict(values,block=j,features=features,labels=v.sha(credit.astype('<f4').tobytes()))
            v.equal(observed,stored[mode][j],f'{mode} step {j}')
        if j+1==50:
            models['live'] = resume(models['live'])
        if j+1 in STAGES:
            snapshot(j+1)
    if limit==500:
        check_final(root,models,initial)
    return dict(practice=v.sha(index),counts=counts,torch=str(torch.__version__),runs=info)


if __name__=='__main__':
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else v.ROOT/'intervals/.cache'
    print(v.canonical(run(folder)).decode())
