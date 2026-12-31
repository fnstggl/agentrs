"""Build a program by applying a local score again to newly formed signals."""
from time import process_time, monotonic
import torch
import numpy as np
from work.route import digest,canonical
from .induce import schema,describe
from .rollup import BINARY,UNARY,check

COUNT = 96
SEED = 9643210
OPS = ('raw',*UNARY,*BINARY)


def schedule():
    rng = np.random.default_rng(SEED)
    repeats = np.tile(np.arange(6),COUNT//6)
    rng.shuffle(repeats)
    stages = rng.random((COUNT,7)).argsort(axis=1)[:,:2]
    forest = np.broadcast_to(np.arange(6),(COUNT,6))
    return rng, np.column_stack((forest,repeats)).tolist(),stages


class Meter:
    def __init__(self):
        self.totals = {}
        self.clock()

    def clock(self,tag=None):
        t = (process_time(),monotonic())
        if tag:
            v = self.totals.setdefault(tag,[0.,0.])
            for i in (0,1):
                v[i] += t[i]-self.t[i]
        self.t = t


def reduce_forest(forest,current,target,idx,temporal,model,rng,meter):
    n = current.shape[1]
    ops,l,r,_ = schema(n)
    a = current[idx]
    h,roles,values = describe(a,target.expand(len(idx),-1,-1))
    meter.clock("features")
    if model=='flat':
        score = torch.zeros(h.shape[:2])
    elif model=='correlation':
        score = 8*h[:,:,[0,4,5]].amax(dim=-1)
    else:
        score = model(h,roles)
    check(torch.isfinite(score).all().item())
    meter.clock("score")
    noise = torch.from_numpy(rng.gumbel(size=tuple(score.shape)))
    if temporal:
        ok = torch.tensor([[type(v) is int or v[0] in BINARY for v in forest[j]] for j in idx])
        mask = ((ops>0)&(ops<6))[None,:]&ok[:,l]
    else:
        mask = ((ops>=6)&(l!=r))[None,:].expand(len(idx),-1)
    check(mask.any(dim=-1).all().item())
    choice = (score.double()/2+noise).masked_fill(~mask,-torch.inf).argmax(-1)
    selected = values[torch.arange(len(idx)),choice]
    assignments = list(zip(idx,ops[choice].tolist(),l[choice].tolist(),r[choice].tolist(),strict=True))
    if temporal:
        for j,op,left,_ in assignments:
            forest[j][left] = [OPS[op],forest[j][left]]
        current[idx,l[choice]] = selected
    else:
        check(len(idx)==COUNT)
        kept = []
        for j,op,left,right in assignments:
            old = forest[j]
            remaining = [k for k in range(n) if k not in (left,right)]
            forest[j] = [old[k] for k in remaining]+[[OPS[op],old[left],old[right]]]
            kept.append(remaining)
        current = torch.cat((current[torch.arange(COUNT)[:,None],torch.tensor(kept,dtype=torch.long)],
                             selected[:,None]),dim=1)
    event = dict(size=n,window=temporal,rows=len(idx),chosen=choice.tolist(),
                 total=mask.numel(),eligible=int(mask.sum()),
                 logits=digest(score.numpy().astype('<f4').tobytes()))
    meter.clock("sample_assemble")
    return current,event


@torch.no_grad()
def write(x,y,model,charges=None):
    meter = Meter()
    rng,forest,times = schedule()
    z = torch.tensor(x,dtype=torch.float32)
    check(z.shape==(16,8,6))
    z = z.permute(2,0,1)[torch.tensor(forest)]
    target = torch.tensor(y,dtype=torch.float32)
    check(target.shape==(16,8))
    proposed = []
    meter.clock("schedule")
    for stage in range(7):
        rows = np.flatnonzero((times==stage).any(axis=1)).tolist()
        if rows:
            z,ev = reduce_forest(forest,z,target,rows,True,model,rng,meter)
            proposed.append(ev)
        if stage<6:
            z,ev = reduce_forest(forest,z,target,list(range(COUNT)),False,model,rng,meter)
            proposed.append(ev)
    check(z.shape==(COUNT,1,16,8) and sum(e['rows'] for e in proposed)==COUNT*8)
    plus = (z[:,0]-target).abs().sum((-2,-1))
    minus = (z[:,0]+target).abs().sum((-2,-1))
    costs = torch.minimum(plus,minus)
    seeds = [f[0] for f in forest]
    record = dict(choices=proposed,trees=digest(canonical(seeds)),unique=len({canonical(t) for t in seeds}),
                      winner=int(costs.argmin()),costs=costs.long().tolist(),
                      signs=torch.where(plus<=minus,1,-1).tolist())
    meter.clock("select")
    if charges is not None:
        charges.update(meter.totals)
    return seeds,record
