"""Independent neural training replay, including an interrupted AdamW trajectory."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import base64
import json
import lzma
import numpy as np
import torch
from torch import nn

if __package__:
    from . import practice_review as p
else:
    import practice_review as p


check = p.check
MODES = ('delayed','immediate','shuffle')
STEPS = (0,100,1000,10000)
torch.set_num_threads(1)
if torch.get_num_interop_threads()!=1:
    torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)


@lru_cache(None)
def public():
    raw = Path('morphism/teaching.xz.b64').read_bytes().strip()
    records = lzma.decompress(base64.b64decode(raw,validate=True)).splitlines()
    by = {}
    for row in map(json.loads,records):
        key = row['group'],row['mode'],row['end']
        check(key not in by,'duplicate checkpoint')
        by[key] = row
    check(set(by)==set(product(range(8),MODES,STEPS)),'checkpoint membership')
    return by


def stable(row):
    return {k:v for k,v in row.items() if k not in ('cpu','wall','peak','gather','val_cpu')}


def checksum(model):
    h = sha256()
    for key,tensor in model.state_dict().items():
        h.update(key.encode())
        h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def checkpoint(h,mode,step):
    file = p.ROOT/f'editor-{h}-{mode}-{step}'
    saved = torch.load(file.with_suffix('.pt'),weights_only=True,map_location='cpu')
    meta = json.loads(file.with_suffix('.json').read_bytes())
    check(meta==saved['metrics'],'local metadata')
    check(stable(meta)==stable(public()[h,mode,step]),'archived metadata')
    check(meta['source']==p.source(),'implementation signature')
    return saved


def same(left,right):
    if type(left) is not type(right):
        return False
    if isinstance(left,dict):
        return list(left)==list(right) and all(same(left[k],right[k]) for k in left)
    if isinstance(left,(tuple,list)):
        return len(left)==len(right) and all(same(a,b) for a,b in zip(left,right))
    if isinstance(left,torch.Tensor):
        return left.dtype==right.dtype and torch.equal(left,right)
    return left==right


class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.ModuleList([nn.Linear(32,64),nn.Tanh(),nn.Linear(64,32),nn.SiLU()])
        self.predict = nn.ModuleList([nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1)])

    def forward(self,features,groups,count):
        embedding = features
        for layer in self.encode:
            embedding = layer(embedding)
        summed = embedding.new_zeros(len(count),32).index_add(0,groups,embedding)
        avg = summed/count[:,None]
        z = torch.cat((embedding,avg[groups]),dim=-1)
        for layer in self.predict:
            z = layer(z)
        return z.view(-1)

    @torch.no_grad()
    def score(self,features,parents):
        # Include only siblings sharing the same parent in each context.
        _,ix,n = np.unique(parents,return_inverse=True,return_counts=True)
        return self(torch.from_numpy(features),torch.from_numpy(ix),torch.from_numpy(n)).numpy()


def model(h,mode='delayed',step=10000):
    saved = checkpoint(h,mode,step)
    net = Value()
    net.load_state_dict(saved['model'])
    check(checksum(net)==saved['metrics']['model'],'model signature')
    return net.eval()


def batches(data):
    start = 0
    for trial in range(0,len(data['sizes']),32):
        group = data['sizes'][trial:trial+32]
        sizes = group[group!=0]
        if not len(sizes):
            continue
        stop = start+int(sum(sizes))
        x = torch.from_numpy(data['features'][start:stop])
        y = torch.from_numpy(data['labels'][start:stop])
        bounds = np.cumsum(np.r_[0,sizes])
        rotate = np.arange(stop-start)-1
        rotate[bounds[:-1]] = bounds[1:]-1
        members = torch.from_numpy(np.repeat(np.arange(len(sizes)),sizes))
        yield x,y,y[rotate],members,torch.from_numpy(sizes)
        start = stop
    check(start==len(data['labels']),'unprocessed rows')


def objective(net,batch,mode):
    x,y,rotated,member,n = batch
    predictions = net(x,member,n)
    if mode=='immediate':
        target = y[:,0]
    elif mode=='delayed':
        target = y[:,1]
    elif mode=='shuffle':
        target = rotated[:,1]
    else:
        raise ValueError('mode')
    return ((predictions-target).square()/n[member]).sum()/len(n)


def step(net,opt,batch,mode):
    opt.zero_grad(set_to_none=True)
    loss = objective(net,batch,mode)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(net.parameters(),max_norm=1.)
    check(torch.isfinite(norm).item(),'finite gradients')
    opt.step()
    return [float(loss.detach()),float(norm)]


def gradient(net,example):
    x,y,rotated,groups,n = example
    copy = Value().double()
    copy.load_state_dict(net.state_dict())
    def cost():
        return torch.mean((copy(x.double(),groups,n)-y[:,1].double()).square())
    cost().backward()
    weights = copy.encode[0].weight
    ix = int(weights.grad.abs().flatten().argmax())
    exact = float(weights.grad.flatten()[ix])
    with torch.no_grad():
        start = float(weights.view(-1)[ix])
        def at(offset):
            weights.view(-1)[ix] = start+offset
            return float(cost())
        diff = (at(1e-5)-at(-1e-5))/(2e-5)
    check(abs(exact)>1.e-9 and abs(diff-exact)<1.e-7,'gradient')
    return [exact,diff]


@torch.no_grad()
def validation(net,data):
    totals = np.zeros(6)
    stats = Counter()
    for x,y,swapped,member,sizes in batches(data):
        score = net(x,member,sizes)
        start = 0
        for size in sizes.tolist():
            action = score[start:start+size]
            returns = y[start:start+size]
            j = int(torch.argmax(action))
            later = returns[:,1]
            stats['negative'] += int(returns[j,1]<0)
            stats['all_negative'] += int(later.max()<0)
            stats['changed'] += int(torch.any(returns[:,0]!=later))
            stats['ties'] += int((action==action[j]).sum()>1)
            totals += [1,float(returns[j,0]),float(returns[j,1]),float(later.max()),
                       float(later.mean()),float(torch.mean((action-later).square()))]
            start += size
    return totals.tolist(),stats


def start(h):
    torch.manual_seed(68015+h)
    net = Value()
    return net,torch.optim.AdamW(net.parameters(),lr=.003)


def verify_epoch(h,mode,idx,net,opt,validation_data,data,losses):
    current = STEPS[idx]
    saved = checkpoint(h,mode,current)
    check(same(net.state_dict(),saved['model']),'neural trajectory')
    check(same(opt.state_dict(),saved['optimizer']),'optimizer trajectory')
    measured,stats = validation(net,validation_data)
    result = dict(group=h,mode=mode,start=STEPS[idx-1] if idx else 0,end=current,source=p.source(),
                  model=checksum(net),validation=measured,val_hash=str(validation_data['hash']),
                  val_counts=validation_data['counts'].tolist(),batches=len(losses),
                  training=np.mean(losses,axis=0).tolist() if losses else None,
                  gradient=gradient(net,next(batches(validation_data))) if not idx else None)
    if idx:
        result.update(data=str(data['hash']),counts=data['counts'].tolist(),
                      empty=int(np.count_nonzero(data['sizes']==0)),slate=p.fingerprint(data))
    check(result==stable(saved['metrics']),f'metrics {h} {mode} {current}')
    return dict(model=result['model'],validation=measured,detail=stats)


def replay(h,mode,data):
    net,opt = start(h)
    checked = {}
    for idx,current in enumerate(STEPS):
        block = data[h,p.BLOCKS[idx-1]] if idx else None
        losses = [step(net,opt,batch,mode) for batch in batches(block)] if idx else []
        checked[current] = verify_epoch(h,mode,idx,net,opt,data[h,p.VALID],block,losses)
    return checked


def resumed(h,mode,data):
    # Restart at a block boundary using only saved model and optimizer states.
    net,opt = start(h)
    state = checkpoint(h,mode,1000)
    net.load_state_dict(state['model'])
    opt.load_state_dict(state['optimizer'])
    losses = [step(net,opt,batch,mode) for batch in batches(data[h,p.BLOCKS[-1]])]
    final = verify_epoch(h,mode,len(STEPS)-1,net,opt,data[h,p.VALID],data[h,p.BLOCKS[-1]],losses)
    return final['model']


def training(data):
    details = {}
    for h in range(8):
        if h:
            for interval in p.BLOCKS:
                data[h,interval] = p.cached(h,interval,p.source())
        for mode in MODES:
            details[h,mode] = replay(h,mode,data)
        if h:
            for interval in p.BLOCKS:
                del data[h,interval]
    recovery = {mode:resumed(0,mode,data) for mode in MODES}
    aggregate = {}
    for mode,end in product(MODES,STEPS):
        results = [details[h,mode][end] for h in range(8)]
        totals = np.sum([q['validation'] for q in results],axis=0)
        counts = Counter()
        for item in results:
            counts.update(item['detail'])
        aggregate[f'{mode}_{end}'] = dict(totals=totals.tolist(),statistics=counts,
            unscored=int(2048-totals[0]),per_eligible=float(totals[2]/totals[0]),
            per_trial=float(totals[2]/2048),by_group=[q['validation'][2]/256 for q in results])
    return dict(metadata=p.digest([stable(row) for k,row in sorted(public().items())]),
                recovery=recovery,models=96,aggregate=aggregate)


def audit():
    data,summary = p.rebuilt()
    return dict(rebuilt=summary,others=p.check_others(),training=training(data))


if __name__=='__main__':
    print(json.dumps(audit(),sort_keys=True))
