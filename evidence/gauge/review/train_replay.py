"""Independent replay of the gauge practice data, exposure and training updates."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
ARMS = ('live','repeat','shift')
LEVELS = (0,100,1000,10000)


def check(fact, message):
    if not fact:
        raise ValueError(message)


def digest(value):
    if not isinstance(value,bytes):
        value = json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(value).hexdigest()


def price(cases):
    count = cases*32
    return dict(orders=count, resets=count, tokens=8*count, fields=24*count,
                replies=8*count, requests=count, actions=10*count)


def generate(g, block):
    # Use the frozen PRNG streams and independently evolve all order states.
    rng = np.random.default_rng([1198001,g,block])
    dims = (100,32,8)
    x = rng.integers(0,36,dims,dtype=np.int16)
    lines = np.argsort(rng.random((100,4,8)),axis=2).reshape(100,32,1)
    flags = rng.integers(0,4,dims)
    address = np.where(rng.random(dims)<.19,8,lines)
    x[::2] = ((address<<2)|flags)[::2]
    x[:,0] = 32
    x[:,1] = 33

    law = np.random.default_rng([1198002,g,block])
    gains = (2*law.integers(2,size=(100,9))-1)*law.uniform(.29,.94,(100,9))
    gains[:,8] = .81
    a = law.uniform(.39,.61,100)
    b = (2*law.integers(2,size=100)-1)*law.uniform(.30,.37,100)
    family = law.integers(4,size=100)
    carry = law.uniform(.34,.92,100)*(family!=0)
    interact = law.uniform(-.40,.40,100)*(family==2)
    bias = law.uniform(.35,.68,100)
    mod = law.uniform(.36,.93,100)
    uniforms = law.random(dims)
    evidence = np.take_along_axis(gains[:,None,:],x>>2,axis=2) * ((x&1)*2-1)
    only = ((x&2)>0)&(family[:,None,None]==3)
    decay = carry[:,None,None]+evidence*interact[:,None,None]
    decay[only] = (bias[:,None,None]+mod[:,None,None]*evidence)[only]
    evidence[only] = 0.
    v = np.zeros((100,32))
    y = np.empty(dims,np.int8)
    for t in range(8):
        v = np.minimum(1.,np.maximum(-1.,decay[...,t]*v+evidence[...,t]))
        y[...,t] = a[:,None]+v*b[:,None] > uniforms[...,t]
    return x,y


def minibatches(g, i):
    order = np.random.default_rng([27741,g,i])
    sizes = np.array([4,8,16,16,16,24])[order.integers(6,size=4)]
    return list(zip(sizes.tolist(),np.split(order.permutation(100),4)))


def features(x,y):
    # Within-word offsets, then exact integer reductions by (installation,slot).
    m = len(x)
    orient = np.where((y[:,1]-y[:,0]).sum(1)>0,1,-1)[:,None,None]
    value = orient*(2*y-1)
    s = (x&1)*2-1
    pad = np.pad(value,((0,0),(0,0),(2,2)))
    old,pre,post,new = (pad[:,:,j:j+8] for j in [0,1,3,4])
    last = np.roll(x,1,axis=2)
    same = (last>>2)==(x>>2)
    same[:,:,0] = False
    prior_format = (last>>1)&1
    prior_format[:,:,0] = 0
    concord = same*s*((last&1)*2-1)
    sv = s*value
    rows = (sv,value,s,sv*pre,sv*post,s*pre,s*post,value*pre,value*post,
            s*old,s*new,pre*post,sv*old,value*old,sv*new,same,concord,
            concord*sv,concord*value*pre,prior_format*sv)
    slots = ((x>>1)+18*np.arange(m)[:,None,None]).ravel()
    def sums(z):
        v = np.bincount(slots,None if z is None else z.ravel(),minlength=18*m)
        return torch.from_numpy(v).float()
    cnt = sums(None)[:,None]
    lhs = torch.stack([sums(f) for f in rows],dim=1) / torch.sqrt(1+cnt)
    tag = torch.arange(m*18)%18
    aux = torch.stack((tag%2,tag>=16),dim=1)
    return torch.cat((lhs,cnt.log1p(),aux),1).view(m,9,2,23)


def initialize(g):
    torch.manual_seed(292810+g)
    # Standard layers give the declared initialization sequence and parameter order.
    layers = nn.ModuleDict()
    for name,width in [('embed',23),('query',48),('key',48),('message',48)]:
        layers[name] = nn.Linear(width,48)
    layers['mix'] = nn.GRUCell(96,48)
    layers['out'] = nn.Linear(48,3)
    return layers


def state_hash(data):
    return digest(b''.join(k.encode()+data[k].tobytes() for k in sorted(data)))


def weights(model):
    return state_hash({k:t.detach().numpy() for k,t in model.state_dict().items()})


def propose(model, f):
    def dense(name,t):
        p = model[name]
        return F.linear(t,p.weight,p.bias)
    h = F.silu(dense('embed',f))
    cell = model['mix']
    for _ in range(2):
        z = h.view(len(f),18,48)
        logits = torch.bmm(dense('query',z),dense('key',z).transpose(1,2))
        coeff = torch.softmax(logits/math.sqrt(48),dim=2)
        context = torch.bmm(coeff,dense('message',z))
        neighbors = h.flip([2]).view_as(z)
        h = torch.ops.aten.gru_cell(torch.cat((neighbors,context),2).view(-1,96),
                                   z.view(-1,48),cell.weight_ih,cell.weight_hh,
                                   cell.bias_ih,cell.bias_hh).view_as(h)
    return 32*torch.tanh(dense('out',h)*.5)


class Integer(torch.autograd.Function):
    @staticmethod
    def forward(ctx,t):
        return torch.copysign(torch.floor(.5+t.abs()),t)

    @staticmethod
    def backward(ctx,gradient):
        return gradient


def objective(c,x,y,n,shift):
    check(n in (4,8,16,24),'view')
    tokens = torch.as_tensor(np.concatenate((x[:,:n],x[:,24:]),1),dtype=torch.long)
    items = Integer.apply(c).view(len(x),18,3)
    addresses = (torch.arange(len(x))[:,None,None],tokens>>1)
    a,b,d = items[addresses].unbind(-1)
    sign = ((tokens&1)*2-1).float()
    drive = (a*sign)/16
    leak = (b+d*sign)/16
    updates = []
    z = torch.zeros_like(drive[:,:,0])
    for j in range(8):
        z = Integer.apply(torch.tanh(drive[:,:,j]+z*leak[:,:,j])*32)/32
        updates.append(z)
    stream = torch.stack(updates,2)
    offset = torch.tensor([.4,.5,.6]).repeat_interleave(2)
    slope = torch.tensor([.34,-.34]).repeat(3)
    response = torch.as_tensor(y[:,:n],dtype=torch.bool).view(len(y),1,-1)
    risk = offset[:,None]+stream[:,:n].reshape(len(y),1,-1)*slope[:,None]
    logmass = torch.where(response,risk,1-risk).log().sum(-1)
    prior = torch.softmax(logmass,1)
    pred = (prior@offset)[:,None,None]+(prior@slope)[:,None,None]*stream[:,n:]
    target = y[:,24:]
    if shift:
        target = target[np.arange(-1,len(y)-1)]
    goals = torch.as_tensor(target,dtype=torch.float32)
    return F.binary_cross_entropy(pred,goals), (pred-goals).square().mean()


def prediction(model,x,y,n,shift=False):
    coeff = propose(model,features(x[:,:n],y[:,:n]))
    return objective(coeff,x,y,n,shift)


def replay(g, arm, row, cache=None):
    """Every four-update block, with real labels on all pre-update forecasts."""
    m = initialize(g)
    opt = torch.optim.Adam(m.parameters(),lr=.003)
    check(weights(m)==row['hashes']['0'],'initial')
    fixed = generate(g,0) if arm=='repeat' else None
    for i,record in enumerate(row['records']):
        x,y = fixed if fixed is not None else generate(g,i)
        with torch.no_grad():
            before = [v.item() for v in prediction(m,x,y,16)]
        check(before==record['pre'],(g,arm,i,'pre'))
        for j,(n,ix) in enumerate(minibatches(g,i)):
            opt.zero_grad(set_to_none=True)
            loss,error = prediction(m,x[ix],y[ix],n,arm=='shift')
            loss.backward()
            norm = nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            out = dict(n=n,loss=loss.item(),mse=error.item(),gradient=norm.item())
            check(out==record['scores'][j],(g,arm,i,j,'metrics'))
        check(weights(m)==record['weight'],(g,arm,i,'weight'))
        if arm=='live' and g==0 and i==0:
            # Exercise continuation from an in-memory optimizer boundary.
            restore = initialize(g)
            restore.load_state_dict(m.state_dict())
            opt2 = torch.optim.Adam(restore.parameters(),lr=.003)
            opt2.load_state_dict(opt.state_dict())
            m,opt = restore,opt2
    if cache is not None:
        st = torch.load(cache/f'{arm}-{g}'/'progress.pt',weights_only=True,map_location='cpu')
        check(st['records']==row['records'] and st['snapshots']==row['hashes']
              and st['group']==g and st['arm']==arm,'archive linkage')
        for key,param in m.state_dict().items():
            check(torch.equal(param,st['net'][key]),'final model')
        check(opt.state_dict()['param_groups']==st['opt']['param_groups'],'optimizer hyperparameters')
        for k,values in opt.state_dict()['state'].items():
            for name,value in values.items():
                check(torch.equal(value,st['opt']['state'][k][name]),'final optimizer')
    return weights(m)


def stable(records):
    return digest([{k:v for k,v in r.items() if k!='cost'} for r in records])


def costs(items):
    for c in items:
        check(set(c)=={'cpu','wall','kib'} and all(v>=0 and math.isfinite(v) for v in c.values()),
              'meter')
    return dict(cpu=math.fsum(c['cpu'] for c in items),wall=math.fsum(c['wall'] for c in items),
                max_kib=max(c['kib'] for c in items))


def checkpoint(cache,g,arm,n,h):
    base = cache/f'{arm}-{g}'
    with np.load(base/f'{n}.npz',allow_pickle=False) as arrays:
        check(state_hash(dict(arrays))==h==(base/f'{n}.sha').read_text(),'local model')


def audit(root,cache=None,all_groups=False):
    def read(label):
        return json.loads(gzip.decompress((root/(label+'.json.gz')).read_bytes()))
    data = {arm:read('training-'+arm) for arm in ARMS}
    check(all(len(histories)==8 for histories in data.values()),'coverage')
    ids = []
    schedules = []
    shared = []
    counts = Counter()
    for g in range(8):
        init = weights(initialize(g))
        for i in range(100):
            x,y = generate(g,i)
            receipt = data['live'][g]['records'][i]['exposure']
            check(receipt==dict(cases=100,charge=price(100),index=i,orders=digest(x.tobytes()),
                                replies=digest(y.tobytes()),cost=receipt['cost']),'draws')
            ids.append([g,i,receipt['orders'],receipt['replies']])
            shared.append(receipt['cost'])
            if cache is not None:
                with np.load(cache/f'paid-{g}'/f'{i}.npz',allow_pickle=False) as z:
                    check(json.loads(z['info'].tobytes())==receipt and
                          np.array_equal(z['x'],x) and np.array_equal(z['y'],y),'paid arrays')
            plan = minibatches(g,i)
            schedules.append([[n,ids.tolist()] for n,ids in plan])
            for n,ix in plan:
                counts[n] += len(ix)
            for arm in ARMS:
                record = data[arm][g]['records'][i]
                block = 0 if arm=='repeat' else i
                check(record['step']==i and record['exposure']==data['live'][g]['records'][block]['exposure'],
                      'treatment exposure')
                check([r['n'] for r in record['scores']]==[n for n,_ in plan],'view schedule')
                check(len(record['weight'])==64 and len(record['pre'])==2 and all(
                    r['gradient']>0 and math.isfinite(r['gradient']) and 0<r['mse']<1
                    and math.isfinite(r['loss']) for r in record['scores']),'trajectory')
        for arm in ARMS:
            item = data[arm][g]
            check((item['group'],item['arm'],len(item['records']))==(g,arm,100),'identity')
            hashes = {str(n):item['records'][n//100-1]['weight'] if n else init for n in LEVELS}
            check(item['hashes']==hashes,'parameter links')
            if cache is not None:
                for n,h in hashes.items():
                    checkpoint(cache,g,arm,n,h)
        check(data['live'][g]['records'][0]['weight']==data['repeat'][g]['records'][0]['weight']
              !=data['shift'][g]['records'][0]['weight'],'initial controls')
        check(len({data[a][g]['hashes']['10000'] for a in ARMS})==3,'final controls')
    check(len({(e[2],e[3]) for e in ids})==800,'duplicate exposure')
    par = read('parity')
    prefix = data['live'][0]['records'][:2]
    check(par['actions']==0 and par['seal']==stable(prefix)
          and par['weights']==[e['weight'] for e in prefix],'pause seal')
    if cache is not None:
        for j, name in enumerate(('live_continuous-0','live_paused-0')):
            run = torch.load(cache/name/'progress.pt',map_location='cpu',weights_only=True)
            check(stable(run['records'])==par['seal'] and
                  [r['cost'] for r in run['records']]==par['bills'][j],'pause branches')
    results = {}
    for arm,groups in data.items():
        logs = [r for v in groups for r in v['records']]
        grad = [r['gradient'] for v in logs for r in v['scores']]
        results[arm] = dict(blocks=len(logs), steps=len(grad), above_clip=sum(t>1 for t in grad),
                            min_grad=min(grad),max_grad=max(grad),meter=costs([r['cost'] for r in logs]),
                            distinct_cases=800 if arm=='repeat' else 80000,
                            parameters=digest([v['hashes'] for v in groups]),
                            replay=[replay(i,arm,item,cache) for i,item in enumerate(groups)
                                    if i==0 or all_groups])
    return dict(arms=results,draws=digest(ids),prices=price(80000),views_per_arm=dict(counts),
                practice=costs(shared),schedule=digest(schedules),parity=par['seal'],
                parity_cost=costs(sum(par['bills'],[])),checkpoint_links=8*4*3,
                local_check=cache is not None,torch=str(torch.__version__),numpy=np.__version__)


if __name__=='__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--root',type=Path,default=Path('gauge'))
    args.add_argument('--cache',type=Path)
    args.add_argument('--all-groups',action='store_true')
    opt = args.parse_args()
    print(json.dumps(audit(opt.root,opt.cache,opt.all_groups),sort_keys=True,separators=(',',':')))
