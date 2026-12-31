"""Fit with measured continuation labels and a public noise channel, CPU only."""
from time import monotonic, process_time
import gzip
import io
import json
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
import sys
import numpy as np
import torch
from torch.nn import functional as F
from lab.alias_writer import Writer, features, history, quantize
from work.route import HERE, require, canonical, atomic, commit_once, digest

DIR = Path(__file__).parent
CACHE = HERE/'.cache'/'aliases'/'models'
LIMITS = {0:0,100:100,600:1000,3000:10000}
SEED = 532119


def load(name):
    data = json.loads(gzip.decompress((DIR/(name+'.json.gz')).read_bytes()))
    return (features(torch.tensor([r[0] for r in data])),
            torch.tensor([r[1][2:] for r in data],dtype=torch.float32))


def batch(x,y,k,model):
    a = x[:,:k]
    current = history(a,2*y[:,:k]-1,torch.ones_like(y[:,:k]))
    params = model(current)
    eta = torch.bmm(x[:,k:],params.unsqueeze(-1)).squeeze(-1)
    test = y[:,k:]
    loss = F.binary_cross_entropy(.0625+.875*eta.sigmoid(),test)
    return loss,params,test


@torch.no_grad()
def check(model,unseen):
    x,y = unseen
    loss,p,test = batch(x,y,14,model)
    q = quantize(p).float()
    result = torch.bmm(x[:,14:],q.unsqueeze(-1)).squeeze(-1)
    return dict(bits=test.numel(),hits=int(((result>0)==test).sum()),
                target=int(test.sum()),loss=float(loss),nonzero=int((q!=0).sum()))


def fingerprint(model):
    return digest(b''.join(p.data.numpy().tobytes() for p in model.parameters()))


def update(model,opt,pairs,step,arm):
    n = next(v for k,v in LIMITS.items() if k>=step)
    rng = np.random.default_rng(489001+step)
    k = int(rng.choice([6,10,14,20,24]))
    select = rng.integers(n,size=64)
    take = (select+n//2)%n if arm=='shuffle' else select
    opt.zero_grad(set_to_none=True)
    loss,pars,targets = batch(pairs[0][select],pairs[1][take],k,model)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),3,error_if_nonfinite=True)
    opt.step()
    return [step,n,k,float(loss.detach()),float(norm)]


def dump(pack):
    buf = io.BytesIO()
    torch.save(pack,buf)
    return buf.getvalue()


def writer(arm,step):
    model = Writer()
    state = torch.load(CACHE/arm/f'{step}.pt',map_location='cpu',weights_only=True)
    require(state['arm']==arm and state['step']==step,'checkpoint')
    model.load_state_dict(state['model'])
    require(fingerprint(model)==state['digest'],'checkpoint weights')
    return model.eval()


def train(arm,end):
    require(arm in ('true','shuffle') and 0<end<=3000,'requested arm')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    t,w = process_time(),monotonic()
    home = CACHE/arm
    home.mkdir(parents=True,exist_ok=True)
    model = Writer()
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    data,test = load('practice'),load('practice-check')
    path = home/'last.pt'
    i = 0
    result = dict(arm=arm,parameters=sum(v.numel() for v in model.parameters()),
                  training=[],checks={},clocks=[],start=fingerprint(model))
    if path.is_file():
        s = torch.load(path,map_location='cpu',weights_only=True)
        i,result = s['step'],s['result']
        require(result['arm']==arm,'resume')
        model.load_state_dict(s['model'])
        opt.load_state_dict(s['opt'])
        require(fingerprint(model)==s['digest'],'resumed model')
        print('resumed',arm,i,s['digest'],flush=True)
        if end<=i:
            require(end==i,'backward')
            if end==3000:
                commit_once(DIR/f'train-{arm}.json.gz',gzip.compress(canonical(result),mtime=0))
            return
    else:
        def initial():
            return dict(check(model,test),hash=fingerprint(model))
        result['checks']['0'] = initial()
        commit_once(home/'0.pt',dump(dict(arm=arm,step=0,model=model.state_dict(),digest=fingerprint(model))))
    for j in range(i+1,end+1):
        result['training'].append(update(model,opt,data,j,arm))
        if j%100 and j!=end:
            continue
        h = fingerprint(model)
        if j in LIMITS or j==40:
            result['checks'][str(j)] = dict(check(model,test),hash=h)
            saved = dict(arm=arm,step=j,model=model.state_dict(),digest=h)
            atomic(home/f'{j}.pt',dump(saved))
            print(j,result['checks'][str(j)],flush=True)
        result['clocks'].append([j,process_time()-t,monotonic()-w,getrusage(RUSAGE_SELF).ru_maxrss])
        atomic(path,dump(dict(step=j,model=model.state_dict(),opt=opt.state_dict(),digest=h,result=result)))
        t,w = process_time(),monotonic()
    if end==3000:
        commit_once(DIR/f'train-{arm}.json.gz',gzip.compress(canonical(result),mtime=0))


if __name__=='__main__':
    train(sys.argv[1],int(sys.argv[2]))
