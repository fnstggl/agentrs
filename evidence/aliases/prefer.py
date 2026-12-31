"""Learning which paid edit should be inspected next, using branch Brier gains."""
from resource import getrusage,RUSAGE_SELF
from time import process_time,monotonic
import gzip
import numpy as np
import torch
from lab.alias_value import Scorer
from .train import CACHE,DIR,fingerprint,dump
from work.route import digest,canonical,atomic,commit_once,require

ARMS = ('delayed','short','blind','rotated')
LOCAL = CACHE/'credit'


def vectors(name):
    with np.load(LOCAL/(name+'.npz'),allow_pickle=False) as d:
        return torch.tensor(d['v']),torch.tensor(d['advantages'])


def normalize(data,center,scale,arm):
    z = ((data-center)/scale).clamp(-6,6)
    if arm=='blind':
        z[...,1:] = 0
    return z


def load_value(arm):
    d = torch.load(LOCAL/(arm+'.pt'),map_location='cpu',weights_only=True)
    require(d['arm']==arm and d['step']==2000,'not ready')
    v = Scorer()
    v.load_state_dict(d['model'])
    require(d['hash']==fingerprint(v),'weight mismatch')
    return v.eval(),d['center'],d['scale']


def predict(policy,v,arm):
    network,center,scale = policy
    y = network(normalize(v,center,scale,arm))/100
    return y-y.mean(1,keepdim=True)


@torch.no_grad()
def validation(policy,test,arm):
    v,y = test
    p = predict(policy,v,arm)
    j = p.argmax(1)
    take = torch.arange(len(v))
    chosen = y[take,j]
    excess = y-y.mean(1,keepdim=True)
    return dict(predicted=p[take,j].tolist(),positions=j.tolist(),achieved=chosen.tolist(),
                gain=excess[take,j].tolist(),average=chosen.mean(0).tolist(),
                advantage=excess[take,j].mean(0).tolist(),
                mse=((p[:,:,None]-excess)**2).mean((0,1)).tolist(),
                null=excess.square().mean((0,1)).tolist(),oracle=y.amax(1).mean(0).tolist())


def train(arm,data,test):
    t,w = process_time(),monotonic()
    v,y = data
    center,scale = v.mean((0,1)),v.std((0,1)).clamp_min(.01)
    x = normalize(v,center,scale,arm)
    target = y[:,:,int(arm!='short')]
    target = 100*(target-target.mean(1,keepdim=True))
    if arm=='rotated':
        target = target.roll(3,1)
    torch.manual_seed(82446)
    model = Scorer()
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    path = LOCAL/(arm+'.pt')
    start,trace,times = 0,[],[]
    if path.exists():
        d = torch.load(path,map_location='cpu',weights_only=True)
        require(d['arm']==arm,'resume')
        model.load_state_dict(d['model'])
        opt.load_state_dict(d['optimizer'])
        trace,start,times = d['trace'],d['step'],d['times']
        require(fingerprint(model)==d['hash'] and len(trace)==start,'stale')
    for j in range(start+1,2001):
        rng = np.random.default_rng(281000+j)
        ids = rng.integers(len(x),size=64)
        opt.zero_grad(set_to_none=True)
        out = model(x[ids])
        loss = (out-out.mean(1,keepdim=True)-target[ids]).square().mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
        opt.step()
        trace.append([float(loss.detach()),float(norm)])
        if j%250==0:
            times.append([process_time()-t,monotonic()-w,getrusage(RUSAGE_SELF).ru_maxrss])
            atomic(path,dump(dict(arm=arm,step=j,model=model.state_dict(),optimizer=opt.state_dict(),
                                  hash=fingerprint(model),trace=trace,times=times,
                                  center=center,scale=scale)))
            t,w = process_time(),monotonic()
    check = validation(load_value(arm),test,arm)
    print(arm,check['average'],check['advantage'],check['mse'],check['null'],flush=True)
    return dict(arm=arm,hash=fingerprint(model),times=times,checks=check,
                trace=trace,parameters=sum(p.numel() for p in model.parameters()))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data,test = vectors('practice'),vectors('practice-check')
    records = [train(arm,data,test) for arm in ARMS]
    commit_once(DIR/'preferences.json.gz',gzip.compress(canonical(records),mtime=0))
