"""Continuing chronological adaptation of a reviser with matched counterfactuals."""
import io
import json
from pathlib import Path
import resource
import sys
from time import process_time,monotonic
import numpy as np
import torch
from lab.ordinal import Revision
from lab.graph import check
from work.route import canonical,digest,atomic,commit_once
from thermal.fit import configure,fingerprint
from .adapt import context,targets
from .experience import BATCH,HISTORIES,batch,FUTURE

ROOT=Path(__file__).parent
TMP=ROOT/'.cache'
ARMS=('true','rotate','blind')
SIZES=(100,1000,10000)
LENGTHS=(16,16,32,8,16,32,4,16,2,32)


def new(h):
    torch.manual_seed(781212+h)
    return Revision()


def tensors(*args):
    return tuple(torch.from_numpy(x) for x in args)


def example(h,j):
    tape,y,goal,wins=batch(h,j)
    n=LENGTHS[j%len(LENGTHS)]
    t=tape[:,:n]
    out=y[:,:n]
    correct=tensors(*context(t,out))
    totals=np.unpackbits(t,axis=-1).sum(-1)
    nominal=(totals[:,:,0]>=totals[:,:,1]).astype(np.int8)^out[:,0:1]^1
    blind=tensors(*context(t,nominal))
    future=tensors(*targets(goal,wins,y[:,0]))
    rotated=tuple(torch.roll(x,shifts=1,dims=0) for x in future)
    return ((correct,future),(correct,rotated),(blind,future)),dict(
         n=n,tape=digest(tape.tobytes()),paid=digest(y.tobytes()),
         future=digest(goal.tobytes()),answers=digest(wins.tobytes()))


def initial(h):
    agent=new(h)
    opt=torch.optim.AdamW(agent.parameters(),lr=.004)
    return agent,opt


def step(agent,opt,args):
    value=agent.loss(*args)
    check(torch.isfinite(value).item())
    opt.zero_grad(set_to_none=True)
    value.backward()
    grad=float(torch.nn.utils.clip_grad_norm_(agent.parameters(),1.,error_if_nonfinite=True))
    opt.step()
    return float(value.detach()),grad


def file(h,n):
    return TMP/f'learn-{h}-{n}'


def restore(h,n):
    cfg=[initial(h) for _ in ARMS]
    if n==0:
        return cfg,dict(history=h,size=0,digests=[fingerprint(a.state_dict()) for a,_ in cfg])
    key=file(h,n)
    r=json.loads(key.with_suffix('.json').read_bytes())
    raw=key.with_suffix('.pt').read_bytes()
    check((r['history'],r['size'],r['checkpoint'])==(h,n,digest(raw)))
    data=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    for (a,opt),(w,s),sig in zip(cfg,data,r['digests'],strict=True):
        check(fingerprint(w)==sig)
        a.load_state_dict(w)
        opt.load_state_dict(s)
    return cfg,r


def update(h,start,end,models):
    info=[]
    work=[]
    clocks=[0.]*len(models)
    t0,w0=process_time(),monotonic()
    for j in range(start//BATCH,end//BATCH):
        args,log=example(h,j)
        results=[]
        for i,(model,opt) in enumerate(models):
            t=process_time()
            results.append(step(model,opt,args[i]))
            clocks[i]+=process_time()-t
        work.append(results)
        info.append(log)
    buf=io.BytesIO()
    states=[(a.state_dict(),opt.state_dict()) for a,opt in models]
    torch.save(states,buf)
    raw=buf.getvalue()
    rec=dict(history=h,size=end,previous=start,batches=info,steps=work,
           digests=[fingerprint(w) for w,_ in states],checkpoint=digest(raw),bytes=len(raw),
           training=clocks,cpu=process_time()-t0,wall=monotonic()-w0,
           peak=resource.getrusage(0).ru_maxrss,queries=(32+FUTURE)*(end-start),
           observed=sum(i['n']+FUTURE for i in info)*BATCH,
           parameters=sum(x.numel() for x in models[0][0].parameters()))
    return raw,rec


def run(h):
    check(h in HISTORIES)
    configure()
    TMP.mkdir(exist_ok=True)
    prev=0
    for n in SIZES:
        models,before=restore(h,prev)
        key=file(h,n)
        if not key.with_suffix('.json').exists():
            raw,r=update(h,prev,n,models)
            r['initial']=before['digests']
            atomic(key.with_suffix('.pt'),raw)
            commit_once(key.with_suffix('.json'),canonical(r))
        _,r=restore(h,n)
        check(before['digests']==r['initial'] and r['previous']==prev)
        print(h,n,round(r['cpu'],2),','.join(z[:10] for z in r['digests']),flush=True)
        prev=n


if __name__=='__main__':
    for h in sys.argv[1:]:
        run(int(h))
