"""Fit future-test probabilities, using separate frozen training histories."""
from pathlib import Path
import json
import gzip
import sys

import torch

from .network import Propose, serialize, restore, target, public, losses
from .records import CACHE, ROOT, measure, digest, canonical, commit_once, pack, require
from .practice import SMALL

VARIANTS = ('start','short','trained','shuffle')


def ready():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def tensors(rows):
    x,y = [[r[k] for r in rows] for k in ('x','y')]
    a,b = public([w[:16] for w in x],[w[:16] for w in y],SMALL)
    c,d = target(x,y,SMALL)
    return a,b,c,d


def data(h):
    rows = json.loads((CACHE/'practice'/str(h)/'complete.json').read_bytes())
    require([(r['h'],r['i']) for r in rows]==[(h,i) for i in range(1064)],'split')
    lock = json.loads(gzip.decompress((ROOT/'practice.json.gz').read_bytes()))
    for block,group in enumerate((rows[:1000],rows[1000:])):
        require(digest(canonical([[t['x'],t['y']] for t in group]))==
                lock[2*h+block]['digest'],'changed tape')
    return tensors(rows[:1000]),tensors(rows[1000:])


def metrics(model,batch):
    a,b,c,d = batch
    with torch.no_grad():
        logits,mode = model(a,b)
        edge,clock = losses(logits,mode,c,d)
        return dict(edge=float(edge),clock=float(clock),joint=float(edge+.2*clock),
                    prediction=digest(logits.numpy().tobytes()+mode.numpy().tobytes()))


def optimize(model,train,h,n,shuffle):
    rng = torch.Generator().manual_seed(741000+h)
    opt = torch.optim.Adam(model.parameters(),lr=.004)
    a,b,c,d = [v[:n] for v in train]
    tape = (torch.randperm(n,generator=torch.Generator().manual_seed(751000+h))
            if shuffle else torch.arange(n))
    c,d = c[tape],d[tape]
    record = []
    for epoch in range(12):
        indices = torch.randperm(n,generator=rng)
        length = (4*torch.randint(1,5,(n,),generator=rng) if epoch%2==0
                  else torch.full((n,),16))
        running = torch.zeros(3)
        steps = 0
        for idx in indices.split(32):
            opt.zero_grad(set_to_none=True)
            scores = model(a[idx],b[idx],keep=length[idx])
            edge,mode = losses(*scores,c[idx],d[idx])
            loss = edge+.20*mode
            require(bool(torch.isfinite(loss)),'nonfinite update')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            steps += 1
            running += len(idx)*torch.stack([edge.detach(),mode.detach(),norm])
        record.append(dict(epoch=epoch,steps=steps,prefixes=int(length.sum()),
                           means=(running/n).tolist(),order=digest(canonical(
                               [indices.tolist(),length.tolist()]))))
    return dict(epochs=record,shuffle=digest(canonical(tape.tolist())))


def run_one(h,variant,train,hold):
    torch.manual_seed(724000+h)
    model,init = measure(Propose)
    n = dict(start=0,short=100,trained=1000,shuffle=1000)[variant]
    (work,bill) = measure(lambda:optimize(model,train,h,n,variant=='shuffle') if n else {})
    state = serialize(model)
    out = canonical(state)
    # Evaluation reads the persisted precision only. No optimizer state crosses.
    score,test = measure(lambda:metrics(restore(json.loads(out)),hold))
    return dict(h=h,variant=variant,n=n,work=work,cost=bill,init=init,score=score,judge=test,
                theta=state,sha=digest(out),bytes=len(out))


def fit(h):
    folder = CACHE/'theta'/str(h)
    folder.mkdir(parents=True,exist_ok=True)
    if all((folder/(v+'.json')).exists() for v in VARIANTS):
        return
    (train,hold),pre = measure(data,h)
    bill = folder/f'prepare-{len(list(folder.glob("prepare-*.json")))}.json'
    commit_once(bill,canonical(pre))
    for v in VARIANTS:
        file = folder/(v+'.json')
        if not file.exists():
            item = run_one(h,v,train,hold)
            commit_once(file,canonical(item))
            print(h,v,round(item['score']['joint'],5),round(item['cost']['cpu'],2),flush=True)


def collect():
    report = []
    for h in range(8):
        p = CACHE/'theta'/str(h)
        charge = [json.loads(x.read_bytes()) for x in sorted(p.glob('prepare-*.json'))]
        rows = [json.loads((p/(v+'.json')).read_bytes()) for v in VARIANTS]
        require(bool(charge) and all(r['h']==h and r['variant']==v and
                    digest(canonical(r['theta']))==r['sha'] for r,v in zip(rows,VARIANTS)),'weights')
        require([x['order'] for x in rows[2]['work']['epochs']]==
                [x['order'] for x in rows[3]['work']['epochs']],'training order')
        report.append(dict(h=h,preparation=charge,models=rows))
    commit_once(ROOT/'theta.json.gz',pack(report))


def weights(h):
    items = json.loads(gzip.decompress((ROOT/'theta.json.gz').read_bytes()))
    require([k['h'] for k in items]==list(range(8)),'histories')
    result = {}
    for v,r in zip(VARIANTS,items[h]['models'],strict=True):
        require(r['variant']==v and digest(canonical(r['theta']))==r['sha'],'state')
        result[v] = restore(r['theta'])
    return result


if __name__=='__main__':
    ready()
    if len(sys.argv)>1:
        for h in map(int,sys.argv[1:]):
            fit(h)
    else:
        collect()
