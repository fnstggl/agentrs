"""Training from counterfactual terminal bit purchases, no latent-state access."""
from hashlib import sha256
import io
import json
from pathlib import Path
from random import Random
from time import process_time
import sys
import torch
import numpy as np
from lab.graph import check
from lab.future_pairs import PairNet,continuations,encode,cost,targets,visible
from work.route import atomic,canonical,commit_once,digest
from .obscured import environment,words,A

ROOT=Path(__file__).parent
CACHE=ROOT/'.cache'/'pair'
BATCH=32
TOTAL=256


def lesson(ask,inputs):
    rows=[(w,ask(w)) for w in inputs]
    x,k,order,sign=encode(rows,A)
    paid=dict(rows)
    q=[tuple(order[j] for j in s) for s in continuations(A)]
    bits=np.empty((len(rows),len(q)),np.int8)
    for i,(w,_) in enumerate(rows):
        for j,s in enumerate(q):
            if w+s not in paid:
                paid[w+s]=ask(w+s)
            bits[i,j]=paid[w+s]^sign
    bill=[len(rows),sum(map(len,inputs)),len(paid),sum(map(len,paid))]
    return (x.astype('int8'),k,bits),bill


def batch(i):
    n=16 if i%2==0 else 32
    out=[]
    bills=[]
    for j in range(BATCH):
        base=f'splice/course/{i}/{j}'
        h=environment(Random(base+'/device'),'iid3' if j%2==0 else 'iid4')
        data,bill=lesson(h.ask,words(Random(base+'/words'),n))
        bills.append(bill)
        out.append(data)
    return tuple(np.stack(b) for b in zip(*out,strict=True)),np.sum(bills,axis=0).tolist()


def datahash(data):
    h=sha256()
    for d in data:
        h.update(d.tobytes())
    return h.hexdigest()


def collect():
    CACHE.mkdir(exist_ok=True,parents=True)
    records=[]
    counts=[0,0,0,0]
    for i in range(TOTAL):
        path=CACHE/f'training-{i}.npz'
        if not path.exists():
            started=process_time()
            d,bill=batch(i)
            elapsed=process_time()-started
            payload=io.BytesIO()
            np.savez(payload,*d,bill=bill,cpu=elapsed)
            commit_once(path,payload.getvalue())
        with np.load(path,allow_pickle=False) as f:
            d=[f[f'arr_{j}'] for j in range(3)]
            bill=f['bill'].tolist()
            records.append(dict(index=i,sha=datahash(d),bill=bill,cpu=f['cpu'].item()))
        x,k,y=(torch.from_numpy(v) for v in d)
        ok=visible(x,k,A)[2]
        known=k[:,:,1:]==0
        check(((k[:,:,1:]>0)==y.bool())[~known].all().item())
        counts[0]+=int(ok.sum())
        counts[1]+=int(targets(y)[ok].sum())
        counts[2]+=int(known.sum())
        counts[3]+=int(y[known].sum())
    report=dict(batches=records,counts=counts,bill=np.sum([v['bill'] for v in records],axis=0).tolist())
    print(report['bill'],counts,sum(x['cpu'] for x in records),flush=True)
    p=ROOT/'purchases.json'
    if p.exists():
        prior=json.loads(p.read_bytes())
        for item in (prior,report):
            for r in item['batches']:
                r.pop('cpu')
        check(prior==report)
    else:
        commit_once(p,canonical(report))


def read_data():
    records=json.loads((ROOT/'purchases.json').read_bytes())['batches']
    check(len(records)==TOTAL)
    out=[]
    for i,r in enumerate(records):
        with np.load(CACHE/f'training-{i}.npz',allow_pickle=False) as f:
            d=[f[f'arr_{j}'] for j in range(3)]
        check(i==r['index'] and r['sha']==datahash(d))
        out.append(tuple(torch.from_numpy(v) for v in d))
    return out


def initialize():
    torch.manual_seed(48183)
    net=PairNet()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
    return net,opt


def modelhash(net):
    return datahash([v.detach().cpu().numpy() for v in net.state_dict().values()])


def advance(net,opt,data,rotate):
    opt.zero_grad(set_to_none=True)
    loss=cost(net,data,rotate)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
    opt.step()
    return [float(loss.detach()),float(norm)]


def pack(net,opt,log):
    file=io.BytesIO()
    torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),log=log),file)
    return file.getvalue()


def load(raw,net,opt=None):
    state=torch.load(io.BytesIO(raw),weights_only=True)
    net.load_state_dict(state['model'])
    if opt is not None:
        opt.load_state_dict(state['optimizer'])
    return state['log']


def practice(mode,steps=4,stop=None,transform=None):
    folder=CACHE/mode
    folder.mkdir(parents=True,exist_ok=True)
    data=read_data()
    if transform is not None:
        check(mode=='within')
        data=[transform(*part) for part in data]
    net,opt=initialize()
    rotated=mode=='rotate'
    path=folder/'current.pt'
    log=[]
    if path.exists():
        log=load(path.read_bytes(),net,opt)
        check(all(r['mode']==mode for r in log))
    for epoch in range(steps):
        order=list(range(TOTAL))
        Random(1763+epoch).shuffle(order)
        for j,k in enumerate(order):
            ix=epoch*TOTAL+j
            if ix<len(log):
                check(log[ix]['batch']==k)
                continue
            start=process_time()
            v=advance(net,opt,data[k],rotated)
            log.append(dict(mode=mode,batch=k,loss=v[0],gradient=v[1],cpu=process_time()-start))
            if len(log)%32==0 or stop==len(log):
                atomic(path,pack(net,opt,log))
            if stop==len(log):
                return log
        checkpoint=folder/f'pass-{epoch+1}.pt'
        if len(log)==TOTAL*(epoch+1):
            stamp=modelhash(net)
            if not checkpoint.exists():
                atomic(checkpoint,pack(net,opt,log))
            else:
                replay,_=initialize()
                load(checkpoint.read_bytes(),replay)
                check(stamp==modelhash(replay))
            part=log[epoch*TOTAL:(epoch+1)*TOTAL]
            print(mode,epoch+1,stamp,round(sum(x['loss'] for x in part)/TOTAL,5),
                  round(sum(x['cpu'] for x in part),3),flush=True)
    return log


def frozen(name):
    net,_=initialize()
    if name!='initial':
        mode='rotate' if name=='rotate' else 'true'
        n=1 if name=='once' else 4
        check(name in ('once','true','rotate'))
        log=load((CACHE/mode/f'pass-{n}.pt').read_bytes(),net)
        check(len(log)==n*TOTAL and all(x['mode']==mode for x in log))
    return net.eval()


def history(mode):
    out=[]
    net,_=initialize()
    original=modelhash(net)
    for p in range(1,5):
        log=load((CACHE/mode/f'pass-{p}.pt').read_bytes(),net)
        part=log[(p-1)*TOTAL:p*TOTAL]
        check(len(log)==p*TOTAL and all(x['mode']==mode for x in log))
        out.append(dict(sha=modelhash(net),loss=sum(x['loss'] for x in part)/TOTAL,
                    peak=max(x['gradient'] for x in part),cpu=sum(x['cpu'] for x in part),
                    trace=digest(canonical([[x['batch'],x['loss'],x['gradient']] for x in part]))))
    return dict(initial=original,history=out)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    mode=sys.argv[1]
    if mode=='collect':
        collect()
    elif mode in ('true','rotate'):
        practice(mode)
    elif mode=='history':
        print(canonical({m:history(m) for m in ['true','rotate']}).decode())
    else:
        raise ValueError(mode)
