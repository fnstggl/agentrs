"""Fit paired selection and a matched control. Weights and optimizer stay local."""
import hashlib
import io
import json
import resource
import sys
from time import process_time,monotonic
import numpy as np
import torch
from lab.graph import check
from lab.pair_credit import PairValue
from work.route import atomic,commit_once,canonical,digest
from .practice import BLOCK,TMP,HISTORIES,arrays

SIZES=(100,1000)


def fingerprint(tensors):
    h=hashlib.sha256()
    for k,v in sorted(tensors.items()):
        x=v.detach().cpu().numpy()
        h.update(canonical([k,x.dtype.str,tuple(x.shape)]))
        h.update(x.tobytes())
    return h.hexdigest()


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def new(h):
    torch.manual_seed(135913+h)
    return PairValue(17,12,width=64,steps=2)


def data(h,n):
    items,notes=zip(*(arrays(h,j) for j in range(n//BLOCK)))
    check([q['h'] for q in notes]==[h]*(n//BLOCK))
    columns=tuple(torch.from_numpy(np.concatenate(z)) for z in zip(*items))
    check(all(len(q)==n and torch.isfinite(q).all() for q in columns))
    trace=[x for a in notes for x in a['details']]
    check(len(set(r['key'] for r in trace))==n)
    summary=dict(episodes=n,frames=sum(r['frames'] for r in trace),
        purchases=sum(r['purchases'] for r in trace),cpu=sum(a['cpu'] for a in notes),
        peak=max(a['peak'] for a in notes),shards=[a['file'] for a in notes],
        examples=digest(canonical(trace)),positive=int((columns[-1].max(1).values>0).sum()),
        conditional=int(((columns[-1]>0)&(columns[-3][:,columns[2][0]].amax(2)<=0)).sum()))
    return columns,summary


def basename(h,n,shuffled):
    return TMP/f'weights-{h}-{n}-{int(shuffled)}'


def train(h,n,shuffled,columns,detail):
    tick,t=process_time(),monotonic()
    agent=new(h)
    initial=fingerprint(agent.state_dict())
    rng=np.random.default_rng(824517+h)
    opt=torch.optim.AdamW(agent.parameters(),lr=.002)
    trace=[]
    for epoch in range(10):
        perm=rng.permutation(n)
        loss=[]
        norms=[]
        for batch in perm.reshape(-1,BLOCK):
            indices=np.roll(batch,1) if shuffled else batch
            obs=tuple(x[batch] for x in columns[:4])
            target=tuple(x[indices] for x in columns[4:])
            value=agent.loss(obs,target)
            check(torch.isfinite(value).item())
            opt.zero_grad(set_to_none=True)
            value.backward()
            norms.append(float(torch.nn.utils.clip_grad_norm_(agent.parameters(),1.,error_if_nonfinite=True)))
            opt.step()
            loss.append(float(value.detach()))
        trace.append(dict(order=digest(perm.astype('<i4').tobytes()),loss=float(np.mean(loss)),
                       maxnorm=max(norms),norm=float(np.mean(norms))))
    weights=agent.state_dict()
    raw=io.BytesIO()
    torch.save(weights,raw)
    key=basename(h,n,shuffled)
    atomic(key.with_suffix('.pt'),raw.getvalue())
    report=dict(history=h,n=n,shuffled=shuffled,source=detail,epochs=trace,
                weights=fingerprint(weights),initial=initial,parameters=sum(x.numel() for x in weights.values()),
                steps=10*n//BLOCK,wall=monotonic()-t,cpu=process_time()-tick,
                peak=resource.getrusage(0).ru_maxrss)
    commit_once(key.with_suffix('.json'),canonical(report))
    return report


def read(h,n,shuffled):
    key=basename(h,n,shuffled)
    report=json.loads(key.with_suffix('.json').read_bytes())
    agent=new(h)
    check(report['initial']==fingerprint(agent.state_dict()))
    weights=torch.load(key.with_suffix('.pt'),map_location='cpu',weights_only=True)
    check(fingerprint(weights)==report['weights'])
    agent.load_state_dict(weights)
    return agent.eval(),report


def run(h):
    configure()
    check(h in HISTORIES)
    for n in SIZES:
        columns,detail=data(h,n)
        for shuffled in (False,True):
            key=basename(h,n,shuffled)
            if not key.with_suffix('.json').exists():
                train(h,n,shuffled,columns,detail)
            agent,report=read(h,n,shuffled)
            check(report['source']==detail)
            print(h,n,shuffled,round(report['cpu'],2),report['weights'][:12],flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
