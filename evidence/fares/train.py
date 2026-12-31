"""Repeatable updates. Private tensor checkpoints, public incremental receipts."""
from io import BytesIO
import sys
import numpy as np
import torch
from .network import Relation,incidence,sample
from .practice import draw,gains
from .records import (CACHE,path,commit_once,digest,canonical,read,measure,require,
                      pack)

STOPS=(0,100,1000,10000)
BATCH=25


def fingerprint(tensors):
    return digest(b''.join(t.detach().numpy().tobytes() for t in tensors))


def checkpoint(h,shuffle,n):
    return CACHE/'prior'/f'{h}-{int(shuffle)}-{n}.pt'


def trace(shuffle,h):
    return path(f"learn-{int(shuffle)}-{h}")


def blank(h):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(710212+h)
    net=Relation()
    ma=[torch.zeros_like(p)for p in net.parameters()]
    sq=[torch.zeros_like(p)for p in net.parameters()]
    return net,ma,sq


def restore(h,shuffle,n):
    loc=checkpoint(h,shuffle,n)
    data=torch.load(loc,map_location='cpu',weights_only=True)
    net,_,_=blank(h)
    net.load_state_dict(data['net'])
    require(data['n']==n and data['h']==h and data['shuffle']==shuffle and
            fingerprint(net.parameters())==data['sha'],'prior')
    return net,data


def observe(h,step):
    return draw([710213,h,step],BATCH)


def update(net,ma,sq,h,shuffle,step):
    (m,x,y,ids,test),validate=observe(h,step)
    net.zero_grad(set_to_none=True)
    edge,clock=net(m,incidence(m,x,y))
    estimate=sample((edge,clock),ids)
    # Commit to the proposed trials and all predictions before each paired return.
    pre=digest(b''.join([v.tobytes()for v in (x,y,ids,test)])+
               fingerprint([edge,clock,estimate]).encode())
    replies=validate()
    outcome=gains(replies)
    perm=np.random.default_rng([710214,h,step]).permutation(BATCH)
    goal=torch.from_numpy(outcome[perm]if shuffle else outcome)
    err=(estimate-goal).square().mean(0)
    loss=err.mean()+.12*err[-1]
    loss.backward()
    grad=fingerprint([p.grad for p in net.parameters()])
    with torch.no_grad():
        t=step+1
        rate=.005*(1-.7*step/400)
        for p,a,b in zip(net.parameters(),ma,sq,strict=True):
            a.lerp_(p.grad,.1)
            b.mul_(.999).addcmul_(p.grad,p.grad,value=.001)
            p.addcdiv_(a,b.sqrt().div_((1-.999**t)**.5).add_(1e-8),value=-rate/(1-.9**t))
    return dict(t=t,routes=m,before=pre,prefix=digest(x.tobytes()+y.tobytes()),
                returns=digest(replies.tobytes()),targets=digest(goal.numpy().tobytes()),
                loss=err.detach().tolist(),grad=grad,after=fingerprint(net.parameters()))


def segment(net,ma,sq,h,shuffle,start,end):
    rows=[]
    for j in range(start//BATCH,end//BATCH):
        rows.append(update(net,ma,sq,h,shuffle,j))
    return rows


def dump(net,ma,sq,h,shuffle,n,history):
    r=BytesIO()
    torch.save(dict(net=net.state_dict(),ma=ma,sq=sq,h=h,shuffle=shuffle,n=n,
                    history=history,sha=fingerprint(net.parameters())),r)
    location=checkpoint(h,shuffle,n)
    location.parent.mkdir(parents=True,exist_ok=True)
    commit_once(location,r.getvalue())
    return len(r.getvalue())


def train(h,shuffle=False,end=10000):
    require(end in STOPS and 0<=h<8,'training selection')
    if trace(shuffle,h).exists():
        return
    history=[]
    start=0
    (net,ma,sq),init=measure(blank,h)
    latest=max((n for n in STOPS if n<=end and checkpoint(h,shuffle,n).exists()),default=-1)
    for n in STOPS:
        if n<latest:
            continue
        if n>end:
            break
        if checkpoint(h,shuffle,n).exists():
            (net,v),fee=measure(restore,h,shuffle,n)
            ma,sq,history=v['ma'],v['sq'],v['history']
            history[-1].update(load=fee,restart_init=init,write=None,
                               storage=checkpoint(h,shuffle,n).stat().st_size)
        else:
            rows,c=measure(segment,net,ma,sq,h,shuffle,start,n)
            record=dict(n=n,sha=fingerprint(net.parameters()),cost=c,rows=rows,
                        episodes=n-start,orders=(n-start)*32,moves=(n-start)*832)
            if n==0:
                record.update(init=init)
            history.append(record)
            size,fee=measure(dump,net,ma,sq,h,shuffle,n,history)
            record.update(storage=size,write=fee)
        start=n
        print(h,shuffle,n,history[-1]['sha'][:12],flush=True)
    if end==10000:
        commit_once(trace(shuffle,h),pack(dict(h=h,shuffle=shuffle,history=history)))


if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        train(i)
        train(i,True)
