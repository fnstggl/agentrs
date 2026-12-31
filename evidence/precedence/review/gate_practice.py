"""Practice-only width-five gating audit with local regression reconstruction."""
import argparse
from pathlib import Path
from collections import Counter
import gzip
import json
import numpy as np
if __package__:
    from . import gate_math as g, precedence_practice as p
else:
    import gate_math as g, precedence_practice as p
m=g.m
check=m.check


def reports(index,offset):
    t=10000+index
    spec,permitted,sign=p.devices(t,offset)
    schedule=p.schedule(t,offset)[0]
    fresh=m.rng([89234,index,offset]).integers(20,size=(50,32,18))
    data=[]
    for phase,actions in enumerate((schedule,fresh)):
        clean=p.prefix(actions,spec,permitted)
        noise=m.rng([547212,t,offset,phase]).random(actions.shape)<.1
        answer=clean^noise^sign.astype('u1')[:,None,None]
        data.extend([actions,answer])
    return (*data,sign)


def all_variants(specs,x):
    """Mask grid across all devices in the block."""
    B,N,L=x.shape
    masks=np.arange(32,dtype='u1')[None,:,None]
    policies=np.array([s[0] for s in specs])[:,None,None]
    tokens=np.array([s[1] for s in specs])
    keep=policies==2
    check(((policies==2)|(policies==3)).all() and
          np.all(np.sort(tokens)==np.arange(20)),'candidate')
    arcs=p.ARCS[tokens[np.arange(B)[:,None,None],x]]
    state=np.broadcast_to(m.BITS[:5],(B,32,N,5)).copy()
    result=np.empty((B,32,N,L),dtype='u1')
    i=np.arange(B)[:,None,None]
    j=np.arange(32)[None,:,None]
    k=np.arange(N)[None,None,:]
    for tick in range(L):
        a,b=arcs[:,:,tick].transpose(2,0,1)[:, :,None,:]
        left=m.BITS[a]
        right=m.BITS[b]
        hit=state[i,j,k,b]&left!=0
        result[:,:,:,tick]=hit
        release=hit&~keep
        state&=~(release*left)[...,None]
        state|=m.BITS[:5]
        source=(state&left[...,None]!=0)&((left&masks)!=0)[...,None]
        source[i,j,k,a]=True
        source[keep&hit]=False
        add=np.where(right&masks,state[i,j,k,b],right)
        state|=source*add[...,None]
    return result


def lesson(log,stats):
    h,offset=log['h'],log['start']
    x,y,u,v,actual_sign=reports(h,offset)
    check(log['n']==x.shape[1] and log['support']==p.signature(x,y) and
          log['actions']==p.signature(u) and log['answers']==p.signature(v),'practice data')
    check(log['trials']==50*4*512,'proposal budget')
    specs,errors=zip(*log['offers'],strict=True)
    sign=(y[:,:2].sum((1,2))>18).astype('u1')
    all_rows=all_variants(specs,np.concatenate([x,u],axis=1))
    paid=all_rows[:,:,:x.shape[1]]
    direct=((paid[:,-1]^sign[:,None,None])!=y).sum((1,2))
    check(direct.tolist()==list(errors),'candidate loss')
    design=np.stack([g.design(spec,bank,observed)[0]
                     for spec,bank,observed in zip(specs,paid,y,strict=True)])
    check(p.signature(design)==log['features'],('features',h,offset))
    forecast=all_rows[:,:,x.shape[1]:]^sign[:,None,None,None]
    check(m.sha(forecast.tobytes())==log['forecasts'],'pre-reply predictions')
    mistake=np.count_nonzero(forecast!=v[:,None],axis=(2,3))/(32*18)
    gain=mistake[:,[0]]-mistake
    check(p.signature(gain)==log['credit'],'credit')
    for k in ('charge','fee'):
        m.eligible(log[k])
        stats[k+'_cpu']+=log[k]['cpu']
    stats.update(devices=len(x),trials=log['trials'],subsets=len(x)*32,
                 replies=x.size+u.size,orders=len(x)*(x.shape[1]+32),sign_errors=int((sign!=actual_sign).sum()))
    return design,gain


def fit(matrix,target):
    x=matrix.reshape(-1,99)
    # Rotate devices within each batch. Mask indexes and the block number stay fixed.
    targets=np.stack([target,target[:,np.r_[49,0:49],:]],axis=3).reshape(-1,2)
    lhs=x.T@x+np.eye(99)*.05
    rhs=x.T@targets
    weight=np.linalg.solve(lhs,rhs)
    # Independent triangular solution of the positive-definite system.
    lower=np.linalg.cholesky(lhs)
    compare=np.linalg.solve(lower.T,np.linalg.solve(lower,rhs))
    error=float(np.max(np.abs(weight-compare)))
    check(error<1.e-8 and np.max(np.abs(lhs@weight-rhs))<1.e-7,'conditioning')
    return weight,error


def run(root):
    archive=gzip.decompress((root/'gate-practice.json.gz').read_bytes())
    trained=json.loads(archive)
    check(archive==m.canonical(trained) and [z['h'] for z in trained]==list(range(8)),'roster')
    result=[]
    bank=[]
    for h,record in enumerate(trained):
        counters=Counter()
        blocks=[]
        versions={}
        check(record['ridge']==.05 and len(record['logs'])==20,'setup')
        for j,log in enumerate(record['logs']):
            check(log['h']==h and log['start']==50*j,'offset')
            blocks.append(lesson(log,counters))
            if len(blocks) in (2,20):
                x,t=zip(*blocks,strict=True)
                weight,err=fit(np.stack(x),np.stack(t))
                n=str(50*len(blocks))
                snap=record['snapshots'][n]
                m.eligible(snap['cost'])
                check(p.signature(weight)==snap['weights'],'regression weights')
                versions[n]=dict(error=err,matched=True)
        bank.append(weight)
        counters['moves']=counters['orders']*20
        check(counters['moves']==record['moves'],'practice billing')
        result.append(dict(h=h,checks=counters,snapshots=versions))
    return result,bank


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(m.canonical(run(parser.parse_args().root)[0]).decode())
