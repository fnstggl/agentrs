"""Arithmetic replay of Uniform, Pulse and Feedback on archived readings only."""
import argparse
import gzip
import hashlib
from itertools import combinations,permutations
import json
import math
import os
from pathlib import Path
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np

RULES=('Keep','Invert','Rebind','Window','Motion')
POLICIES=('uniform','pulse','feedback')
FAMILY=[[[0,0],[0,0]]]+[[[1,i],[1,j]] for i,j in combinations(range(1,5),2)]+[
        [[2,i],[3,j]] for i,j in permutations(range(1,5),2)]
REGISTRY=[(g,k) for g in range(611300,611308) for k in RULES]
BILL=dict(resets=32,payloads=512,settings=3072,requests=32,readings=256,moves=576)


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def canonical(entry):
    return json.dumps(entry,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(entry):
    return hashlib.sha256(canonical(entry)).hexdigest()


def read(base,label):
    raw=gzip.decompress((base/(label+'.json.gz')).read_bytes())
    data=json.loads(raw)
    check(canonical(data)==raw and [(d['g'],d['k']) for d in data]==REGISTRY,'cells')
    return data


def matrices(words,modes):
    frames=np.asarray(words)
    alphabet=2*(((frames[...,None]-1)>>np.arange(12))&1)-1
    alphabet[frames==0]=0
    x=alphabet.astype('f8')
    cache={}
    for pair in modes:
        for op,d in pair:
            if (op,d) in cache:
                continue
            prior=np.zeros_like(x)
            if d:
                prior[:,d:]=x[:,:-d]
            q=x-prior if op==2 else x+prior if op==3 else x
            cache[op,d]=(q,prior if op==1 else np.zeros_like(prior))
    z=np.stack([cache[tuple(k)] for pair in modes for k in pair])
    return tuple(np.ascontiguousarray(u.reshape(len(modes),2,-1,12)) for u in (z[:,0],z[:,1]))


def forward(inputs,w,grad=False):
    x,z=inputs
    a=(x@w[...,None])
    b=(z@w[...,None])
    f=(a*a+b*b)[...,0]
    y=f[:,0]+f[:,1]
    if grad:
        d=(a*x+b*z)*2
        j=np.ascontiguousarray(d.transpose(0,2,1,3).reshape(len(y),-1,24))
        return y,j
    return y


def initialize(ab,target,n):
    moment=np.zeros((len(FAMILY),2,12,12))
    scale=(target-target.mean())/len(target)
    for mat in ab:
        moment+=mat.swapaxes(-2,-1)@(mat*scale[:,None])
    vectors=np.linalg.eigh(moment)[1]
    high=vectors[...,11].copy()
    cosine=np.sum(high[:,0]*high[:,1],axis=1)
    for j in np.where(abs(cosine)>.8)[0]:
        high[j,1]=vectors[j,1,:,10]
    stream=np.random.default_rng(3492+n)
    noise=stream.normal(scale=4.5,size=(2,*high.shape))
    return np.concatenate([high*16,noise[0],noise[1]])


def center(v):
    return v-v.mean(1,keepdims=True)


def estimate(x,y):
    n=len(x)
    display=np.asarray(y,dtype='f8').ravel()
    sign=-1 if display.sum()<0 else 1
    target=sign*display
    basis=matrices(x,FAMILY)
    w=initialize(basis,target,n)
    basis=tuple(np.concatenate([a]*3) for a in basis)
    damping=np.full(len(w),.06)
    path=[]
    for _ in range(13):
        pred,jac=forward(basis,w,True)
        err=center(pred-target)
        jac=center(jac)
        transpose=jac.swapaxes(1,2)
        normal=transpose@jac
        cross=transpose@err[...,None]
        jitter=10+damping*normal.diagonal(axis1=1,axis2=2).sum(-1)/24
        normal+=np.eye(24)*jitter[:,None,None]
        move=np.linalg.solve(normal,cross).reshape(w.shape)
        candidate=np.minimum(10,np.maximum(-10,w-move))
        new=center(forward(basis,candidate)-target)
        before=np.sum(err*err,axis=1)
        after=np.sum(new*new,axis=1)
        take=before>after
        w[take]=candidate[take]
        damping[take]=np.maximum(.0001,.4*damping[take])
        damping[~take]=np.minimum(10,5*damping[~take])
        path.append([int(take.sum()),float(np.minimum(before,after).min())])
    f=forward(basis,w)
    bias=np.mean(target-f,axis=1)
    delta=f+bias[:,None]-target
    loss=(delta*delta).sum(1)
    choice=sorted(range(len(loss)),key=loss.__getitem__)[:8]
    best=[FAMILY[j%len(FAMILY)] for j in choice]
    return dict(n=n,layouts=best,w=w[choice].tolist(),bias=bias[choice].tolist(),
                sign=sign,offers=[],path=path,loss=loss.tolist())


def query(block,menu):
    w=np.array(block['w'])
    f=forward(matrices(menu,block['layouts']),w)
    predictions=block['sign']*(f.reshape(8,96,8)+np.array(block['bias'])[:,None,None])
    deviations=predictions-predictions.mean(0)
    dispersion=(deviations*deviations).mean(0).sum(1)
    ranking=sorted(range(96),key=lambda k:-dispersion[k])
    i,j=ranking[:2]
    block['offers'].append(dict(i=i,best=float(dispersion[i]),second=float(dispersion[j]),
                                forecast=predictions[:,i].tolist()))
    return menu[i].tolist()


def price(v):
    check(set(v)=={'cpu','wall','kib'} and all(math.isfinite(z) and z>=0 for z in v.values())
          and v['kib']>0,'timer')
    return v['cpu']<=5 and v['kib']<=524288


def chronology(policy,x,y,seals):
    check(len(x)==len(y)==len(seals)==32 and policy in POLICIES,'length')
    random=np.random.default_rng(10535)
    logs=[]
    for j,w in enumerate(x):
        if j<2:
            choice=[0]*7+[4096*j]
        elif policy=='pulse':
            choice=[int(random.integers(4096))+1]+[0]*7
        elif policy=='uniform' or j<8:
            choice=(random.integers(4096,size=8)+1).tolist()
        else:
            if j in (8,12,16,24):
                logs.append(estimate(x[:j],y[:j]))
            menu=random.integers(4096,size=(96,8))+1
            menu[48:,1::2]=4097-menu[48:,::2]
            choice=query(logs[-1],menu)
        check(w==choice and type(w) is list and all(type(k) is int for k in w),
              (policy,j,'decision'))
        check(seals[j]==sha([x[:j+1],y[:j]]),(policy,j,'chronology'))
        check(len(y[j])==8 and np.isfinite(y[j]).all(),'reading')
    return logs


def report(base):
    ans={}
    initial={}
    common={}
    for policy in POLICIES:
        tapes=read(base,'buy-'+policy)
        replays=read(base,'play-'+policy)
        mins=[]
        nsteps=accepted=candidates=ties=0
        for key,r,p in zip(REGISTRY,tapes,replays):
            x,y=r['x'],r['y']
            check(r['sha']==sha([x,y])==p['sha'] and r['bill']==BILL,'purchase')
            check(r['ok']==price(r['cost']) and p['actions']==0,'resources')
            price(p['cost'])
            logs=chronology(policy,x,y,r['seals'])
            check(canonical(logs)==canonical(r['log']),(policy,key,'estimator or offers'))
            body={k:r[k] for k in ('x','y','sha','seals','log')}
            check(p['seal']==sha(body),'archived path')
            if policy=='uniform':
                initial[key]=(x[:8],y[:8])
            else:
                j=8 if policy=='feedback' else 2
                left,right=initial[key]
                check((x[:j],y[:j])==(left[:j],right[:j]),'common orders')
            if key[1] in ('Window','Motion'):
                if key[1]=='Window':
                    common[key[0]]=(x[:2],y[:2])
                else:
                    check(common[key[0]]==(x[:2],y[:2]),'opening twins')
            for block in logs:
                nsteps+=len(block['loss'])*len(block['path'])
                accepted+=sum(row[0] for row in block['path'])
                for offer in block['offers']:
                    delta=offer['best']-offer['second']
                    ties+=int(delta==0)
                    candidates+=96
                    mins.append(delta)
        ans[policy]=dict(installs=len(tapes),orders=32*len(tapes),replay_moves=0,
            total={k:n*len(tapes) for k,n in BILL.items()},gauss_newton=nsteps,
            accepted=accepted,menus=len(mins),candidates=candidates,top_ties=ties,
            smallest_gap=min(mins,default=None),seal=sha([r['seal'] for r in replays]),
            cpu=math.fsum(r['cost']['cpu'] for r in tapes),replay_cpu=math.fsum(r['cost']['cpu'] for r in replays),
            max_cpu=max(r['cost']['cpu'] for r in tapes),max_kib=max(r['cost']['kib'] for r in tapes),
            missed=sum(not r['ok'] for r in tapes))
    return ans


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--base',default=Path('intensity'),type=Path)
    print(canonical(report(arg.parse_args().base)).decode())
