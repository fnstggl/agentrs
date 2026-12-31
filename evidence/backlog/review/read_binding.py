"""Independent check of the learned per-type revisions."""
from collections import Counter
import ctypes as ct
import json
from pathlib import Path
import sys
import time
import numpy as np

if __package__:
    from . import read_practice as rp
else:
    import read_practice as rp
check=rp.check
digest=rp.digest
BIND=('live','repeated','exchange')
SEEDS={'live':(100,0),'identity':(100,0),'initial':(0,0),'n100':(1,0),
       'n1000':(10,0),'repeated':(100,1),'exchange':(100,2),'median':None}


def native(path):
    lib=rp.native(path)
    p,i=ct.c_void_p,ct.c_int
    lib.covariates.argtypes=[i,i,i,p,p,p,p,p]
    lib.credits.argtypes=[i,p,p,p,p]
    lib.credits.restype=lib.covariates.restype=None
    return lib


def features(lib,x,y,width,rows):
    a,b=[np.ascontiguousarray(v,dtype=np.int32) for v in (x,y)]
    arcs=rp.ARCS[width]
    check(a.shape==b.shape and a.shape[-1]==12 and a.ndim==3 and len(a[0])<=32 and
          rows.shape==(len(a),len(arcs),33) and rows.flags.c_contiguous
          and rows.dtype==np.float64 and np.all(np.abs(rows[:,:,:14])<=2) and
          np.all((a>=0)&(a<28)) and np.all(abs(b)==1),'features')
    values=np.empty((len(a),len(arcs),13,8),dtype=np.float64)
    lib.covariates(len(a),width,len(a[0]),*[z.ctypes.data for z in (arcs,a,b,rows,values)])
    check(np.isfinite(values).all() and np.all(abs(values[...,:4].sum(-1)-1)<1e-12)
          and not np.any(values[...,0,1:3]),'evidence simplex')
    return values


def matrix(lib,x,y):
    a,b=[np.ascontiguousarray(v,dtype=np.int32) for v in (x,y)]
    check(a.shape==b.shape==(len(x),8,12) and np.all((a>=0)&(a<28)) and
          np.all(abs(b)==1),'later orders')
    out=np.empty((len(a),6,96,13))
    lib.credits(len(a),*[u.ctypes.data for u in (rp.ARCS[2],a,b,out)])
    return out


def inputs(h,j):
    # Rebuild the same RNG stream as in read_practice. Keep subsequent
    # responses unavailable to the fitting routine until forecasts freeze.
    rng=np.random.default_rng([310038,h,j])
    n=[16,32][int(rng.integers(2))]
    kind=rng.integers(3,size=100)
    gains=rng.choice((-2,-1,1,2),size=(100,14))
    gains[:,:2]=[0,2]
    coef=gains*rng.choice((-1,1),size=(100,1))
    arcs=np.stack([rng.integers(3,size=100),2*rng.integers(2,size=100)])
    shape=(100,n,12)
    x=rng.integers(28,size=shape)
    cover=2*(1+rng.random((100,n,13)).argsort(2)[:,:,:12])+rng.integers(2,size=shape)
    x[kind==1]=cover[kind==1]
    x[kind==2]=((np.arange(n)-2)%13*2+3)[None,:,None]
    x[:,:2]=np.array([1,0])[None,:,None]
    x=x.astype(np.int32)
    yield x,rp.rollout(rng,x,coef,arcs)
    x=rng.integers(28,size=(100,8,12)).astype(np.int32)
    yield x,rp.rollout(rng,x,coef,arcs)


def initialize(h):
    out=np.zeros((3,3,10,24))
    out[:,0,:9]=np.random.default_rng([194306,h]).normal(size=(9,24))*.35
    return out


def mean_gain(x):
    return (x[...,3]-x[...,0])*2+(x[...,2]-x[...,1])


def median_gain(x):
    near=abs(mean_gain(x))<1.e-13
    pick=np.argmax(np.cumsum(x[...,:4],axis=-1)>=.5,axis=-1)
    return np.where(near,0.,np.array([-2.,-1.,1.,2.])[pick])


def opposite(x):
    mirror=x.copy()
    mirror[...,:5]=x[...,[3,2,1,0,4]]
    mirror[...,4]*=-1
    return mirror


def infer(w,x):
    other=opposite(x)
    left=np.tanh(x@w[:8]+w[8])
    right=np.tanh(other@w[:8]+w[8])
    delta=np.tanh(np.matmul(left-right,w[-1])/2)
    p=mean_gain(x)/2
    ratio=(p+delta)/(1+p*delta)
    return 2*ratio,(x,other,left,right,ratio)


def objective(w,x,a,y):
    estimate,(normal,reflected,pos,neg,r)=infer(w,x)
    levels=(a@estimate[...,None])[...,0]
    target=float(-np.log1p(y*levels*.1).mean())
    pull=-y/((10+y*levels)*levels.size)
    rgrad=(a.swapaxes(-1,-2)@pull[...,None])[...,0]*(1-r*r)
    result=np.zeros_like(w)
    for feature,slope,g in ((normal,pos,rgrad),(reflected,neg,-rgrad)):
        flat=slope.reshape(-1,24)
        dz=g.reshape(-1,1)*(1-flat*flat)*w[9]
        result[:8]+=feature.reshape(-1,8).T@dz
        result[8]+=dz.sum(0)
        result[9]+=g.ravel()@flat
    return target,result


def apply(state,j,sample):
    w,m,v=state
    total=0.
    for t in range(4):
        k=4*j+t+1
        cost,g=objective(w,*(u[25*t:25*t+25] for u in sample))
        total+=cost
        m[:]=.9*m+.1*g
        v[:]=.999*v+.001*g*g
        w[:]-=.004*(m/(1-.9**k))/(np.sqrt(v/(1-.999**k))+1e-8)
    return total/4


def examples(lib,h,j,stats,w):
    stream=inputs(h,j)
    a,b=next(stream)
    check(digest(a.tobytes()+b.tobytes())==stats['observations'],'prefix feedback')
    rows,_=rp.bank(lib,a,b,2)
    check(digest(rows)==stats['frozen'],'prefix bank')
    z=features(lib,a,b,2,rows)
    predictions=[infer(item,z)[0] for item in w]
    seal=digest(np.stack(predictions))
    u,v=next(stream)
    check(digest(u.tobytes()+v.tobytes())==stats['feedback'],'late feedback')
    f=matrix(lib,u,v)
    y=v.reshape(100,1,96)
    values=[]
    for gains in predictions+[mean_gain(z),median_gain(z)]:
        scores=(f@gains[...,None])[...,0]
        values.append(float(np.log1p(.1*scores*y).mean()))
    return (z,f,y),dict(forecast=seal,input=stats['observations'],feedback=stats['feedback'],
                         new_moves=0,replayed_moves=stats['moves'],observed=values)


def advance(h,j,current,first,state):
    z,f,y=current
    x=np.random.default_rng([615428,h,j]).permutation(100)
    records={}
    for i,s in enumerate([current,first,(z,f[x],y[x])]):
        v=apply(state[i],j,s)
        records[BIND[i]]=dict(loss=v,seal=digest(state[i,0]))
    return records,int((x==np.arange(100)).sum())


def probe(w,z,a,y):
    q=np.random.default_rng(4822001)
    z,a,y=[t[:5] for t in (z,a,y)]
    check(np.max(abs(infer(w,z)[0]+infer(w,opposite(z))[0]))<1.e-13,'odd function')
    def loss(W):
        def hidden(u):
            return np.tanh(np.einsum('...k,kj->...j',u,W[:8])+W[8])
        correction=np.sum((hidden(z)-hidden(opposite(z)))*W[-1],axis=-1)/2
        m=np.einsum('...k,k->...',z[...,:4],np.array([-2.,-1.,1.,2.]))*.5
        g=(m+np.tanh(correction))/(1+m*np.tanh(correction))*2
        return -np.mean(np.log(1+y*np.sum(a*g[...,None,:],axis=-1)/10))
    grad=objective(w,z,a,y)[1]
    err=[]
    for _ in range(4):
        d=q.normal(size=w.shape)
        d/=np.linalg.norm(d)
        v=(loss(w+1.e-5*d)-loss(w-1.e-5*d))/2.e-5
        err.append(float(abs(v-np.sum(d*grad))))
    check(max(err)<1e-8,'numeric gradient')
    return max(err)


def run(root,lib,cache=None):
    practice=rp.archive(root/'practice.json.gz')
    data=rp.archive(root/'retune.json.gz')
    check(len(data)==8 and all(len(group)==100 for group in data),'history')
    snapshots={}
    rates=Counter()
    meters=Counter()
    counts=Counter()
    errors=[]
    seals=[]
    for h,logs in enumerate(data):
        state=initialize(h)
        snapshots[h,0]=state[:,0].copy()
        for j,r in enumerate(logs):
            check(r['block']==j and digest(state)==r['old'],'incoming state')
            u,v=examples(lib,h,j,practice[h]['logs'][j]['stats'],state[:,0])
            check(all(r[k]==t for k,t in v.items()),'chronology and measurements')
            if not j:
                first=u
            if j in (0,99):
                errors.append(probe(state[0,0],*u))
            records,fixed=advance(h,j,u,first,state)
            check(records==r['updates'] and digest(state)==r['new'],'training')
            if cache:
                folder=cache/str(h)
                check(json.loads((folder/f'{j}.json').read_bytes())==r and
                      (folder/f'{j}.state').read_bytes()==state.tobytes(),'checkpoint')
            if j in (0,9,99):
                snapshots[h,j+1]=state[:,0].copy()
            counts.update(blocks=1,systems=600,features=7800,credit_rows=57600,
                          steps=12,exchange_fixed=fixed,replayed_moves=r['replayed_moves'],
                          new_moves=r['new_moves'])
            rp.cost(r['cost'],meters)
            if j>=90:
                for k,q in zip((*BIND,'mean','median'),v['observed'],strict=True):
                    rates[k]+=q/80
        seals.append(digest(state))
    return snapshots,dict(counts=counts,meters=meters,last_1000=rates,final_states=seals,
                          max_derivative_error=max(errors),history=digest(data))


def rational_checks(mat,y,rows,x,stats):
    # Independent conditional recomputation with exact integer likelihood
    # products. Other coefficients stay at their seed values.
    from math import prod
    vals=[-2,-1,1,2]
    empirical=median_gain(x)
    expected=mean_gain(x)
    targets=y.ravel()
    for j,(A,proposal) in enumerate(zip(mat,rows)):
        loads=proposal[1:14].astype(int)
        q=A.astype(np.int64)*targets[:,None]
        base=q@loads
        for i,ref in enumerate(loads):
            active=q[:,i]!=0
            c=q[active,i]
            critical=(10+base[active]-ref*c)[:,None]+c[:,None]*np.array(vals)
            w=list(map(prod,critical.T.tolist()))
            if i==0:
                w[1]=w[2]=0
            s=sum(w)
            error=max(abs(a/s-b) for a,b in zip(w,x[j,i,:4]))
            stats['max_conditional_error']=max(stats['max_conditional_error'],error)
            check(error<=2e-12,'exact likelihood')
            check(abs(x[j,i,4]*2-ref)<1e-14 and
                  abs(x[j,i,5]**2-int(c@c)*.01)<1e-11 and
                  abs(x[j,i,6]*20-int((np.count_nonzero(q[active],axis=1)>1).sum()))<1e-10
                  and x[j,i,7]==int(not i),'supplementary inputs')
            med=int(empirical[j,i])
            lo=sum(m for v,m in zip(vals,w) if v<med)
            hi=sum(m for v,m in zip(vals,w) if v>med)
            h=sum(v*m for v,m in zip(vals,w))
            rounded=(1 if h>=0 else -1)*((2*abs(h)+s)//(2*s))
            approx=expected[j,i]
            stats['mean_round_change']+=int(rounded!=int(np.sign(approx)*np.floor(abs(approx)+.5)))
            stats['nonmedian']+=int(2*max(lo,hi)>s)
            stats['zero_median']+=int(med==0)
            stats['unexposed']+=int(not active.any())
            stats['types']+=1


def decisions(root,lib,snapshots):
    stats=Counter()
    revised=Counter()
    metering=Counter()
    for name in rp.BUYERS:
        bought=rp.archive(root/f'buy-{name}.json.gz')
        original=rp.archive(root/f'learned-{name}.json.gz')
        releases=rp.archive(root/f'rebind-{name}.json.gz')
        for t,a,b in zip(bought,original,releases,strict=True):
            check(all(t[key]==a[key]==b[key] for key in ('g','k','sha')),'record join')
            check(t['sha']==digest([t['x'],t['y']]),'input history')
            check(set(b['arms'])=={m+d for m in SEEDS for d in ('','-cold')},'control arms')
            h=t['g']-963200
            structural=t['k'] in ('Hold','Undo')
            for n,suffix in ((16,''),(32,'-cold')):
                seed=a['arms']['live'+suffix]
                prefix=digest([t['x'][:n],t['y'][:n]])
                check(seed['prefix']==prefix,'previous order')
                x,y=np.array(t['x'][:n]),np.array(t['y'][:n])
                rows,_=rp.bank(lib,[x],[y],3)
                check(rows[0].tolist()==a['banks'][str(n)],'bank')
                cov=features(lib,[x],[y],3,rows)[0]
                fingerprint=digest(cov)
                rational_checks(rp.directions(x,y),y,rows[0],cov,stats)
                chosen=seed['work']['index']
                admitted=not seed['work']['bypass']
                stats['admitted']+=int(admitted)
                stats['prefixes']+=1
                stats['all_single_type']+=int(np.all(x//2==x[:,:1]//2))
                for arm,d in SEEDS.items():
                    lock=b['arms'][arm+suffix]
                    check(lock['prefix']==prefix,'same paid evidence')
                    if d is None:
                        guess=median_gain(cov)
                        prior=None
                    else:
                        timepoint,m=d
                        w=snapshots[h,timepoint][m]
                        prior=digest(w)
                        guess=infer(w,cov)[0]
                        if timepoint==0:
                            check(np.array_equal(guess,mean_gain(cov)),'initial')
                    check(np.isfinite(guess).all() and np.all(abs(guess)<2.0000001),'bounded')
                    quant=(np.sign(guess)*np.floor(abs(guess)+.5)).astype(int)
                    values=np.pad(quant,((0,0),(1,0))).tolist()
                    want=dict(learned=seed['work'],features=fingerprint,weights=values,prior=prior,
                              continuous=digest(guess))
                    check(lock['work']==want,('decision',name,t['g'],t['k'],arm,suffix))
                    rule=seed['spec'].copy()
                    if admitted:
                        rule[1]=values[chosen]
                    check(all(lock[k]==v for k,v in rp.program(rule).items()),'binding bytes')
                    rp.cost(lock['cost'],metering)
                    stats['arms']+=1
                    stats['weights']+=18*13
                    if structural:
                        revised[arm]+=int(lock['raw']!=b['arms']['initial'+suffix]['raw'])
                check(b['arms']['live'+suffix]['raw']==b['arms']['identity'+suffix]['raw'],'identity')
    return dict(totals=stats,structural_changes_vs_initial=revised,cost=metering)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('native')
    p.add_argument('--root',type=Path,default=Path('backlog'))
    p.add_argument('--cache',type=Path)
    options=p.parse_args()
    lib=native(options.native)
    start=time.process_time()
    snap,train=run(options.root,lib,options.cache)
    mid=time.process_time()
    deploy=decisions(options.root,lib,snap)
    print(json.dumps(dict(training=train,selection=deploy),sort_keys=True,separators=(',',':')))
    print('Reconstruction CPU seconds, practice and selection',mid-start,time.process_time()-mid,
          file=sys.stderr)
