"""Test retained search scores and replay both finite candidate controls."""
from collections import Counter
from functools import lru_cache
from itertools import product
from math import isfinite
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import check_locked as locked
else:
    import check_locked as locked

v=locked.v
check=v.check
KINDS=('Queue','Flexible')
OPTIONS=('single','random','tempered','center')


@lru_cache(None)
def draws(seed):
    # 32-bit MT raw samples, bounded multiply-and-reject reduction.
    q=np.random.RandomState(seed).randint(2**32,size=66000,dtype=np.uint64)*129
    accepted=q[(q%(1<<32))>=2**32%129]>>32
    return accepted[:65536].astype(np.int16).reshape(4096,2,8)-64


def bitset(x,kind,weights):
    # Evaluate all dense random candidates in parallel along the row
    # dimension. No proposal state persists between observation caps.
    signs=np.asarray([[1 if z>>j&1 else -1 for z in range(256)] for j in range(8)],np.int16)
    table=weights@signs
    req,slot=(np.asarray([r[j]+[0]*(6-len(r[j])) for r in x]) for j in range(2))
    lengths=np.asarray([[len(a),len(b)] for a,b in x])
    p=np.arange(6)
    values=table[:,1,:][:,slot]
    masks=np.zeros(values.shape,np.int16)
    for i in range(6):
        legal=(values>=table[:,0,:][:,req[:,i],None])&(lengths[:,0,None]>i)
        masks|=legal.astype(np.int16)<<i
    masks*=p<lengths[:,1,None]
    a=np.zeros((len(weights),len(x)),np.int16)
    if kind=='Queue':
        for m in masks.transpose(2,0,1):
            a+=(m>>a)&1
        return a
    for m in masks.transpose(2,0,1):
        z=m|a
        a=z&~(z-(2*a+1))
    return np.array([i.bit_count() for i in range(64)],np.int16)[a]


def score(y,candidates):
    # Full residual and shrinkage costs, no profiled closed-form shortcut.
    z=np.array(y)*(1 if y[0]>=0 else -1)
    m=np.asarray(candidates,dtype=float)
    check(m.shape[1]==len(y),'score width')
    z0=z-8
    x=m
    mean=(z0.sum()-2.5*x.sum(1))/(len(y)+.0243)
    u=x.sum(1)
    est=(x@(z0)-2.5*(x*x).sum(1)-mean*u)/((x*x).sum(1)+.3888-u*u/(len(y)+.0243))
    offset=mean-u*est/(len(y)+.0243)
    residual=z0-offset[:,None]-(2.5+est[:,None])*x
    loss=(residual**2).sum(1)+.0243*offset**2+.3888*est**2
    return loss+8*(np.maximum(abs(offset)-2,0)**2+np.maximum(abs(est)-.5,0)**2)


def work(x):
    check(len(x)==8 and all(type(j) is int and j>=0 for j in x),'work')
    paid,move,same,accept,reject,epoch,rounds,dup=x
    check(paid==4097+move-same and same+accept+reject==move,'mutation accounting')
    check(1<=epoch<=40 and epoch<=rounds<=22*epoch and
          (rounds-epoch)%21==0 and (rounds-epoch)//21 in (epoch-1,epoch),'steps')
    check(move in [384*(12*e+20*(epoch-e)) for e in range(epoch)] and
          dup<=383*epoch,'population')
    return dict(paid=paid,moves=move,same=same,accept=accept,reject=reject,epoch=epoch,
                ess=rounds,duplicate=dup,post_resample=384*epoch)


def audit(folder,buyer):
    fixed=np.eye(8,dtype=np.int16)[np.asarray([(0,0),*product(range(1,8),repeat=2)])].tolist()
    size=Counter()
    largest=0.
    def close(a,b):
        nonlocal largest
        largest=max(largest,float(abs(a-b)))
        check(abs(a-b)<1e-7,'loss')
    prev=None
    for t,f in zip(v.archive(folder,'tapes',buyer),v.archive(folder,'search',buyer),strict=True):
        x,r=v.evidence(t,buyer)
        if x!=prev:
            table=np.asarray([v.count('Aligned',a,x) for a in fixed])
            dense=[bitset(x,k,draws(411067+i)) for i,k in enumerate(KINDS)]
            prev=x
        for n in (16,32):
            y=r[:n]
            row=f['caps'][str(n)]
            m,b=row['models'],row['bill']
            check(row['sha']==v.sha([x[:n],y]) and b['static']==50 and set(b['trials'])==set(KINDS),
                  'fit data')
            size.update(fits=1,static=50)
            pairs=score(y,table[:,:n])
            j=fixed.index(m['static']['v'])
            check(j!=0 and m['static']['kind']=='Binding' and m['base']['v']==fixed[0] and
                  m['base']['kind']==('Aligned' if y[0]>=0 else 'Reverse'),'static')
            close(pairs[0],m['base']['loss'])
            close(pairs[j],m['static']['loss'])
            close(pairs[j],min(pairs[1:]))
            scores=b['trials']
            for i,k in enumerate(KINDS):
                trial=scores[k]
                size.update(work(trial['work']))
                pool=draws(411067+i)
                check(trial['seed']==411067+i and isfinite(trial['evidence']),'seed')
                w=trial['weights']
                check(len(w)==4 and all(locked.valid(k,rule) for rule in w),'weights')
                values=np.array([v.count(k,rule,x[:n]) for rule in w])
                losses=score(y,values)
                for a,z in zip(losses,trial['losses'],strict=True):
                    close(a,z)
                check(losses[2]<=losses[1]+1e-7 and losses[1]<=losses[0]+1e-7,'retention')
                positions=np.flatnonzero(np.all(pool==w[1],axis=(1,2)))
                check(w[0]==pool[0].tolist() and len(positions)>0,'random membership')
                check(np.array_equal(values[:2],dense[i][[0,positions[0]],:n]),'random traces')
                random=score(y,dense[i][:,:n])
                close(min(random),losses[1])
                size.update(retained=4,random=4096,ties=int(np.sum(abs(random-random.min())<1e-8)>1))
            for j,name in enumerate(OPTIONS):
                if name=='single':
                    k='Flexible'
                elif name=='center':
                    k=max(KINDS,key=lambda k:scores[k]['evidence'])
                else:
                    k=min(KINDS,key=lambda k:scores[k]['losses'][j])
                check([m[name]['kind'],m[name]['v'],m[name]['loss']]==
                      [k,scores[k]['weights'][j],scores[k]['losses'][j]],'winner')
            tau={16:1.5,32:2.5}[n]
            protected='base' if m['base']['loss']<=tau else ('static' if m['static']['loss']<=tau
                       or m['static']['loss']<m['tempered']['loss'] else 'center')
            check(b['choice']==protected and m['protected']==m[protected],'fallback')
            size['protected_'+protected]+=1
    return dict(max_error=largest,bill=size)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('allot')
    buyers=sys.argv[2:] or ('blind','blocks','challenge')
    print(v.canonical({b:audit(folder,b) for b in buyers}).decode())
