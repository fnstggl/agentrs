"""Independent bounded chain replay, nomination, and calibrated synthetic votes."""
from collections import Counter
import argparse
from functools import lru_cache
import json
import ctypes as ct
import os
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import HERE,archive,clean,require,sha,validate
else:
    from read_world import HERE,archive,clean,require,sha,validate


@lru_cache(None)
def lib():
    z=ct.CDLL(os.environ['PAGES_READ_LIB'])
    z.check_search.argtypes=[ct.c_int]*5+[ct.c_void_p]*5
    z.check_search.restype=None
    return z


def unpack(row):
    m,b=map(int,row[:2])
    groups=[np.flatnonzero(row[2:]==j).tolist() for j in range(4)]if m>=2 else []
    s=[m,b,groups]
    validate(s)
    return s


def outputs(bank,x):
    u=np.asarray(x,dtype='i8')
    n=len(bank)
    labels=bank[:,2:]
    height=(u.T%8)+1
    styles=u.T//8
    marker=(bank[:,0]==1)[:,None]
    header=(bank[:,0]==3)[:,None]
    room=np.full((n,len(u)),12)
    remembered=np.zeros_like(room)
    values=[]
    for keys,h in zip(styles,height,strict=True):
        cls=labels[:,keys]
        charge=((cls!=remembered)|(marker&(keys==bank[:,1:2])))&(room<12)
        remain=room-h-4*charge
        event=remain<0
        remembered=np.where(header&~event&(room<12),remembered,cls)
        room=np.where(event,12-h,remain)
        values.append(event)
    return np.stack(values,axis=2).astype('u1')


def simple(x,y):
    bank=np.zeros((28,30),'u1')
    bank[:,1]=np.arange(28)
    bank[1:,0]=1
    miss=(outputs(bank,x)!=y).sum((1,2))
    loss=np.minimum(miss,np.size(y)-miss)
    best=min(range(28),key=lambda i:(int(loss[i])-2*(i==0),i))
    return bank,loss,best


def rebuild(x,y,chains,steps,policy,seed,force):
    require(0<chains<=256 and 0<steps<=100000 and policy in (0,1,2))
    a,b=np.ascontiguousarray(x,'u1'),np.ascontiguousarray(y,'u1')
    require(1<=len(x)<=32 and a.shape==b.shape==(len(x),6)and a.max()<224 and b.max()<2)
    bank,loss,best=simple(x,y)
    stop=not force and 100*int(loss[best])<12*b.size
    rates=np.zeros(5,'u8')
    if not stop:
        ids=np.empty((2*chains,28),'u1')
        errors=np.empty(2*chains,'i4')
        lib().check_search(len(x),chains,steps,policy,seed,
            *(q.ctypes.data for q in (a,b,ids,errors,rates)))
        rows=np.zeros((len(ids),30),'u1')
        rows[:,0]=np.repeat([2,3],chains)
        for i,row in enumerate(ids.tolist()):
            names={}
            rows[i,2:]=[names.setdefault(k,len(names))for k in row]
            require(len(names)==4 and all(row.count(k)==7 for k in names))
        bank=np.vstack((bank,rows))
        loss=np.r_[loss,errors]
    raw=outputs(bank,x)
    err=(raw!=b).sum((1,2))
    require(np.array_equal(loss,np.minimum(err,b.size-err)))
    flip=2*err>b.size
    log=dict(chains=chains,steps=steps,kind=policy,seed=seed,force=force,stop=stop,
        simple=best,rates=rates.tolist(),ticks=int(b.size*(len(bank)+int(rates[0]))),
        proposals=sha(bank.tobytes()),errors=loss.tolist())
    return bank,loss,flip,log


def adjusted(loss):
    a=loss.copy()
    a[:28]-=7
    a[0]-=2
    return a


def collapse(bank,loss,flip,temp):
    cost=adjusted(loss)
    seen={}
    for j,row in enumerate(bank):
        seen.setdefault(row.tobytes(),j)
    chosen=sorted(seen.values(),key=lambda i:(cost[i],bank[i].tobytes()))
    w=np.exp((cost[chosen[0]]-cost[chosen])/temp)
    return chosen,flip[chosen],w/w.sum()


def synthetic():
    rng=np.random.default_rng(33084)
    x=rng.integers(224,size=(64,12))
    choose=rng.random((32,12))>=.60
    ix=np.maximum.accumulate(choose*np.arange(12),axis=1)
    x[:32]=np.take_along_axis(x[:32]//8,ix,axis=1)*8+x[:32]%8
    return x


def replay(x,y,kind):
    settings={'library':(1,32768,2,33085,True),'random':(1,65536,2,33086+len(x),True),
              'consensus':(48,1536,0,33082,False),'whole':(80,3072,1,33083,False)}
    bank,loss,flip,work=rebuild(x,y,*settings[kind])
    if kind in ('library','random'):
        return unpack(bank[int(adjusted(loss).argmin())]),work
    keep,pol,p=collapse(bank,loss,flip,.8)
    values=outputs(bank[keep],synthetic())[:,:,1:].reshape(len(keep),-1)^pol[:,None]
    signs=values*2.-1.
    utility=signs@(p@signs)
    # Direct expected match count rather than the signed inner product.
    positive=p@values
    alternate=np.where(values!=0,positive,1-positive).sum(1)
    require(np.max(abs(2*alternate-704-utility))<1.e-9)
    selected=keep[int(utility.argmax())]
    work.update(minimum=unpack(bank[int(loss.argmin())]),winner=selected,
                subset=keep,flip=pol.tolist(),forecast=sha(values.tobytes()),
                utility=sha(utility.tobytes()),ticks=work['ticks']+len(keep)*(np.size(y)+768))
    return unpack(bank[selected]),work


def check(root,buyer,all_fixed=False):
    stats=Counter()
    refs=[]
    for t,r in zip(archive(root,'buy-'+buyer),archive(root,'base-'+buyer),strict=True):
        require(t['sha']==r['sha'])
        for end,n in [('',16),('-cold',32)]:
            x,y=t['x'][:n],t['y'][:n]
            table,loss,first=simple(x,y)
            for label,i in [('simple',first),('old',0)]:
                arm=r['arms'][label+end]
                require(arm['s']==unpack(table[i])and arm['work']==dict(loss=loss.tolist(),ticks=28*6*n))
                stats['simple']+=1
            for label in ('consensus','whole','library','random'):
                arm=r['arms'][label+end]
                w=arm['work']
                if label in ('library','random') and not all_fixed and t['g']%8:
                    ee=int(np.sum(clean(arm['s'],x)!=y))
                    require(min(ee,6*n-ee)==w['errors'][int(adjusted(np.asarray(w['errors'])).argmin())])
                    require(w['errors'][:28]==loss.tolist()and w['simple']==first)
                    require(w['rates'][0]==2*w['steps']and w['ticks']==6*n*(30+w['rates'][0]))
                    stats['static_paid_only']+=1
                    continue
                spec,work=replay(x,y,label)
                require(spec==arm['s'] and work==w,label+' replay')
                if label in ('consensus','whole'):
                    peer=r['arms'][('minimum' if label=='consensus'else 'whole-minimum')+end]
                    require(peer['s']==w['minimum'] and peer['work']==w)
                stats[label]+=1
                stats['stops']+=int(w['stop'])
                stats['trials']+=w['rates'][0]
                stats['endpoints']+=len(w['errors'])
                refs.append([t['sha'],label,n,sha(w)])
    return dict(stats=stats,sha=sha(refs))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--all-fixed',action='store_true')
    p.add_argument('buyers',nargs='+')
    args=p.parse_args()
    print(json.dumps({b:check(args.root,b,args.all_fixed)for b in args.buyers},sort_keys=True,indent=2))
