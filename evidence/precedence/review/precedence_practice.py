"""Practice audit from public generation and receipt hashes. No solver or hidden labels in fitting."""
from collections import Counter
from functools import lru_cache
from itertools import permutations
from math import comb
from pathlib import Path
import argparse
import gzip
import json
import numpy as np
if __package__:
    from . import precedence_math as m
else:
    import precedence_math as m

ARCS=np.array(list(permutations(range(5),2)))
MODES=('true','shift','repeat','blind')
SIGNALS=((0,0,2),(0,0,3),(1,0,0),(1,1,0))
check=m.check


def signature(*arrays):
    return m.sha(b''.join(np.asarray(a,dtype='<f8').tobytes('C') for a in arrays))


def schedule(g,s):
    r=m.rng([910043,g,s])
    n=16+16*int(s%100!=0)
    x=r.integers(20,size=(50,n,18))
    x[:,0]=0
    x[:,1]=1
    for row in x[1::4,2:]:
        order=r.random((n-2,20)).argsort(1)
        row[:]=order[:,list(range(14))+list(range(10,14))]
    x[2::4,2:,2::3]=x[2::4,2:,::3]
    x[3::4,2:,9:]=x[3::4,2:,:9]
    r=m.rng([646624,g,s])
    left=r.integers(20,size=(50,20))
    right=(left+r.integers(1,20,size=left.shape))%20
    keys=np.stack([left,right],axis=-1)
    rest=np.where((np.arange(20)!=left[...,None])&(np.arange(20)!=right[...,None]),
                  np.arange(20),20)
    offer=np.empty((50,20,23,3),dtype=int)
    offer[:,:,:,:2]=keys[:,:,None]
    offer[:,:,:5,2]=left[...,None]
    offer[:,:,5:,2]=np.sort(rest,axis=2)[:,:,:18]
    return x,keys,offer


def devices(g,s):
    r=m.rng([471490,g,s])
    labels=r.random((50,20)).argsort(1)
    permit=r.integers(1,31,50)
    h=r.integers(2,size=50)
    return labels,permit,h


def prefix(x,labels,permit):
    devices,n,t=x.shape
    pos=np.arange(devices*n)
    bits=np.array([1,2,4,8,16],dtype='u1')
    successor=np.broadcast_to(bits,(devices*n,5)).copy()
    repair=np.repeat(permit,n)
    events=labels[np.arange(devices)[:,None,None],x].reshape(-1,t)
    out=np.empty_like(events,dtype='u1')
    for j,tokens in enumerate(events.T):
        a,b=ARCS[tokens].T
        incoming=bits[a]
        conflict=(successor[pos,b]&incoming)!=0
        out[:,j]=conflict
        remove=conflict&((repair&incoming)!=0)
        successor&=~(incoming*remove)[:,None]
        successor|=bits
        new=(successor&incoming[:,None])!=0
        new[conflict&~remove]=False
        successor|=new*successor[pos,b,None]
    return out.reshape(x.shape)


def short(offer,labels,permit):
    # Infer the two-edge shape analytically. Only the last token varies within a pair.
    device=np.arange(len(labels))[:,None]
    u,v=ARCS[labels[device,offer[:,:,0,0]]].transpose(2,0,1)
    w,z=ARCS[labels[device,offer[:,:,0,1]]].transpose(2,0,1)
    opposite=(u==z)&(v==w)
    direct=opposite&(((permit[:,None]>>w)&1)!=0)
    ans=np.zeros(offer.shape,dtype='u1')
    ans[:,:,:,1]=opposite[...,None]
    ans[:,:,:5,2]=direct[...,None]
    a,b=ARCS[labels[device[...,None],offer[:,:,5:,2]]].transpose(3,0,1,2)
    def reverse(i,j):
        return (i[...,None]==b)&(j[...,None]==a)
    implied=reverse(u,v)|reverse(w,z)
    implied|=((v==w)[...,None]&reverse(u,z))|((z==u)[...,None]&reverse(w,v))
    ans[:,:,5:,2]=implied&~opposite[...,None]
    kind=np.where(opposite,2+direct,((v==w)|(z==u)).astype(int))
    check(np.array_equal(ans[:,:,5:,2].sum(2),np.array(SIGNALS)[kind,2]),'shape')
    return ans,kind


def batch(g,s):
    x,keys,offer=schedule(g,s)
    p,permit,h=devices(g,s)
    clean=prefix(x,p,permit)
    probes,kind=short(offer,p,permit)
    reports=[]
    for phase,data in enumerate((clean,probes)):
        errors=m.rng([547212,g,s,phase]).random(data.shape)<.1
        obs=data^errors^h.reshape((50,)+(1,)*(data.ndim-1)).astype('u1')
        reports.append(obs)
    return x,reports[0],keys,offer,reports[1],h,kind


@lru_cache(maxsize=8)
def count_table(n,k):
    # Public floating convention for byte identity against exact polynomial coefficients.
    direct=[comb(k,i)*.9**i*.1**(k-i) for i in range(k+1)]
    swapped=[comb(n-k,i)*.1**i*.9**(n-k-i) for i in range(n-k+1)]
    fp=np.convolve(direct,swapped)
    exact=[1]
    for i in range(n):
        a,b=(1,9) if i<k else (9,1)
        exact=[a*u+b*v for u,v in zip(exact+[0],[0]+exact)]
    check(sum(exact)==10**n and np.allclose(fp,[i/10**n for i in exact],rtol=3e-15,atol=0.),
          'count law')
    return fp


def likelihood(y,reports):
    inferred=(y[:,:2].sum((1,2))>18).astype('u1')
    v=reports^inferred[:,None,None,None]
    second=v[:,:,:,1].sum(2)
    back=v[:,:,:5,2].sum(2)
    unseen=v[:,:,5:,2].sum(2)
    w=np.stack([count_table(23,23*o)[second] * count_table(5,5*r)[back] *
                count_table(18,k)[unseen] for o,r,k in SIGNALS],axis=-1)
    check((w>0).all() and np.isfinite(w).all(),'mass')
    return w,inferred


def features(x,y,pairs):
    """Collect only the selected keys' occurrence lists, then count prior partners."""
    B,N,L=x.shape
    Q=pairs.shape[1]
    z=x[:,2:]
    labels=y[:,2:]^(y[:,:2].sum((1,2))>L)[:,None,None]
    ids=np.arange(L)
    tokens=z[...,None]
    earlier=ids<ids[:,None]
    repeats=((tokens==z[:,:,None])&earlier).any(3)
    def direction(a,b):
        d,q,i,j=np.nonzero(z[:,None]==a[:,:,None,None])
        base=Q*d+q
        hit=labels[d,i,j].astype(int)
        def hist(num,owner,code):
            return np.bincount(num*owner+code,minlength=B*Q*num).reshape(B,Q,num)
        single=hist(8,base,2*((4*j)//L)+hit)
        copied=repeats[d,i,j]
        extras=hist(2,base[copied],hit[copied])
        # Each occurrence j belongs to the second selected key. The older key is b.
        word=z[d,i]
        first=(word==b[d,q,None])&earlier[j]
        event,u=np.nonzero(first)
        v=j[event]
        bins=np.searchsorted([1,3,7],v-u)
        both=2*labels[d[event],i[event],u]+hit[event]
        together=hist(16,base[event],4*bins+both)
        early=u<3
        lead=hist(4,base[event[early]],both[early])
        last=np.where((word==a[d,q,None])&earlier[j],ids,-1).max(1)
        other=np.where(first,ids,-1).max(1)
        sel=(last>=0)&(last<other)
        seq=labels[d[sel],i[sel]]
        k=np.arange(len(seq))
        echo=hist(8,base[sel],4*seq[k,last[sel]]+2*seq[k,other[sel]]+hit[sel])
        return np.concatenate((single,extras),axis=2),np.concatenate((together,lead),axis=2),echo
    a,b=pairs.transpose(2,0,1)
    ua,ba,ea=direction(a,b)
    ub,ab,eb=direction(b,a)
    for context in (ab,ba,ea,eb):
        context[a==b]=0
    fields=(ua,ab,ea,ub,ba,eb)
    rep=repeats.sum((1,2))
    def matrix(blind):
        cells=[]
        for values,bins in zip(fields,(2,4,8,2,4,8)):
            if blind:
                replacement=np.zeros_like(values)
                replacement[:,:,::bins]=values.reshape(B,Q,-1,bins).sum(-1)
                values=replacement
            cells.append(np.sqrt(values)*(.5 if bins==2 else 1.))
        tail=np.zeros((B,Q,4))
        tail[:,:,1]=rep[:,None]/(N*L)
        tail[:,:,3]=N/32
        if not blind:
            tail[:,:,0]=labels.sum((1,2))[:,None]/(N*L)
            tail[:,:,2]=((repeats*labels).sum((1,2))/np.maximum(rep,1))[:,None]
        return np.concatenate(cells+[tail],axis=2)
    return matrix(False),matrix(True)


def initial(g):
    seed=m.rng([6440,g])
    d=(80,48,24,4)
    return [v for rows,col in zip(d,d[1:])
            for v in (seed.normal(0,1./rows**.5,size=(rows,col)),np.zeros(col))]


def predict(f,theta):
    v=f.reshape(-1,80)
    for k in range(0,4,2):
        v=np.tanh(v@theta[k]+theta[k+1])
    value=v@theta[-2]+theta[-1]
    z=np.exp(value-value.max(1,keepdims=True))
    return z/z.sum(1,keepdims=True)


def price(batch,offer):
    a,n,t=batch.shape
    u,v,w,L=offer.shape
    check(u==a and (v,w,L)==(20,23,3),'probe roster')
    main=a*n
    extra=u*v*w
    return dict(devices=a,initial_orders=main,paired_orders=extra,
                replies=main*t+extra*L,moves=main*(t+2)+extra*(L+2))


def inspect(row,full):
    g=row['g']
    theta=initial(g)
    base=signature(*theta)
    check(row['snapshots']['0']==dict.fromkeys(MODES,base),'initialization')
    check(len(row['log'])==200 and set(row['snapshots'])=={'0','100','1000','10000'},'releases')
    fees=Counter()
    counters=Counter()
    costs=Counter()
    losses=[]
    counts=np.zeros(4,dtype=int)
    prior=np.array([24,12,1,1])/38
    for i,log in enumerate(row['log']):
        s=i*50
        check(log['start']==s and set(log['before'])==set(log['mode'])==set(MODES),'order')
        x,y,keys,offer,reports,h,kind=batch(g,s)
        check(signature(x,y,keys)==log['support'] and signature(offer,reports)==log['probes'],
              ('measurements',g,s))
        w,sign=likelihood(y,reports)
        check(signature(w)==log['mass'],('channel',g,s))
        obs=w.reshape(-1,4)
        counts+=np.bincount(kind.ravel(),minlength=4)
        counters.update(blocks=1,opening_errors=int((sign!=h).sum()),pairs=kind.size,
                        ties=int((y[:,:2].sum((1,2))==18).sum()),
                        shifted_changed=int((w!=np.roll(w,1,axis=0)).any(2).sum()))
        fees.update(price(x,offer))
        for field in ('cost','fc','fee'):
            m.eligible(log[field])
            costs[field]+=log[field]['cpu']
        if full or s in (0,50,900,950,9900,9950):
            f,b=features(x,y,keys)
            check(signature(f,b)==log['features'],('features',g,s))
            counters.update(feature_blocks=1)
        current=dict(prior=-float(np.log(obs@prior).mean()),
                     law=-float(np.log(obs[np.arange(kind.size),kind.ravel()]).mean()))
        for name in MODES:
            r=log['mode'][name]
            m.eligible(r['cost'])
            costs[name]+=r['cost']['cpu']
            current[name]=r['predictive']
            if name in ('true','blind') or (name=='repeat' and s<100):
                check(r['loss'][0]==r['predictive'],'pre-update loss')
            if i==0:
                q=predict(b if name=='blind' else f,theta)
                check(signature(q)==log['before'][name],'pre-forecast')
                fit=np.roll(w,1,axis=0).reshape(-1,4) if name=='shift' else obs
                check(abs(r['predictive']+np.log((q*obs).sum(1)).mean())<1e-12,'initial loss')
                check(abs(r['loss'][0]+np.log((q*fit).sum(1)).mean())<1e-12,'shift')
            if s<100 and name=='repeat':
                check(r['weights']==log['mode']['true']['weights'],'same initial practice')
            if str(s+50) in row['snapshots']:
                check(r['weights']==row['snapshots'][str(s+50)][name],'snapshot linkage')
        losses.append(current)
    check(fees==row['bill'],'fees')
    periods={}
    for lo,hi in ((0,100),(100,1000),(1000,10000),(9000,10000)):
        segment=losses[lo//50:hi//50]
        periods[f'{lo}-{hi}']={k:sum(row[k] for row in segment)/len(segment) for k in segment[0]}
    return dict(checked=counters,charged=fees,classes=counts.tolist(),cpu=costs,mean_nll=periods)


def run(root,full=False):
    raw=gzip.decompress((root/'practice.json.gz').read_bytes())
    history=json.loads(raw)
    check(raw==m.canonical(history) and [r['g'] for r in history]==list(range(8)),'history roster')
    bad=sum(comb(36,k)*9**(36-k)*(1 if k==18 else 2) for k in range(18,37))
    return dict(fair_sign_error=bad/(2*10**36),
                histories=[inspect(row,full) for row in history])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--all-features',action='store_true')
    args=p.parse_args()
    print(m.canonical(run(args.root,args.all_features)).decode())
