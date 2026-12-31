"""Conventional balance-aware choices and decoding on paid binary palette orders."""
from collections import Counter
from functools import lru_cache
import ctypes as ct
import hashlib
import itertools
import json
import os
import numpy as np

K=24
P=1344
OPEN=[[[49,v] for v in [0,1,2,4,8,16,32,64]],[[i,0] for i in range(8)]]
RULE=np.array([[a,b,c,s,t] for a,b,c in itertools.permutations(range(8),3)
               for s,t in itertools.product(range(2),repeat=2)],dtype=np.int32)
ROLE=RULE[:,:3].copy()
a,b,c,s,t=RULE.T
# Distinct, non-complementary columns of weight three. Each candidate
# gate co-occurs with both values of either operand.
COLUMNS=list(itertools.combinations(range(1,6),2))[:8]
COVER=[sum(1<<j for j,p in enumerate(COLUMNS) if i==0 or i in p) for i in range(6)]
pal=np.arange(256)[:,None]
Z=(((np.where((pal>>a)&1,(pal>>b)^s,(pal>>c)^t))&1).T.copy()).astype(np.uint8)
ZD=Z.astype(float)
PAIR={p:i+8 for i,p in enumerate(itertools.combinations(range(8),2))}
FOURIER=np.zeros((P,36))
FOURIER[np.arange(P),b]=1-2*s
FOURIER[np.arange(P),c]=1-2*t
FOURIER[np.arange(P),[PAIR[tuple(sorted(q))] for q in zip(a,b)]]=1-2*s
FOURIER[np.arange(P),[PAIR[tuple(sorted(q))] for q in zip(a,c)]]=2*t-1
FT=FOURIER.T.copy()
NATIVE=('forward_terms','reverse_terms','column_messages','count_nodes','count_tests','count_leaves')


def check(value):
    if not value:
        raise ValueError('order, observations or local support')


def digest(v):
    return hashlib.sha256(json.dumps(v,separators=(',',':'),sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


@lru_cache(None)
def native():
    fn=ct.CDLL(os.environ.get('PALETTE_ACTIVE_LIB','work/.cache/palette/active.so')).infer
    P=ct.c_void_p
    fn.argtypes=[P,P,ct.c_int,ct.c_int,P,P,P,P]
    fn.restype=ct.c_int
    return fn


def local(x,y,mode,work):
    live=np.ones((K,P),dtype=np.uint8)
    h=y[0][0]
    seen=set()
    for word,answer in zip(x,y,strict=True):
        stack=[]
        current=None
        check(len(word)==len(answer)==8)
        for (cmd,p),r in zip(word,answer,strict=True):
            check(type(cmd) is int and type(p) is int and type(r) is int and 0<=cmd<=49
                  and 0<=p<256 and r in (0,1))
            if cmd<48:
                if cmd>=24:
                    check(len(stack)<5)
                    stack.append(current)
                current=(cmd%24,p)
            elif cmd==48:
                check(len(stack)>0)
                current=stack.pop()
            if current is None:
                if (p&1)!=r^h:
                    return None
                continue
            key,q=current
            if mode==2:
                q=p
            if (key,q,r) not in seen:
                live[key]&=Z[:,q]==r^h
                work['local_tests']+=P
                seen.add((key,q,r))
    return live if np.all(live.any(axis=1)) else None


def inference(live,work,sweeps=6,limit=16384):
    marg=np.zeros((K,P))
    bank=np.empty((limit,K),dtype=np.int32)
    bill=np.zeros(len(NATIVE),dtype=np.int64)
    log=np.zeros(1)
    check(live.shape==(K,P) and live.flags.c_contiguous and live.dtype==np.uint8)
    status=native()(live.ctypes.data,ROLE.ctypes.data,sweeps,limit,marg.ctypes.data,
                    bank.ctypes.data,bill.ctypes.data,log.ctypes.data)
    work.update(dict(zip(NATIVE,bill.tolist())))
    work['posteriors']+=1
    if status<0:
        work['impossible']+=1
        return None
    exact=None
    if status:
        exact=bank[:int(bill[-1])]
        work['exact']+=1
    else:
        work['approximate']+=1
        if bill[3]:
            work['count_aborted']+=1
    return marg,exact,float(log[0])


def single(x,y,work):
    vals=np.asarray(x)[:,:,1,None]
    out=np.asarray(y)[:,:,None]^y[0][0]
    fit=np.flatnonzero(np.all(((vals>>np.arange(8))&1)==out,axis=(0,1)))
    work['control_tests']+=8*8*len(x)
    return int(fit[0]) if len(fit) else None


def install_fraction():
    # Probability of a fresh installation given a styled output on the stated future law.
    p={(False,()):1.}
    new=total=0.
    for tick in range(24):
        q=Counter()
        for (active,stack),v in p.items():
            for op,prob in enumerate((.32,.24,.22,.22)):
                current=active
                rest=stack
                if op in (0,1):
                    current=True
                    if op==1 and len(stack)<5:
                        rest=stack+(active,)
                    new+=prob*v
                if op==2 and stack:
                    current=stack[-1]
                    rest=stack[:-1]
                if current:
                    total+=prob*v
                q[current,rest]+=prob*v
        p=q
    return new/total,total/24


INSTALL,STYLED=install_fraction()


def solve(x,y):
    check(len(x)==len(y) and len(x) in (16,32) and x[:2]==OPEN)
    work=Counter()
    j=single(x,y,work)
    if j is not None:
        return [0,[j]],dict(work,consistent=True,single=True)
    supports={}
    families={}
    for m in (1,2):
        live=local(x,y,m,work)
        if live is None:
            continue
        prior=next((families[i] for i,s in supports.items() if np.array_equal(s,live)),None)
        if prior is None:
            prior=inference(live,work,10,100000)
        if prior is not None:
            supports[m]=live
            families[m]=prior
    check(families)
    # Conditional on a chosen timing, the best legal local rule maximizes the
    # Fourier dot product. Different timings coincide on installation ticks.
    mass=np.array([u[2] for u in families.values()])
    mass=np.exp(mass-mass.max())
    mass=mass/mass.sum()
    mixture=dict(zip(families,mass.tolist()))
    expected={m:k[0]@FOURIER for m,k in families.items()}
    best=None
    for m in families:
        v=sum(mixture[k]*(1. if k==m else INSTALL)*g for k,g in expected.items())
        scores=v@FT
        ids=np.argmax(scores,axis=1)
        value=float(np.sum(scores[np.arange(K),ids]))
        work['output_scores']+=K*P
        if best is None or best[0]<value:
            best=value,m,ids
    v,m,ids=best
    selected=RULE[ids]
    balanced=all(np.all(np.bincount(a,minlength=8)==3) for a in selected[:,:3].T)
    compatible=bool(np.all(supports[m][np.arange(K),ids]))
    report={str(i):dict(local=supports[i].sum(1).tolist(),
                        supported=(d[0]>0).sum(1).tolist(),mass=mixture[i],
                        complete=d[1] is not None,count=len(d[1]) if d[1] is not None else None)
            for i,d in families.items()}
    return [m,selected.tolist()],dict(work,single=False,balanced=balanced,
                    consistent=compatible,models=report,expected=1-STYLED*(.5-v/(8*K)))


def forecast(dist,work):
    work['palette_predictions']+=K*P*256
    return np.clip(dist@ZD,0.,1.)


def early(key,posterior,prob,work,last):
    # Conditional expected improvement of a single legal local predictor.
    active=np.flatnonzero(posterior)
    options=np.flatnonzero((prob>.1)&(prob<.9))
    if not len(options):
        options=np.arange(256)
    base=posterior[active,None]*FOURIER[active]
    current=base.sum(0)@FT
    left=ZD[np.ix_(active,options)].T@base@FT
    right=current-left
    p=prob[options]
    work['split_tests']+=len(options)
    work['utility_scores']+=P*(1+2*len(options))
    gain=left.max(1)+right.max(1)-current.max()
    value=gain-(.16 if last else 1.6)*(p-.5)**2
    j=np.argmax(value)
    return float(value[j]),key,int(options[j])


def later(marg,prob,exact,work):
    # With a tractable exact support, split entire reply vectors greedily.
    # Repeated or correlated offers are penalized by conditioning on the
    # existing within-order partition.
    if exact is not None and 1<len(exact)<=4096:
        lengths=(marg>0).sum(1)
        out=[]
        code=np.zeros(len(exact),np.int32)
        for step in range(8):
            counts=np.bincount(code,minlength=1<<step)
            best=None
            for key in np.where(lengths>1)[0].tolist():
                ids,rows=np.unique(exact[:,key],return_inverse=True)
                options,index=np.unique(Z[ids].T,axis=0,return_index=True)
                bins=1<<step
                packed=np.bincount(rows*bins+code,minlength=len(ids)*bins).reshape(len(ids),bins)
                one=options.astype(float)@packed.astype(float)
                two=counts-one
                for_side=lambda v:np.sum(v*np.log2(np.maximum(1,v)),axis=1)
                value=-(for_side(one)+for_side(two))
                j=int(np.argmax(value))
                choice=(float(value[j]),key,int(index[j]))
                if best is None or choice[0]>best[0]:
                    best=choice
                work['partition_tests']+=len(value)
            _,k,b=best
            code=2*code+Z[exact[:,k],b]
            out.append([k,b])
            if len(np.unique(code))==len(exact):
                break
        return out+[[i,255] for i in range(8-len(out))]
    options=prob*(1.-prob)
    n=-np.sum(marg*np.log2(np.maximum(1.e-90,marg)),axis=1)
    peak=options.max(axis=1)
    order=np.argsort(-(peak+.007*n),kind='stable')
    work['split_tests']+=24*256
    return [[int(i),int(np.argmax(options[i]))] for i in order[:8]]


def active(ask):
    x=[]
    y=[]
    work=Counter()
    events=[]
    def buy(word,p=None,label='opening',value=None):
        # Seal word and prediction before reading this order.
        event=dict(before=digest([x,y,word]),purpose=label,p=p,design=value)
        events.append(event)
        reply=ask([list(a) for a in word])
        check(len(reply)==8 and all(type(b) is int and b in (0,1) for b in reply))
        x.append(word)
        y.append(list(reply))
        work['orders']+=1
        work['moves']+=18
        work['replies']+=8
    for z in OPEN:
        buy(z)
    h=y[0][0]
    rng=np.random.Generator(np.random.PCG64(56701))
    history=[[] for _ in range(24)]
    for key in range(8):
        history[key].append((0,y[1][key]))
    tested=False
    for n in range(2,32):
        control=single(x,y,work)
        if control is not None and (control!=7 or n>=5):
            w=[[(8*(n-1)+i)%24,int(rng.integers(256))] for i in range(8)]
            buy(w,[(p>>control&1)^h for _,p in w],'single')
            for (k,v),r in zip(w,y[-1]):
                history[k].append((v,r))
            continue
        if n<=3:
            w=[[(n-1)*8+i,int(rng.integers(256))] for i in range(8)]
            buy(w,[.5]*8,'first')
        else:
            # Every informational style observation is made at installation.
            # Paints serve only to separate timings.
            live=np.ones((K,P),np.uint8)
            for k,seen in enumerate(history):
                for palette,val in seen:
                    live[k]&=Z[:,palette]==val^h
                    work['local_tests']+=P
            d=inference(live,work,2 if n<=15 else 4,4000 if n>=22 else 0)
            check(d is not None)
            marg,exact,log=d
            p=forecast(marg,work)
            if n<16:
                timing=[]
                if n>=13 and not tested:
                    for k,seen in enumerate(history):
                        opposite=next((v for v,r in seen if r!=seen[0][1]),None)
                        if opposite is not None:
                            timing=[[k,seen[0][0]],[49,opposite]]
                            tested=True
                            break
                    if not tested:
                        timing=[[0 if j==0 else 49,v] for j,v in enumerate(COVER)]
                        tested=True
                keys=range(((n-4)%3)*8,((n-4)%3+1)*8) if n<13 else range(24)
                offers=[early(k,marg[k],p[k],work,n>=13) for k in keys if len(history[k])<5]
                chosen=sorted(offers,key=lambda t:-t[0])[:8-len(timing)]
                w=timing+[[k,v] for _,k,v in chosen]
                w+=[[i,255] for i in range(8-len(w))]
                label='gain'
            else:
                if exact is not None and len(exact)==1:
                    # Once the entire theme is forced, challenge the local alternatives.
                    q=live/live.sum(1,keepdims=True)
                    w=later(q,forecast(q,work),None,work)
                    label='check'
                else:
                    w=later(marg,p,exact,work)
                    label='partition' if exact is not None else 'split'
            predictions=[float(abs(p[k,v]-h)) if k!=49 else .5 for k,v in w]
            buy(w,predictions,label,digest(live.tolist()))
        for (k,v),r in zip(w,y[-1]):
            if k<24:
                history[k].append((v,r))
    return dict(x=x,y=y,events=events,work=dict(work))
