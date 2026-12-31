"""Paid-order decisions and deterministic baseline readback, without host or solver imports."""
from functools import lru_cache
import math
import numpy as np
if __package__:
    from . import palette_math as c
else:
    import palette_math as c

check=c.check
METHODS=('old','single','library','first','random','local','hall','balanced')


def editing(seed):
    rng=np.random.Generator(np.random.PCG64(seed))
    x=rng.random((30,8))
    key=rng.integers(0,24,size=x.shape)
    pal=rng.integers(0,256,size=x.shape)
    cmd=np.full(x.shape,49)
    depth=np.zeros(30,int)
    for j in range(8):
        r=x[:,j]
        push=(r>=.32)&(r<.56)&(depth<5)
        close=(r>=.56)&(r<.78)&(depth>0)
        cmd[:,j]=np.where(close,48,np.where(r<.56,key[:,j]+24*push,49))
        depth+=push
        depth-=close
    return c.OPEN+np.stack((cmd,pal),axis=2).tolist()


@lru_cache(maxsize=1)
def cover():
    probes=[63,199,248,9,18]
    third=[[0,0]]+[[49,p] for p in probes]+[[8,0],[9,0]]
    rnd=np.random.Generator(np.random.PCG64(9511))
    choices=[rnd.permutation(255)+1 for _ in range(24)]
    columns=[iter([v for v in palette[::-1].tolist() if i or v not in probes])
             for i,palette in enumerate(choices)]
    words=c.OPEN+[third]
    uses=np.r_[np.ones(10,int),np.zeros(14,int)]
    for _ in range(29):
        keys=uses.argsort(kind='stable')[:8]
        uses[keys]+=1
        words.append([[k,next(columns[k])] for k in keys.tolist()])
    return words


def purchase(t,buyer,stats):
    if buyer=='active':
        return
    x,y=t['x'],t['y']
    seed=465510+t['g']-c.START if buyer=='editing' else None
    fixed=editing(seed) if seed is not None else cover()
    check(t['seed']==seed and len(t['events'])==32,'proposal logs')
    allowed={m:np.ones((24,1344),bool) for m in (1,2)}
    table=c.domain()[1]
    n=0
    for pos,(word,r,event) in enumerate(zip(x,y,t['events'],strict=True)):
        viable={m:v for m,v in allowed.items() if v.any(1).all()}
        if buyer=='split' and pos>=3 and viable:
            m=max(viable,key=lambda k:math.prod(viable[k].sum(1).tolist()))
            size=viable[m].sum(1)
            keys=(-size).argsort(kind='stable')[:8].tolist()
            test=[]
            counts=[]
            for j in keys:
                histogram=table[viable[m][j]].sum(0,dtype=np.int64)
                palette=int(np.argmax(np.minimum(histogram,size[j]-histogram)))
                test.append([j,palette])
                counts.append(int(histogram[palette]))
            check(event==dict(mode=m,sizes=size.tolist(),keys=keys,counts=counts)
                  and word==test,'maximum split')
            n+=8
        else:
            check(word==fixed[pos] and not event,'fixed purchase')
        if buyer=='split':
            current=c.environment([word])
            for j,key in enumerate(current['owner'][0]):
                reply=r[j]^y[0][0]
                if key<0:
                    if word[j][1]&1!=reply:
                        allowed.clear()
                    continue
                for mode,valid in allowed.items():
                    origin=current['saved' if mode==1 else 'current'][0,j]
                    valid[key]&=table[:,origin]==reply
    check(t['work']==dict(partitions=n),'partition charges')
    stats.update(purchased_words_checked=32,adaptive_partitions=n)


@lru_cache(maxsize=1)
def library():
    r=np.random.Generator(np.random.PCG64(287417))
    flags=r.random((4096,8)).argsort()
    first=r.random((4096,24)).argsort()%8
    offsets=1+r.random((4096,7)).argsort()[:,:2]
    flips=r.integers(0,2,size=(2,4096,24))
    lookup=np.full((8,8,8,2,2),-1)
    for row,i in c.domain()[2].items():
        lookup[row]=i
    a,b,d=[np.take_along_axis(flags,(first+q)%8,axis=1)
           for q in (0,offsets[:,:1],offsets[:,1:])]
    ids=lookup[a,b,d,*flips]
    check(ids.min()>=0,'library support')
    return ids


def best_library(e,y,n,old,loss):
    ids=library()
    owner=e['owner'][:n]
    keep=owner>=0
    plain=int(((e['current'][:n][~keep]&1)!=y[~keep]).sum())
    for m,field in enumerate(('saved','current'),1):
        total=np.full(len(ids),plain)
        for k in range(24):
            index=owner==k
            if index.any():
                actual=c.domain()[1][ids[:,k]][:,e[field][:n][index]]
                total+=(actual!=y[index]).sum(1)
        which=int(total.argmin())
        if total[which]<loss:
            loss=int(total[which])
            old=[m,[list(c.domain()[0][i]) for i in ids[which]]]
    return old,loss


def hall(allowed):
    """Apply simultaneous saturated-subset exclusions independently per role."""
    domains=allowed.copy()
    table=np.array(c.domain()[0])
    inside_mask=((np.arange(1,255)[:,None]>>np.arange(8))&1).astype(int)
    caps=3*inside_mask.sum(1)
    passes=0
    while True:
        initial=int(domains.sum())
        passes+=1
        for role in range(3):
            flags=np.zeros((24,8),bool)
            key,r=np.nonzero(domains)
            flags[key,table[r,role]]=True
            contained=((1-inside_mask)@flags.T)==0
            count=contained.sum(1)
            if np.any(count>caps):
                return None,passes
            fixed=count==caps
            ban=(~contained[fixed].T)@inside_mask[fixed]>0
            domains&=~ban[:,table[:,role]]
            if not domains.any(1).all():
                return None,passes
        if domains.sum()==initial:
            return domains,passes


def weights(options):
    # Alternately balance role masses, then key masses, in the recorded order.
    rows=np.array(c.domain()[0])
    length=list(map(len,options))
    ix=np.repeat(np.arange(24),length)
    features=rows[np.concatenate(options),:3]
    probs=1./np.asarray(length)[ix]
    for _ in range(16):
        for col in features.T:
            probs*=3/np.bincount(col,weights=probs)[col]
            probs/=np.bincount(ix,weights=probs)[ix]
    dev=max(float(np.max(abs(3-np.bincount(col,weights=probs)))) for col in features.T)
    return np.split(probs,np.cumsum(length)[:-1]),dev


@lru_cache(maxsize=1)
def expansion():
    """Twice the signed conditional bit has four nonzero orthogonal coefficients."""
    coef=np.zeros((1344,72))
    for i,(a,b,d,s,t) in enumerate(c.domain()[0]):
        for col,side,bit in ((b,1,s),(d,-1,t)):
            coef[i,col]=1-2*bit
            coef[i,8+8*min(a,col)+max(a,col)]=side*(1-2*bit)
    return coef


def medoids(options,weighted,stats):
    probs=[None]*24
    dev=None
    if weighted:
        probs,dev=weights(options)
    choices=[]
    for j,indices in enumerate(options):
        phi=expansion()[indices]
        a=probs[j]
        center=phi.mean(axis=0) if a is None else a@phi
        pick=int(np.argmax(phi@center))
        # A distinct route via every palette checks numerical winners, including ties.
        signed=2.0*c.domain()[1][indices]-1
        votes=signed.mean(0) if a is None else a@signed
        scores=signed@votes
        check(scores.max()-scores[pick]<1.e-9,'uniform palette risk')
        stats['medoid_keys']+=1
        stats['tied_medoid_keys']+=int((abs(scores-scores.max())<1.e-9).sum()>1)
        choices.append(int(indices[pick]))
    return choices,dev


def fitted(t,arms,n,e,masks,stats):
    normalized=np.array(t['y'][:n])^t['y'][0][0]
    output=(e['current'][:n,None]>>np.arange(8)[None,:,None])&1
    err=(output!=normalized[:,None]).sum((0,2))
    wire=int(err.argmin())
    miss=int(err[wire])
    basic=[0,[wire]]
    suffix='-cold' if n==32 else ''
    trials={}
    passes={}
    if miss:
        support={m:mask for m,mask in masks.items() if mask.any(1).all()}
        for mode,mask in support.items():
            kept,num=hall(mask)
            passes[str(mode)]=num
            if kept is not None:
                trials[mode]=kept
        stats['role_filters']+=len(support)
    for name in METHODS:
        saved=arms[name+suffix]
        if name=='old':
            spec,work=[0,[0]],dict(count=1)
        elif not miss or name=='single':
            spec,work=basic,dict(count=8,miss=miss)
        elif name=='library':
            spec,err=best_library(e,normalized,n,basic,miss)
            stats['library_evaluations']+=8192
            work=dict(count=8200,miss=err)
        else:
            filtered=name in ('hall','balanced')
            live=trials if filtered else support
            m=max(sorted(live),key=lambda j:math.prod(live[j].sum(1).tolist()))
            options=[np.flatnonzero(q) for q in live[m]]
            work=dict(local={str(j):v.sum(1).tolist() for j,v in support.items()},
                      count=8,kept=list(map(len,options)))
            if filtered:
                work['rounds']=passes
            if name=='first':
                picks=[int(q[0]) for q in options]
            elif name=='random':
                rng=np.random.Generator(np.random.PCG64(68147))
                picks=[int(q[int(rng.integers(len(q)))]) for q in options]
            else:
                picks,residual=medoids(options,name=='balanced',stats)
                if residual is not None:
                    work['residual']=residual
            work['ids']=picks
            spec=[m,[list(c.domain()[0][i]) for i in picks]]
        check(saved['spec']==spec and saved['work']==work,('choice',n,name))
        stats['baseline_decisions']+=1
