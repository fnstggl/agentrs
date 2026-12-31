"""Active alternating-pair deconvolution. Only public totals and job labels enter."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import comb
import numpy as np


BITS=(np.arange(8)[:,None]>>np.arange(3))&1
POW=1<<np.arange(10)
CARD=np.array([int(u).bit_count() for u in range(1024)])
LEFT,RIGHT=np.asarray([(a,b) for a in range(10) for b in range(10) if a!=b]).T
PRIOR=np.zeros((11,11,11))
for c in range(2,7):
    for b in range(9-c):
        for d in range(11-c-b):
            PRIOR[c,b,d]=sum(comb(d,j) for j in range(d+1) if 2<=b+j<=8-c)
PRE=np.array([[sum(comb(d,j)*PRIOR[m+j,0,10-m-j] for j in range(d+1))
               if m+d<=10 else 0 for m in range(11)] for d in range(11)])


def power(x):
    return np.einsum('ij,ij->i',x,x)


def support(on,off,free):
    return PRIOR[CARD[on],CARD[off],CARD[free]]


def diagnose(y):
    data=np.asarray(y,dtype=float)
    signed=(1 if y[0]>=0 else -1)*(data-data[0])
    top=int(np.argmax(signed[1:11]))
    fixed=signed[12]>2.2*max(signed[1+top],1.)
    fast=signed[11]>signed[1+top]/2
    return ('Original' if fixed else ('Immediate' if fast else 'Confirm')),top


def policy(n,job,y):
    if n==0:
        return []
    if n<=10:
        return [n-1]*2
    i=int(np.argmax((1 if y[0]>=0 else -1)*np.array(y[1:11])))
    if n==11:
        return [i]
    if n==12:
        return [i]*8
    return [job]*8


def edges(t,a,b):
    # Return affected off flags and base counts for an alternating pair.
    u=(t&POW[a])!=0
    v=(t&POW[b])!=0
    return u&~v,v&~u,(u|v).astype(float)


class Frontier:
    def __init__(self,y,cap,stats):
        self.cap=cap
        self.stats=stats
        self.kind,self.pivot=diagnose(y)
        self.stride=1 if self.kind=='Immediate' else 2
        self.repeat=8//self.stride
        self.sgn=1 if y[0]>=0 else -1
        self.on=np.zeros((1,3),dtype='i4')
        self.off=self.on.copy()
        self.free=self.on.copy()
        self.beta=np.asarray([[10.,3.5,3.5,3.5]])
        self.cov=np.eye(4)[None,:,:]/.046875
        self.cost=np.zeros(1)
        self.visit(np.array([0]),self.on,self.off,self.free,self.on,float(y[0]),np.ones(1))
        for j,value in enumerate(y[1:11]):
            self.grow(j,value)
        for n in (11,12):
            z=(self.on>>self.pivot)&1
            if n==11 and self.stride==2:
                z=z*0
            self.visit(np.arange(len(z)),self.on,self.off,self.free,z,y[n],self.ways())

    def ways(self):
        return np.prod(support(self.on,self.off,self.free),axis=1)

    def grow(self,j,value):
        partial=self.on[:,None,:]+BITS[None]*POW[j]
        # Earlier high bits determine a canonical order for the growing columns.
        old=self.on
        ok=(((old[:,None,:-1]!=old[:,None,1:])|(BITS[None,:,:-1]>=BITS[None,:,1:])).all(2))
        u,v=np.nonzero(ok)
        on=partial[u,v]
        off=np.zeros_like(on)
        free=1023^on
        ways=np.prod(PRE[9-j,CARD[on]],axis=1)
        self.visit(u,on,off,free,BITS[v],value,ways)

    def visit(self,parent,on,off,free,row,response,ways):
        # Rank-one Gaussian update for structure search, with a soft rate penalty.
        self.stats['proposed']+=len(parent)
        good=np.flatnonzero(ways>0)
        if not len(good):
            raise ValueError('empty frontier')
        parent=parent[good]
        row=np.column_stack((np.ones(len(parent)),row[good]))
        prev=self.beta[parent]
        vector=np.einsum('ijk,ik->ij',self.cov[parent],row)
        denom=1+np.einsum('ij,ij->i',row,vector)
        gap=self.sgn*response-np.einsum('ij,ij->i',prev,row)
        fitted=prev+vector*(gap/denom)[:,None]
        cost=self.cost[parent]+8*gap**2/denom+.5*np.log(denom)
        penalty=power(np.maximum(abs(fitted-[10,3.5,3.5,3.5])-2.,0.))
        merit=cost-np.log(ways[good])+10*penalty
        take=np.argsort(merit,kind='stable')[:self.cap]
        index=good[take]
        self.cost=cost[take]
        self.beta=fitted[take]
        a=vector[take]
        self.cov=self.cov[parent[take]]-a[:,:,None]*a[:,None,:]/denom[take,None,None]
        self.on,self.off,self.free=on[index],off[index],free[index]
        self.weight=np.exp(np.maximum(-710,merit[take[0]]-merit[take]))
        self.weight/=self.weight.sum()
        self.stats['ridge_updates']+=len(good)
        self.stats['pruned']+=len(good)-len(take)
        self.stats['peak_frontier']=max(self.stats['peak_frontier'],len(take))

    def observe(self,word,value):
        a,b=word[0],word[self.stride]
        if a==b or word!=([a]*self.stride+[b]*self.stride)*(self.repeat//2):
            raise ValueError('expected an alternating probe')
        first,second,base=edges(self.on,a,b)
        key=(first*POW[b]+second*POW[a]).astype('i4')
        unknown=self.free&key
        ok=((unknown[:,None,:]!=0)|(BITS[None]==0)).all(2)
        u,v=np.nonzero(ok)
        on=self.on[u]
        off=self.off[u]|(unknown[u]*BITS[v])
        free=self.free[u]^unknown[u]
        times=len(word)//self.stride
        row=base[u]+((off&key[u])!=0)*(first[u]*(times-1)+second[u]*(times-2))
        ways=np.prod(support(on,off,free),axis=1)
        self.visit(u,on,off,free,row,value,ways)

    def recommend(self,n):
        rng=np.random.default_rng(229131+n)
        m=192
        roots=rng.choice(len(self.on),m,p=self.weight)
        on=self.on[roots,None,:]
        off=self.off[roots,None,:]
        free=self.free[roots,None,:]
        first,second,base=edges(on,LEFT[:,None],RIGHT[:,None])
        which=(first*POW[RIGHT,None]+second*POW[LEFT,None]).astype('i4')
        active=which&free
        pnew=support(on,off|active,free^active)/support(on,off,free)
        hit=((which&off)!=0)|((active!=0)&(rng.random(active.shape)<pnew))
        extra=(self.repeat-1)*first+(self.repeat-2)*second
        row=base+extra*hit
        pred=np.einsum('hej,hj->he',row,self.beta[roots,1:])+self.beta[roots,:1]
        # One simulated prediction per particle per directed pair, half-unit bins.
        codes=np.floor(np.clip(pred*2,0,319)).astype(int)
        hist=np.bincount((codes+np.arange(90)*320).ravel(),minlength=90*320).reshape(90,320)/m
        entropy=-(hist*np.log2(hist+1e-30)).sum(1)
        bits=((active!=0)*pnew*(1-pnew)*4).sum(2).mean(0)
        scores=entropy+1.35*bits
        self.stats['simulated_cells']+=m*90
        j=int(np.argmax(scores))
        a,b=int(LEFT[j]),int(RIGHT[j])
        return ([a]*self.stride+[b]*self.stride)*(self.repeat//2),dict(
            kind=self.kind,index=j,bits=float(bits[j]),entropy=float(entropy[j]),
            width=len(self.on),top=float(self.weight[0]))

    def sample(self,size):
        rng=np.random.default_rng(652891)
        loc=rng.choice(len(self.on),size,p=self.weight)
        loc[0]=0
        on,off,free=self.on[loc],self.off[loc],self.free[loc]
        for j in range(10):
            active=free&POW[j]
            w=support(on,off|active,free^active)/support(on,off,free)
            off|=active*(rng.random(w.shape)<w)
            free^=active
        out=(((on[:,:,None]&POW)!=0)*2+((off[:,:,None]&POW)!=0)-1).astype('i1')
        valid=np.array([len(set(map(bytes,m)))==3 for m in out],dtype=bool)
        self.stats['invalid_draws']+=int(size-valid.sum())
        return out[valid]


def probe(ask):
    """Open with 13 calibrations, then adapt pairs or repeat tariff probes."""
    x,y,events=[],[],[]
    stats=Counter()
    model=None
    for i in range(32):
        item={}
        if i<13:
            w=policy(i,0,y)
            item['calibration']=True
        elif diagnose(y)[0]=='Original':
            w=policy(i,(i-13)%10,y)
            item['tariff']=True
        else:
            if model is None:
                model=Frontier(y,2048,stats)
            w,item=model.recommend(i)
        x.append(w)
        events.append(item)
        y.append(ask(w))
        if model:
            model.observe(w,y[-1])
    stats.update(readings=len(x),resets=len(x),jobs=sum(map(len,x)),tokens=32+sum(map(len,x)))
    return dict(x=x,y=y,events=events,work=dict(stats))


@lru_cache(1)
def tariffs():
    labels=[]
    for u in combinations(range(10),4):
        rest=sorted(set(range(10))-set(u))
        for pair in combinations(rest[1:],2):
            labels.append([0 if j in u else 1 if j in pair or j==rest[0] else 2 for j in range(10)])
    return np.asarray(labels,dtype='i1')


def head(data,y):
    x=np.concatenate((np.ones((*data.shape[:2],1)),data),axis=2)
    diag=np.diag([0.,.1,.1,.1])
    b=np.array([0.,3.5,3.5,3.5])*(1 if y[0]>=0 else -1)
    gram=x.transpose(0,2,1)@x+diag
    rhs=x.transpose(0,2,1)@np.asarray(y)+diag@b
    return np.linalg.solve(gram,rhs[...,None])[...,0]


def schedules(n):
    # Independent integration draws. No data or goal stream is passed here.
    rng=np.random.default_rng(2713931)
    w=np.full((n,32),10,dtype='i1')
    for i in range(n):
        j=0
        length=int(rng.integers(12,33))
        while j<length:
            span=int(rng.integers(1,4)) if i%2 else 1
            w[i,j:min(j+span,length)]=rng.integers(10)
            j+=span
    return w


def features(recipe,x,kind):
    line=np.full((len(x),max(map(len,x))),10,dtype='i1')
    for i,w in enumerate(x):
        line[i,:len(w)]=w
    bank=np.pad(recipe,((0,0),(0,0),(0,1)),constant_values=-1)
    state=np.zeros((len(recipe),3,len(x)),dtype='i1')
    total=state.copy()
    last=-1
    for a in line.T:
        now=bank[:,:,a]
        move=(now>=0)&(now!=state)
        if kind=='Confirm':
            move&=last==now
        state=np.where(move,now,state)
        last=now
        total+=move
    return total.transpose(0,2,1)


def fit(x,y):
    """A fresh bounded search on this buyer’s own locked tape."""
    check=len(x)==len(y) and len(y) in (16,32) and np.isfinite(y).all()
    if not check or any(w!=policy(n,0,y) for n,w in enumerate(x[:13])):
        raise ValueError('only locked hub transcripts')
    stats=Counter()
    kind,_=diagnose(y)
    if kind=='Original':
        if any(w!=policy(i,(i-13)%10,y) for i,w in enumerate(x[13:],13)):
            raise ValueError('expected a tariff probe')
        designs=np.array([np.bincount(w,minlength=10) for w in x])
        data=designs@(tariffs()[:,:,None]==np.arange(3))
        beta=head(data,y)
        loss=power(np.einsum('ijk,ik->ij',data,beta[:,1:])+beta[:,:1]-y)
        j=int(np.argmin(loss))
        stats.update(tariffs=len(data),refits=len(data),paid_vectors=len(data)*len(x))
        tag='Original' if y[0]>=0 else 'Recode'
        orig=np.arange(10)%3
        idx=int(np.flatnonzero((tariffs()==orig).all(1))[0])
        return ((tag,orig.tolist()) if loss[idx]<=loss[j]+1. else ('Rebind',tariffs()[j].astype(int).tolist())),dict(stats)
    f=Frontier(y,8192,stats)
    for w,z in zip(x[13:],y[13:]):
        f.observe(w,z)
    bank=f.sample(384)
    if not len(bank):
        bank=np.array([[[1,1,-1,-1,0,0,0,0,0,0],[1,1,0,0,-1,-1,0,0,0,0],
                        [-1,-1,1,1,0,0,0,0,0,0]]],dtype='i1')
        stats['fallback']=1
    bank,freq=np.unique(bank,axis=0,return_counts=True)
    beta=head(features(bank,x,kind),y)
    votes=features(bank,schedules(128),kind)
    pred=np.einsum('ijk,ik->ij',votes,beta[:,1:])+beta[:,:1]
    diff=np.abs(pred[:,None,:]-pred[None,:,:])
    stats.update(draws=384,models=len(bank),paid_vectors=len(x)*len(bank),synthetic=128*len(bank),refits=len(bank),
                 comparisons=diff.size)
    quality=(np.maximum(-1,1-.02*diff)-(diff>2.5)).sum(2)@freq
    return (kind,bank[np.argmax(quality)].astype(int).tolist()),dict(stats)
