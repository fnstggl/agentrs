"""Conditional BSC likelihoods, pooled experiments, and a one-program decision."""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import time

import numpy as np

N=1247400
MODES=('Keep','Clear','Subscribe','Share')
FIRST=[[[0]],[[1,1],[1]]]
FORMS=json.loads(Path(__file__).with_name('shapes.json').read_text())['forms']


def digest(v):
    return sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()


@lru_cache(1)
def lib():
    d=ct.CDLL(os.environ['ALIASES_PRESSURE_LIB'])
    p,u=ct.c_void_p,ct.c_int
    d.pooled_worlds.argtypes=[p]
    d.pooled_condition.argtypes=[p,p,u,p,p,p]
    d.pooled_display.argtypes=[u,p,u,p,p]
    d.pooled_values.argtypes=[u,p,u,p,u,p,p]
    return d


@lru_cache(1)
def rules():
    bank=np.empty((N,4),dtype='u4')
    if lib().pooled_worlds(bank.ctypes.data)!=N:
        raise ValueError('prior cardinality')
    bank.flags.writeable=False
    return bank


def unpack(row):
    triples=[]
    if row[0]>1:
        for c in map(int,row[2:]):
            if c==1:
                continue
            full,both=divmod(c,4096)
            pos=[i for i in range(12) if both>>i&1]
            triples.append(pos+[(full^both).bit_length()-1])
    return [MODES[int(row[0])],sorted(triples)]


def symbol(row,params):
    target=[(i,j,t) for i,j,t in FORMS[row][1]]
    return [[i,-j-1] if j<0 else [i,j,0 if t<0 else int(params[t])]
            for i,j,t in target]+[[0]]


def form(word):
    if not 1<=len(word)<=6:
        raise ValueError('length')
    flags=[]
    for j,op in enumerate(word):
        if (len(op) not in (1,2,3) or (len(op)==1)!=(j==len(word)-1)
            or any(type(t) is not int for t in op) or not 0<=op[0]<4):
            raise ValueError('operation')
        if len(op)==2 and op[1] not in (0,1):
            raise ValueError('edit')
        if len(op)==3:
            if not 0<=op[1]<4 or op[0]==op[1] or not 0<=op[2]<4096:
                raise ValueError('copy')
            flags.append(op[2])
    if len(flags)>4:
        return [0]*9
    def value(law,bits):
        vals=[[0] for _ in range(4)]
        sources=[None]*4
        for op in word[:-1]:
            i=op[0]
            if len(op)==2:
                vals[i][0]=op[1]
                if law==2:
                    for q,author in enumerate(sources):
                        if author==i:
                            vals[q][0]=op[1]
                    sources[i]=None
            else:
                source=op[1]
                if law!=1:
                    vals[i]=vals[source] if law==3 and bits&1 else vals[source][:]
                    sources[i]=source if law==2 and bits&1 else None
                bits>>=1
        return vals[word[-1][0]][0]
    m=len(flags)
    return [value(0,0),value(1,0),m]+[
        sum(value(law,b)<<b for b in range(1<<m)) for law in (2,3)]+flags+[0]*(4-m)


def packed(words):
    rows=np.zeros((len(words),13),dtype='u4')
    for j,w in enumerate(words):
        if not 1<=len(w)<=13:
            raise ValueError('history size')
        for t,op in enumerate(w):
            if len(op)==1:
                rows[j,t]=8+op[0]
            elif len(op)==2:
                rows[j,t]=2*op[0]+op[1]
            else:
                rows[j,t]=16+16*op[2]+4*op[0]+op[1]
    return rows


def displayed(atoms,inputs):
    a=np.ascontiguousarray(atoms,dtype='u4')
    b=np.ascontiguousarray(inputs,dtype='u4')
    if a.shape!=(len(a),6) or b.shape!=(len(b),13):
        raise ValueError('batch shape')
    out=np.empty((len(a),len(b)),dtype='u1')
    if lib().pooled_display(len(a),a.ctypes.data,len(b),b.ctypes.data,out.ctypes.data):
        raise ValueError('display')
    return out


def simulated(seed,count):
    r=Random(seed)
    def copy():
        i=r.randrange(4)
        return [i,(i+1+r.randrange(3))%4,r.randrange(4096)]
    def event():
        return copy() if r.randrange(2) else [r.randrange(4),r.randrange(2)]
    jobs=[]
    for j in range(count):
        w=[event() for _ in range(r.randrange(6,11))]
        if j%3==0:
            w.extend([event(),event(),[r.randrange(4)]])
        else:
            op=copy()
            w.extend([op,[op[j%3-1],r.randrange(2)],[op[2-j%3]]])
        jobs.append(w)
    return packed(jobs)


class Posterior:
    def __init__(self):
        self.rules=rules()
        self.errors=np.zeros((2,N),dtype='u1')
        self.bank=np.empty((2,N),dtype='u4')
        self.freq=np.zeros((2,33),dtype='u4')
        self.raw=[0,0]
        self.count=0

    def update(self,q,y):
        arr=np.asarray(q,dtype='u4',order='C')
        if arr.shape!=(9,) or self.count>=32 or y not in (0,1):
            raise ValueError('invalid observation')
        if lib().pooled_condition(self.rules.ctypes.data,arr.ctypes.data,y,self.errors.ctypes.data,
                                  self.freq.ctypes.data,self.bank.ctypes.data):
            raise ValueError('update')
        self.count+=1
        n=self.count
        weights=[15**(n-k) for k in range(n+1)]
        groups=[]
        masses=[]
        for kind in range(4):
            if kind<2:
                self.raw[kind]+=int(q[kind])^y
                spans=[(self.raw[kind],1,0)]
            else:
                spans=[]
                start=0
                for e,total in enumerate(self.freq[kind-2,:n+1].tolist()):
                    if total:
                        spans.append((e,total,start))
                        start+=total
                if start!=N:
                    raise ValueError('missing mass')
            for sign in (0,1):
                for e,total,start in spans:
                    mult=(2*N,N,1,1)[kind]
                    groups.append([kind,sign,start,total])
                    masses.append(mult*total*weights[n-e if sign else e])
        self.z=sum(masses)
        self.masses=masses
        self.groups=np.array(groups,dtype='i8')
        self.cum=np.cumsum(np.asarray(masses,float))
        self.ordermass=[sum(m for m,z in zip(masses,groups) if z[0]==k) for k in range(4)]

    def draw(self,count,rng):
        u=rng.random(count)*self.cum[-1]
        record=self.groups[np.searchsorted(self.cum,u,side='right').clip(max=len(self.cum)-1)]
        out=np.ones((count,6),dtype='u4')
        out[:,:2]=record[:,:2]
        ok=record[:,0]>1
        j=record[ok]
        ids=self.bank[j[:,0]-2,j[:,2]+rng.integers(j[:,3])]
        out[ok,2:]=self.rules[ids]
        return out

    def representatives(self):
        atoms=np.ones((4,6),dtype='u4')
        atoms[:,0]=np.arange(4)
        for k,f in enumerate(self.freq):
            ok=np.flatnonzero(f)
            base=0 if int(ok[0])<=self.count-int(ok[-1]) else N-int(f[ok[-1]])
            atoms[2+k,2:]=self.rules[self.bank[k,base]]
        return atoms


def menu(rng):
    stretches=[]
    ids=[]
    for i,(signature,w) in enumerate(FORMS):
        m=signature[2]
        n=(1,4096 if signature[:2]==[0,0] else 160,192,96,128)[m]
        bank=np.zeros((n,9),dtype='u4')
        bank[:,:5]=signature
        if n==4096:
            bank[:,5]=np.arange(n)
        elif m:
            bank[:,5:5+m]=rng.integers(4096,size=(n,m))
            # Also test shared and near-complementary argument masks.
            if m>1:
                bank[:n//8,6]=bank[:n//8,5]
                bank[n//8:n//4,6]=4095^bank[n//8:n//4,5]
        stretches.append(bank)
        ids.extend([i]*n)
    return np.vstack(stretches),np.array(ids)


def criteria(posterior,queries,rng,n,work):
    levels=len(queries)
    size,lines=(512,64) if levels>1024 else (2048,192)
    atoms=posterior.draw(size,rng)
    labels=displayed(atoms,simulated(int(rng.integers(1<<30)),lines))
    out=np.empty((levels,2),float)
    if lib().pooled_values(size,atoms.ctypes.data,levels,queries.ctypes.data,lines,
                            labels.ctypes.data,out.ctypes.data):
        raise ValueError('utility')
    p=out[:,0]*.875+.0625
    entropy=lambda p:-p*np.log2(p)-(1-p)*np.log2(1-p)
    h0=entropy(.0625)
    info=(entropy(p)-h0)/(1.-h0)
    gain=.875**2*out[:,1]/(p*(1-p))
    scale=max(.02,float(labels.var(axis=0).mean()))
    merit=info*(1+3*gain/scale)
    work.append(dict(offers=levels,draws=size,simulated=lines,utility_cells=levels*size,
                     covariance_words=levels*(size//64)*lines,labels=size*lines))
    return merit,out[:,0],gain


def select_probe(post,x,y):
    n=len(x)
    rng=np.random.default_rng(5112133+n)
    q,ids=menu(rng)
    costs=[]
    merit,_,_=criteria(post,q,rng,n,costs)
    elite=np.argsort(-merit,kind='stable')[:128]
    top=[]
    for i in range(len(FORMS)):
        where=np.flatnonzero(ids==i)
        top.append(where[merit[where].argmax()])
    focus=np.unique(np.r_[elite,top])
    panel=q[focus]
    scores,chance,gain=criteria(post,panel,rng,n,costs)
    w=int(scores.argmax())
    idx=int(focus[w])
    form_id=int(ids[idx])
    word=symbol(form_id,q[idx,5:])
    info=dict(form=form_id,code=q[idx].tolist(),est_probability=float(chance[w]),
              est_gain=float(gain[w]),work=costs,menu=digest(q.tolist()),
              offer_index=idx,charged_forms=len(FORMS))
    return word,info


def thin(rows):
    return rows[np.sort(np.unique(rows,axis=0,return_index=True)[1])].copy()


def select(post,x,y):
    rng=np.random.default_rng(652701+len(x))
    nworld=3072
    truth=post.draw(nworld,rng)
    candidates=np.vstack((post.representatives(),post.draw(1280,rng)))
    candidates[:,1]=0
    candidates=thin(candidates)
    histories=simulated(31661+len(x),1024)
    target=displayed(truth,histories).sum(axis=0,dtype=np.int64)
    paid=packed(x)
    def score(bank):
        raw=displayed(bank,paid)
        err=(raw!=y).sum(axis=1)
        reversed_head=(2*err>len(x)).astype('u1')
        pred=displayed(bank,histories)^reversed_head[:,None]
        successes=int((nworld-target).sum())+pred.astype(np.int64)@(2*target-nworld)
        order=np.lexsort((np.minimum(err,len(x)-err),-successes))
        return order,successes,reversed_head
    order,acc,head=score(candidates)
    best=order[0]
    choice=candidates[best]
    expected=int(acc[best])
    reverse=int(head[best])
    bill=dict(best_full=unpack(choice),full_hits=expected,full_reverse=reverse,
              draws=nworld,proposed=1284,unique=len(candidates),practice=1024,
              total=nworld*1024,partial=0,posterior_mass=post.ordermass)
    front=candidates[order[candidates[order,0]>=2][:32]]
    if len(front):
        variants=np.repeat(front,15,axis=0)
        for j in range(4):
            variants[np.arange(len(variants))%15>>j&1==0,2+j]=1
        variants=thin(variants)
        rank,reward,flip=score(variants)
        bill['partial']=len(variants)
        k=rank[0]
        if int(reward[k])>expected:
            expected=int(reward[k])
            choice=variants[k]
            reverse=int(flip[k])
    bill['hits']=expected
    bill['reverse']=reverse
    bill['program_lines']=(bill['unique']+bill['partial'])*(1024+len(x))+nworld*1024
    return unpack(choice),bill


def fit(x,y):
    if not 2<=len(x)==len(y)<=32:
        raise ValueError('history size')
    post=Posterior()
    for w,z in zip(x,y):
        post.update(form(w),z)
    model,bill=select(post,x,y)
    bill['conditioned_rules']=N*len(x)
    return model,bill


def charges(words):
    sizes=[len(op) for w in words for op in w]
    return dict(readings=len(words),resets=len(words),edits=len(sizes)-len(words),
                settings=sum([0,1,2,14][t] for t in sizes),
                tokens=sum([0,1,1,3][t] for t in sizes))


def probe(ask):
    p=Posterior()
    x,y,events,choices,bills=[],[],[],{},{}
    for n in range(32):
        if n<2:
            w=[row.copy() for row in FIRST[n]]
            info=dict(opening=True,code=form(w))
        else:
            w,info=select_probe(p,x,y)
        info['prefix']=digest([x,y,w])
        z=ask([u.copy() for u in w])
        p.update(info['code'],z)
        events.append(dict(info,evidence=p.z,mode_mass=p.ordermass))
        x.append(w)
        y.append(z)
        if len(x) in (16,32):
            k=str(len(x))
            choices[k],bills[k]=select(p,x,y)
            bills[k]['prefix']=digest([x,y])
            bills[k]['paid']=charges(x)
    return dict(x=x,y=y,events=events,choices=choices,work=dict(decisions=bills,
                conditioned_rules=N*32,raw_errors=2*N*32))
