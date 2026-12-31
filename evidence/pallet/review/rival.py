"""Conditional profile inference from observed pallet heights."""
from collections import Counter
import ctypes as ct
import hashlib
import json
from math import prod
import os

import numpy as np

OPEN=[[4]*6,[0,8,0,8,0,8]]
DEFAULT=[0,0,0,4,4,4,0,0]
ROOTS=22
BITSPACE=2**21
LIMIT=2**18
P=ct.c_void_p
I=ct.c_int


def _native():
    engine=ct.CDLL(os.environ.get('PALLET_RIVAL_LIB','work/.cache/pallet/rival.so'))
    for fn,args in ((engine.run,[I,I,I,P,P,P]),(engine.buy_one,[I,P,P,P,P]),
                    (engine.utility,[I,I,I,P,P,P])):
        fn.argtypes=args
        fn.restype=None
    return engine


def _hash(a):
    if not isinstance(a,bytes):
        a=json.dumps(a,sort_keys=True,separators=(',',':')).encode()
    return hashlib.sha256(a).hexdigest()


def gauge(i):
    a=i*10
    return [a+8,4,a,4,a+8,a+4]


def _validate(x,y):
    if len(x)!=len(y) or x[:2]!=OPEN or not 2<=len(x)<=32:
        raise ValueError('order count or opening')
    for data,bound in ((x,120),(y,40)):
        if not all(type(q) is list and len(q)==6 and all(type(z) is int and 0<=z<bound for z in q)
                   for q in data):
            raise ValueError('six integer fields')
    shift=y[0][0]-4
    if abs(shift)>2 or [[value-shift for value in v]for v in y[:2]]!=[
            [4,8,12,16,20,24],[4,4,8,8,12,12]]:
        raise ValueError('opening heights')
    return shift


def _run(lib,models,words):
    x=np.ascontiguousarray(words,'u1')
    a=np.ascontiguousarray(models,'i1')
    if (a.ndim!=3 or a.shape[1:]!=(12,8) or x.ndim!=2 or not 1<=x.shape[1]<=16
        or x.max()>=120 or not len(a) or a.min()<0 or a.max()>5):
        raise ValueError('simulation batch')
    q=np.empty((len(a),*x.shape),'u1')
    lib.run(len(a),*x.shape,a.ctypes.data,x.ctypes.data,q.ctypes.data)
    return q


# Gauge-reconstructed endpoints. Only two ternary center coordinates remain
# per part, with smaller domains when the extremes have not yet occurred.
def endpoints(y):
    H=[4]
    D=[(0,0,0)]
    B=[(0,0,0)]
    for m,g,r,h,l,_ in y[2:13]:
        t0=g-4
        b2=g+m-r
        t2=h-g+b2-4
        b0=h+m-l
        if not (3<=t0<=m<=5 and 3<=t2<=m and 0<=b0<=2 and 0<=b2<=2):
            raise ValueError('profile')
        H.append(m)
        D.append((m-t0,0,m-t2))
        B.append((b0,0,b2))
    return H,D,B


def _surfaces(x,y,h):
    # Store previously reported peaks, not reconstructed offsets.
    for cmds,obs in zip(x,y,strict=True):
        top=[None]*7
        for c,z in zip(cmds,obs,strict=True):
            i=c//10
            left=(c%10)//2
            terms=[]
            for piece in range(3):
                k=left+piece
                r=2-piece if c%2 else piece
                if top[k] is not None:
                    terms.append((*top[k],r))
                top[k]=i,r,z
            if terms:
                yield i,z-h[i],terms
            elif z!=h[i]:
                raise ValueError('unsupported free reading')


def _directions(h,d,b):
    limits=[h[i]-3 if not min(d[i][0],d[i][2]) else 0 for i in range(1,12)]
    limits+=[2 if not min(b[i][0],b[i][2]) else 0 for i in range(1,12)]
    return limits


class Colors:
    # Include two slots for the neutral gauge to simplify indexing.
    def __init__(self):
        self.groups=list(range(24))
        self.delta=[0]*24
        self.edges=0

    def link(self,u,v,parity):
        a,b=self.groups[u],self.groups[v]
        flip=self.delta[u]^self.delta[v]^parity
        if a==b:
            if flip:
                raise ValueError('parity conflict')
            return
        self.edges+=1
        for j in range(2,24):
            if self.groups[j]==a:
                self.groups[j]=b
                self.delta[j]^=flip

    def known(self,i,j):
        if not i or not j:
            return 0
        u=2*i+1
        v=2*j
        return (self.delta[u]^self.delta[v]) if self.groups[u]==self.groups[v] else None


def parities(records,d,b,limits):
    p=Colors()
    def lower(row,k,z,offset):
        return limits[row-1+offset] if row and k==1 else z
    while True:
        rank=p.edges
        for j,level,terms in records:
            possible=set()
            definite=set()
            for i,k,height,t in terms:
                mismatch=p.known(i,j)
                bound=height-d[i][k]-b[j][t]
                if mismatch is None:
                    lo=height-lower(i,k,d[i][k],0)-lower(j,t,b[j][t],11)
                    if lo==level:
                        p.link(2*i+1,2*j,0)
                    if bound+1>=level:possible.add(i)
                    if bound>=level:definite.add(i)
                elif bound+mismatch>=level:
                    possible.add(i);definite.add(i)
            if level and len(possible)==1 and not definite:
                i=next(iter(possible))
                p.link(2*i+1,2*j,1)
        if p.edges==rank:
            return p


class Factor:
    """Finite exact conditioning. No unknown row ids or oracle responses."""
    def __init__(self,geometry,records,colors,keyed,bill):
        self.h,self.d,self.b=geometry
        self.limits=_directions(*geometry)
        self.keyed=keyed
        self.groups=colors
        self.kids={}
        self.bill=bill
        if keyed:
            for k in sorted(set(colors.groups[2:])):
                self.kids[k]=len(self.limits)
                self.limits.append(int(len(self.kids)>1))
        self.dim=[n+1 for n in self.limits]
        self.axes=[np.arange(k,dtype=np.int16) for k in self.dim]
        self.rows=[]
        self.count=0
        self.backward=[]
        self.construct(records)

    def equation(self,j,level,observation):
        terms=[]
        scope=set()
        for i,k,height,t in observation:
            columns=[]
            parity=[]
            const=height-self.d[i][k]-self.b[j][t]
            if k==1 and i and self.limits[i-1]:
                columns.append(i-1)
            if t==1 and j and self.limits[j+10]:
                columns.append(j+10)
            polarity=0
            if self.keyed and i and j:
                c=self.groups
                u=2*i+1
                v=2*j
                polarity=c.delta[u]^c.delta[v]
                a,b=c.groups[u],c.groups[v]
                if a!=b:
                    parity=[self.kids[h]for h in (a,b) if self.limits[self.kids[h]]]
            if const+(1 if parity else polarity)<level:
                continue
            scope.update(columns);scope.update(parity)
            terms.append((const,columns,parity,polarity))
        ids=sorted(scope)
        cols={}
        for k,v in enumerate(ids):
            cols[v]=self.axes[v].reshape((self.dim[v],)+(1,)*(len(ids)-k-1))
        highest=0
        for value,columns,parity,color in terms:
            for r in columns:
                value=value-cols[r]
            for r in parity:
                color=color^cols[r]
            highest=np.maximum(highest,value+color)
        valid=np.asarray(highest==level)
        self.bill['factor_entries']+=valid.size
        if not valid.any():
            return False
        if valid.all():
            return True
        # Drop variables for which every slice coincides.
        for k in range(len(ids)-1,-1,-1):
            q=valid.take([0],axis=k)
            if np.all(valid==q):
                ids.pop(k)
                valid=np.squeeze(q,axis=k)
        self.rows.append((tuple(ids),valid.astype(np.uint64)))
        return True

    def construct(self,records):
        for j,level,terms in records:
            if not self.equation(j,level,terms):
                return
        todo={i for i,k in enumerate(self.dim) if k>1}
        count=1
        while todo:
            co={i:{i} for i in todo}
            for text,_ in self.rows:
                for i in text:
                    co[i].update(text)
            node=min(todo,key=lambda j:(prod(self.dim[z] for z in co[j]),j))
            todo.remove(node)
            neighbors=sorted(co[node]-{node})
            scope=neighbors+[node]
            dims=tuple(self.dim[k] for k in scope)
            cost=prod(dims)
            if cost>LIMIT:
                raise OverflowError('separator width')
            self.bill['max_cells']=max(self.bill['max_cells'],cost)
            self.bill['elimination_cells']+=cost
            product=np.ones(dims,dtype=np.uint64)
            survivors=[]
            for text,weight in self.rows:
                if node not in text:
                    survivors.append((text,weight))
                    continue
                product*=np.moveaxis(weight,text.index(node),-1).reshape(
                    tuple(self.dim[k] if k in text else 1 for k in scope))
            self.rows=survivors
            self.backward.append((node,neighbors,product))
            out=product.sum(-1)
            if not out.any():return
            if neighbors:
                self.rows.append((tuple(neighbors),out))
            else:
                count*=int(out)
        self.count=count

    def sample(self,rng,n):
        exhaustive=n==self.count
        picks=np.zeros((1 if exhaustive else n,len(self.dim)),dtype=np.int8)
        for current,context,weights in reversed(self.backward):
            if context:
                per=weights[tuple(picks[:,i] for i in context)]
            else:
                per=np.broadcast_to(weights,(len(picks),self.dim[current]))
            if exhaustive:
                parent,value=np.nonzero(per)
                picks=picks[parent]
            else:
                u=rng.random(len(picks))*per.sum(1)
                value=(per.cumsum(1)<=u[:,None]).sum(1)
            picks[:,current]=value
        if len(picks)!=n:raise ValueError('support mismatch')
        r=np.zeros((n,12,8),np.int8)
        r[:,:,:3]=self.b
        r[:,:,3:6]=np.array(self.h)[:,None]-self.d
        r[:,1:,1]=picks[:,11:22]
        r[:,1:,4]-=picks[:,:11]
        if self.keyed:
            for j in range(2,24):
                v=picks[:,self.kids[self.groups.groups[j]]]^self.groups.delta[j]
                r[:,j//2,6+j%2]=1+v
        return r


def _counts(lib,x,y,bill):
    shape=endpoints(y)
    height,d,b=shape
    profiles=np.zeros((1,12,8),np.int8)
    profiles[0,:,3:6]=np.asarray(height)[:,None]
    bill['flat_trials']+=1
    if np.array_equal(_run(lib,profiles,x)[0],y):
        return shape,None,None,profiles
    observations=list(_surfaces(x,y,height))
    groups=parities(observations,d,b,_directions(*shape))
    bill['equalities']+=len(observations)
    bill['unions']+=groups.edges
    regular=None
    if not any(groups.delta):
        regular=Factor(shape,observations,groups,False,bill)
    keyed=Factor(shape,observations,groups,True,bill)
    if not keyed.count:
        raise ValueError('no support')
    return shape,regular,keyed,None


def _assemble(lib,x,y,amount,buying=False):
    shift=_validate(x,y)
    raw=[[o-shift for o in a] for a in y]
    work=Counter()
    try:
        shape,regular,keyed,fixed=_counts(lib,x,raw,work)
    except OverflowError:
        return None,dict(work,fallback='separator')
    if fixed is not None:
        return fixed,dict(work,flat=True,offset=shift)
    p=regular.count if regular else 0
    q=keyed.count
    relative=q/(p*BITSPACE+q)
    rng=np.random.default_rng([402104,len(x),int(buying)])
    if buying:
        # Seek adversarial still-compatible nonzero key mismatches after 16.
        known=keyed.groups.edges==21
        focus=keyed if not p or (len(x)>=16 and not known) else regular
        n=min(amount,focus.count)
        models=focus.sample(rng,n)
    else:
        if not p or q==p:
            focus=regular if p else keyed
            models=focus.sample(rng,min(amount,focus.count))
        else:
            # Shared sampling weights for selection. Keep a sample from
            # each law in the overlapping regime with appreciable mass.
            m=int(relative*amount+.5)
            if m==0:
                models=regular.sample(rng,min(p,amount))
            elif m==amount:
                models=keyed.sample(rng,min(q,amount))
            else:
                models=np.vstack([regular.sample(rng,amount-m),keyed.sample(rng,m)])
    if not (_run(lib,models,x)==np.asarray(raw)).all():
        raise ValueError('posterior support')
    work['checked_orders']+=len(models)*len(x)
    u=dict(work,offset=shift,flat=False,neutral=p,keyed=q,relative=relative,
           fully_listed=(p==0 or p==q) and len(models)==q,
           retained=len(models),sample=_hash(models.tobytes()))
    return models,u


def _spec(table,d):
    if np.array_equal(table,np.tile(DEFAULT,(12,1))) and d in (0,1):
        return [0,[]]
    mode=3 if table[1,6] else 2
    if mode==2 and (table[:,:3]==0).all() and (table[:,3:6]==table[:,3:4]).all():
        mode=1
    return [mode,table[1:].tolist()]


def _pairs():
    return [[10*i+flag//2,10*j+2*t+flag%2] for i in range(12) for j in range(12)
            for t in range(3) for flag in range(2 if t==0 else 4)]


def solve(x,y):
    d=_validate(x,y)
    if len(x) not in (16,32):
        raise ValueError('deadline')
    if any(x[i+1][:5]!=gauge(i)[:5] for i in range(1,12)):
        return None,dict(fallback='no calibration prefix')
    lib=_native()
    models,w=_assemble(lib,x,y,768)
    if models is None:
        return None,w
    if w['flat']:
        return _spec(models[0],d),w
    contacts=_run(lib,models,_pairs())[:,:,1].copy()
    agree=bool(np.all(contacts==contacts[0]))
    w.update(transfer_agreement=agree,certified=agree and w['fully_listed'],
             pair_tests=contacts.size,transfers=_hash(contacts.tobytes()))
    choice=0
    if not agree:
        utility=np.zeros(len(models)+1,np.uint64)
        gen=np.random.default_rng([404205,len(x)])
        for length in (12,16):
            jobs=gen.integers(0,120,size=(128,length),dtype=np.uint8)
            lib.utility(len(models),len(jobs),length,models.ctypes.data,
                        jobs.ctypes.data,utility.ctypes.data)
        choice=int(utility[:-1].argmax())
        total=len(models)*128*28
        w.update(utility=_hash(utility.tobytes()),estimated=float(utility[choice]/total),
                 unrestricted=float(utility[-1]/total),mock_placements=total)
    return _spec(models[choice],d),dict(w,choice=choice)


def _inform(lib,bank):
    buf=np.zeros(6,'u1')
    counts=np.zeros(13,'u8')
    values=np.empty(5,'f8')
    lib.buy_one(len(bank),bank.ctypes.data,buf.ctypes.data,counts.ctypes.data,values.ctypes.data)
    return buf.tolist(),dict(candidates=int(counts[0]),trials=int(counts[1]),
                             filtered=int(counts[2]),responses=counts[3:8].tolist(),
                             beam=counts[8:13].tolist(),bits=values.tolist())


def _reference(r):
    p=np.zeros((192,12,8),np.int8)
    p[:,:,3:6]=4
    p[:,1:,3:6]=r.integers(3,6,(len(p),11,3))
    p[:,1:,:3]=r.integers(3,size=(len(p),11,3))
    p[:,1:,0]=0
    p[:96,1:,6:]=r.integers(1,3,(96,11,2))
    return p


def buyer(ask):
    x,y,events=[],[],[]
    lib=_native()
    bill=Counter()
    rng=np.random.default_rng(403152)
    prior=_reference(rng)
    for n in range(32):
        decision={}
        models=None
        if n<2:
            word=OPEN[n][:]
            policy='opening'
        elif n<13:
            word=gauge(n-1)
            policy='gauge'
        else:
            models,w=_assemble(lib,x,y,256,True)
            decision['inference']=w
            for key in ('factor_entries','flat_trials','checked_orders','equalities','unions','elimination_cells'):
                bill[key]+=w.get(key,0)
            if models is not None and len(models)>1:
                word,record=_inform(lib,models)
                decision['plan']=record
                for field in ('candidates','trials','filtered'):
                    bill[field]+=record[field]
                policy='beam'
            else:
                word=None
            if word is None or record['responses'][0]==1:
                word=rng.integers(120,size=6).tolist()
                policy='explore'
        if models is None:
            models=prior
        predictions=_run(lib,models,[word])[:,0,:].astype(int)+(y[0][0]-4 if y else 0)
        centers=[int(np.bincount(t).argmax()) for t in predictions.T]
        bill['forecast_placements']+=predictions.size
        events.append(dict(decision,n=n,policy=policy,forecast=centers,
                           predictions=_hash(predictions.tobytes()),before=_hash([x,y,word])))
        response=ask(word[:])
        x.append(word)
        y.append(response)
    _validate(x,y)
    bill.update(orders=32,moves=256,inputs=576,outputs=192)
    return dict(x=x,y=y,events=events,work=dict(bill))
