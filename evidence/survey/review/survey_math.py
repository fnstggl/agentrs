"""Independent arithmetic and D01 templates for the moving comparison experiment."""
from functools import lru_cache
import hashlib
import json
import numpy as np

OPENING=[[0]+12*[4],[300]+12*[4]]
COMPARE=('lag','run','start','edge')
INSTALL=('Flat','Flip','Key','Lag','Run')


def check(ok,field):
    if not ok:
        raise ValueError(field)


def canonical(x):
    return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def sha(x):
    return hashlib.sha256(x if type(x) is bytes else canonical(x)).hexdigest()


def fees(n):
    check(type(n) is int and n>=0,'order count')
    return dict(orders=n,resets=n,launches=n,moves=12*n,requests=n,replies=12*n,actions=15*n)


def word(w,length,number=None):
    check(length in (12,24) and type(w) is list and len(w)==1+length and
          all(type(k) is int for k in w) and 0<=w[0]<576,'launch')
    active=all(0<=k<4 for k in w[1:])
    if number is None:
        check(active or w in OPENING,'commands')
    else:
        check(length==12 and type(number) is int and number>=0,'meter')
        check(w==OPENING[number] if number<2 else active,'stationary')


@lru_cache(16)
def surface(g):
    # Direct two-dimensional circular convolution. Compare binary classes, not
    # floating point equality with the two separable passes of ndimage.
    p=np.random.default_rng(g)
    z=p.standard_normal(576).reshape(24,24)
    axis=np.arange(-6,7)
    w=np.exp(-np.square(axis)/(2*1.5**2))
    kernel=np.outer(w,w)/(w.sum()**2)
    f=sum(np.roll(z,(i,j),axis=(0,1))*kernel[i+6,j+6] for i in axis for j in axis)
    field=(f.ravel()>=0).astype(int).tolist()
    key=int(p.integers(4))
    return field,key,(-1 if p.integers(2) else 1),float(np.min(np.abs(f)))


def source(g,k):
    check(k in INSTALL,'law')
    if k in ('Flat','Flip'):
        return {'kind':'flat'},1 if k=='Flat' else -1
    f,d,s,_=surface(g)
    if k=='Key':
        return dict(kind='key',direction=d),s
    return dict(kind=k.lower(),field=f.copy()),s


def fresh(g):
    p=np.random.default_rng(g+100000)
    result=[]
    for i in range(128):
        w=[int(p.integers(576)),int(p.integers(4))]
        for _ in range(23):
            same=i>=64 and p.random()<.75
            w.append(w[-1] if same else int(p.integers(4)))
        result.append(w)
    return result


def locations(paths):
    data=np.array(paths,dtype=int)
    a=data[:,1:]
    row,col=np.divmod(data[:,0:1],24)
    drift=lambda k: np.cumsum((a==k).astype(int)-(a==k+2),axis=1)
    sites=((row+drift(1))%24)*24+(col+drift(0))%24
    return np.hstack([data[:,0:1],sites])


def predict(spec,paths):
    k=spec['kind']
    a=np.array(paths,dtype=int)[:,1:]
    if k=='flat':
        return np.ones(a.shape,dtype=int)
    if k=='key':
        return 1+(a==spec['direction'])
    check(k in COMPARE,'model')
    material=np.asarray(spec['field'])[locations(paths)]
    if k=='edge':
        before=material[:,:-1]
    elif k=='lag':
        before=material[:,np.maximum(0,np.arange(a.shape[1])-1)]
    elif k=='start':
        before=material[:,0:1]
    else:
        change=np.diff(a,axis=1,prepend=-1)!=0
        begin=np.maximum.accumulate(np.arange(a.shape[1])*change,axis=1)
        before=np.take_along_axis(material,begin,axis=1)
    return 1+(material[:,1:]!=before)


def fit(raw,y):
    a,b=np.asarray(raw),np.asarray(y)
    check(a.size and a.shape==b.shape,'head data')
    hits=[int(np.count_nonzero(a*s==b)) for s in (1,-1)]
    return (1 if hits[0]>=hits[1] else -1),max(hits)


def neighbor(a,d):
    if d==4:
        return a
    if d in (1,3):
        return (a+(24 if d==1 else -24))%576
    return a-a%24+(a+(1 if d==0 else -1))%24


STEPS=[neighbor(a,d) for a in range(576) for d in range(5)]


def encode(spec):
    # Check a fixed compiler family, including constant reuse for directions 1,2.
    kind=spec['kind']
    initial=[]
    n=[['input'],['constant',1]]
    if kind=='flat':
        check(set(spec)=={'kind'},'flat')
    elif kind=='key':
        d=spec['direction']
        check(set(spec)=={'kind','direction'} and type(d) is int and 0<=d<=3,'direction')
        n.append(['constant',2])
        if d in (0,3):
            n.append(['constant',d])
        n.extend([['compare',0,d if d in (1,2) else 3],['select',len(n),2,1]])
    else:
        f=spec['field']
        check(kind in COMPARE and set(spec)=={'kind','field'} and type(f) is list and
              len(f)==576 and all(type(v) is int and v in (0,1) for v in f),'field')
        initial=[0,0,0]
        n.extend([['constant',2],['read',0],['constant',0],['compare',3,4],['write',0,1],
                  ['read',1],['constant',4],['select',5,8,0],['affine',7,5,0],['combine',10,9],
                  ['gather',11,STEPS],['select',5,0,12],['write',1,13],['gather',13,f],
                  ['read',2],['write',2,15]])
        ref=16
        if kind!='edge':
            initial.append(0)
            n.append(['read',3])
            ref=18
            if kind=='run':
                initial.append(4)
                n.extend([['read',4],['compare',9,19],['select',20,18,16],['write',4,9]])
                ref=21
            pending=16 if kind=='lag' else ref
            n.extend([['select',5,15,pending],['write',3,len(n)]])
        n.extend([['compare',ref,15],['select',len(n),1,2]])
    return canonical(dict(initial=initial,nodes=n,out=len(n)-1))


def parse(raw):
    if type(raw) is str:
        raw=raw.encode()
    check(type(raw) is bytes,'graph bytes')
    obj=json.loads(raw)
    n=obj['nodes']
    if len(n)==2:
        model=dict(kind='flat')
    elif len(n) in (5,6):
        model=dict(kind='key',direction=n[n[-2][2]][1])
    else:
        check(len(n) in (20,23,27),'graph length')
        mode={20:'edge',27:'run',23:'lag' if n[19][-1]==16 else 'start'}[len(n)]
        model=dict(kind=mode,field=n[15][-1])
    check(encode(model)==raw,'template')
    units=len(n)+sum(len(op[2]) for op in n if op[0]=='gather')
    check(units<=65536 and len(n)<=256 and len(obj['initial'])<=32,'limits')
    return model,dict(nodes=len(n),cells=len(obj['initial']),units=units,bytes=len(raw),
                      hash=sha(raw))


def execute(raw,paths):
    # Only evaluated on templates above. Writes go to the next tick.
    parse(raw)
    graph=json.loads(raw)
    memory=graph['initial']
    data=np.array(paths,dtype=np.int64)
    out=[]
    tables={i:np.array(v,np.int64) for i,(op,*a) in enumerate(graph['nodes'])
            if op=='gather' for v in [a[1]]}
    for item in data.T:
        nxt=memory.copy()
        v=[]
        for i,(op,*a) in enumerate(graph['nodes']):
            if op=='input':
                z=item
            elif op=='constant':
                z=a[0]
            elif op=='read':
                z=memory[a[0]]
            elif op=='write':
                nxt[a[0]]=v[a[1]]
                z=None
            elif op=='compare':
                z=v[a[0]]==v[a[1]]
            elif op=='select':
                z=np.where(v[a[0]],v[a[1]],v[a[2]])
            elif op=='combine':
                z=v[a[0]]+v[a[1]]
            elif op=='affine':
                z=v[a[0]]*a[1]+a[2]
            else:
                check(op=='gather','opcode')
                idx=v[a[0]]
                check(np.all((0<=idx)&(idx<len(tables[i]))),'address')
                z=tables[i][idx]
            v.append(z)
        memory=nxt
        out.append(np.broadcast_to(v[graph['out']],item.shape))
    return np.asarray(out[1:]).T
