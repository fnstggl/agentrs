"""Bipolar transducer, goals and exact integer expansion. No production imports."""
import json
import hashlib
from itertools import product
import gzip
import math
import numpy as np

LAW=('Keep','Invert','Rebind','Window','Motion')
BUYERS=('uniform','pulse','feedback','design')
OPEN=[[0]*8,[0]*7+[4096]]
BASE=[[0,0,[4]*12],[0,0,[4,-4]*6]]
CHARS=np.array([[0]*12]+[[2*int(bit)-1 for bit in f'{i:012b}'[::-1]] for i in range(4096)],dtype=np.int64)


def check(condition,issue):
    if not condition:
        raise ValueError(str(issue))


def canonical(x):
    return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def sha(x):
    return hashlib.sha256(x if type(x) is bytes else canonical(x)).hexdigest()


def load(root,name,start=611300):
    buf=gzip.decompress((root/(name+'.json.gz')).read_bytes())
    rows=json.loads(buf)
    check(canonical(rows)==buf and [(v['g'],v['k']) for v in rows]==list(
        product(range(start,start+8),LAW)),('archive membership',name))
    return rows


def fee(d):
    check(set(d)=={'cpu','wall','kib'} and all(v>=0 and math.isfinite(v) for v in d.values())
          and type(d['kib']) is int and d['kib']>0,'cost')
    return d['cpu']<=5 and d['kib']<=524288


def bill(*fees):
    for c in fees:
        fee(c)
    return dict(wall=sum(c['wall'] for c in fees),cpu=sum(c['cpu'] for c in fees),
                kib=max(c['kib'] for c in fees))


def price(n):
    return dict(moves=n*(2+2*8),readings=n*8,settings=n*8*12,payloads=n*16,
                resets=n,requests=n)


def generator(seed):
    return np.random.Generator(np.random.PCG64(seed))


def device(g,k):
    rng=generator(g)
    w=rng.integers(-8,9,24).reshape(2,12).tolist()
    delays=rng.choice(4,size=2,replace=False)+1
    a,c=rng.uniform(.65,1.35,size=2)
    b=rng.uniform(-240,240)
    sign=1-2*int(rng.integers(2))
    if k in LAW[:2]:
        sign=(-1)**int(k=='Invert')
        spec=BASE
    else:
        pair={'Rebind':(0,0),'Window':(1,1),'Motion':(2,3)}[k]
        spec=[[m,int(d) if m else 0,u] for m,d,u in zip(pair,delays,w)]
    return spec,sign*np.array([b,a,c])


def goals(g):
    r=generator(g+2000000)
    x=r.integers(1,4097,(128,16))
    for i,row in enumerate(r.random((64,15)),64):
        for j,coin in enumerate(row,1):
            if coin<.7:
                x[i,j]=x[i,j-1] if coin<.4 else 4097-x[i,j-1]
    return x


def emissions(spec,tokens):
    x=CHARS[np.asarray(tokens)]
    outputs=[]
    for kind,d,w in spec:
        signal=x@w
        delayed=np.roll(signal,d,axis=1)
        delayed[:,:d]=0
        value=signal**2
        if kind:
            value=value+delayed**2
        if kind in (2,3):
            value=value+(2 if kind==3 else -2)*signal*delayed
        outputs.append(value)
    return np.stack(outputs,-1)


def expected(spec,head,x):
    f=emissions(spec,x)
    return (head[0]+head[1]*f[...,0])+head[2]*f[...,1]


def layout(spec,edit=None):
    check(edit in (None,'cut','sham'),'intervention')
    check(type(spec) is list and len(spec)==2,'two outputs')
    for mode,delay,w in spec:
        check(type(mode) is int and mode in range(4) and type(delay) is int and
              (delay in range(1,5) if mode else delay==0) and len(w)==12 and
              all(type(k) is int and -8<=k<=8 for k in w),'branch')
    nodes=[]
    addresses={}
    data=[]
    def add(tag,*args):
        signature=(tag,*args)
        if tag!='write' and signature in addresses:
            return addresses[signature]
        j=len(nodes)
        addresses[signature]=j
        nodes.append([tag,*args])
        return j
    def cell():
        slot=len(data)
        data.append(0)
        return slot
    def literal(v):
        return add('constant',v)
    def plus(p,q):
        return add('combine',p,q)
    def scaled(p,factor):
        return add('affine',p,factor,0)
    def square(p,h):
        return add('gather',plus(p,literal(h)),tuple(x**2 for x in range(-h,h+1)))
    def set_next(i,yes,no):
        add('write',i,add('select',final,yes,no))
    inp=add('input')
    final=add('compare',add('gather',inp,tuple(i//65 for i in range(130))),literal(1))
    projections=[]
    for j in range(12):
        table=tuple((1 if (i%65-1)>>(j%6)&1 else -1) if i%65 and i//65==j//6 else 0
                    for i in range(130))
        projections.append(add('gather',inp,table))
    terms=[]
    pending=edit
    for mode,lag,w in spec:
        half=literal(0)
        for val,b in zip(projections,w):
            half=plus(half,scaled(val,b))
        partial=cell()
        set_next(partial,literal(0),half)
        now=plus(half,add('read',partial))
        value=square(now,96) if mode<2 else now
        prev=value
        for _ in range(lag):
            address=cell()
            old=add('read',address)
            set_next(address,prev,old)
            prev=old
        if mode and pending:
            prev=scaled(prev,int(pending=='sham'))
            pending=None
        if mode==1:
            value=plus(value,prev)
        if mode>=2:
            value=square(plus(value,scaled(prev,(-1 if mode==2 else 1))),192)
        terms.append(value)
    return dict(initial=data,nodes=nodes,out=plus(terms[0],scaled(terms[1],40000)))


def validate(z,edit=None):
    expected=layout(z['sp'],edit)
    buf=canonical(expected)
    check(z['raw'].encode()==buf and len(buf)<=1_000_000 and z['sha']==sha(buf),'canonical D01')
    graph=json.loads(buf)
    count=len(graph['nodes'])
    width=len(graph['initial'])
    work=count+sum(len(q[2]) for q in graph['nodes'] if q[0]=='gather')
    check([count,width,work]==[z['nodes'],z['cells'],z['work']] and
          0<count<=256 and width<=32 and work<=65536,'resource envelope')
    return graph


def packet(tokens):
    x=np.asarray(tokens)
    check(x.ndim==2 and x.dtype.kind=='i' and 0<len(x) and 1<=x.shape[1]<=2048 and
          x.min()>=0 and x.max()<=4096,'integer frames')
    upper,lower=np.divmod(x-1,64)
    words=np.empty((len(x),2*x.shape[1]),dtype=np.int64)
    words[:,0::2]=np.where(x>0,1+lower,0)
    words[:,1::2]=upper+66
    return words


def execute(graph,tokens):
    # Called only on checked layouts, whose arithmetic is bounded analytically.
    # The two half-frame ticks remain distinct, including pending latch writes.
    words=packet(tokens)
    cells=list(graph['initial'])
    ops=[(q[0],q[1:] if q[0]!='gather' else (q[1],np.asarray(q[2],dtype='int64')))
         for q in graph['nodes']]
    result=np.empty((len(words),words.shape[1]//2),dtype=np.int64)
    for i,x in enumerate(words.T):
        v=[]
        next_cells=cells.copy()
        for tag,args in ops:
            if tag=='input':
                val=x
            elif tag=='read':
                val=cells[args[0]]
            elif tag=='write':
                next_cells[args[0]]=v[args[1]]
                val=None
            elif tag=='affine':
                val=v[args[0]]*args[1]+args[2]
            elif tag=='constant':
                val=args[0]
            elif tag=='combine':
                val=v[args[0]]+v[args[1]]
            elif tag=='select':
                val=np.where(v[args[0]],v[args[1]],v[args[2]])
            elif tag=='compare':
                val=v[args[0]]==v[args[1]]
            else:
                check(tag=='gather','instruction')
                val=args[1][v[args[0]]]
            v.append(val)
        cells=next_cells
        if i&1:
            result[:,i//2]=v[graph['out']]
    high,low=np.divmod(result,40000)
    check(min(high.min(),low.min())>=0 and max(high.max(),low.max())<=36864,'packed feature')
    return np.stack((low,high),-1)


def replay(z,x,goal,edit=None):
    graph=validate(z,edit)
    # Zero-pad to the longer word only after each paid order, and discard the padding.
    joined=np.vstack([np.pad(x,((0,0),(0,goal.shape[1]-len(x[0])))),goal])
    zpair=execute(graph,joined)
    check(np.array_equal(zpair,emissions(effective(z['sp'],edit),joined)),'integer transition')
    return np.ascontiguousarray(zpair[:len(x),:len(x[0])]),zpair[len(x):]


def effective(sp,edit):
    specs=list(sp)
    if edit=='cut':
        for i,(mode,_,w) in enumerate(sp):
            if mode!=0:
                specs[i]=[0,0,w]
                break
    return specs
