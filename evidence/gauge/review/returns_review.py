"""New analog inputs, frozen inference, token normalization and held losses."""
from itertools import product
import hashlib
import json
import math
import numpy as np
import torch
from torch.nn import functional as F

STEPS=tuple(product(range(4),range(3),range(2),range(3)))
ANCHORS=np.array([[32]*8,[33]*8],np.int16)
SHAPES={'inputs':((100,32,8),'int16'),'replies':((100,32,8),'int8'),
        'weights':((100,9,2,3),'int16'),'features':((100,72,67),'float32'),
        'mask':((100,72),'bool'),'loss':((100,72,2),'float64')}
HEADS=np.asarray(list(product([.4,.5,.6],[.34,-.34])))
# Logistic identity for the public integer response curve.
u=64/(1+np.exp(-np.arange(-3072,3073)/256))-32
CURVE=np.copysign(np.floor(np.abs(u)+.5),u).astype('i2')
CODES=np.concatenate([np.eye(max(s)+1)[list(s)] for s in zip(*STEPS)],axis=1)
PATTERNS=np.array([[1]*8,[0]*8,[3]*8,[2]*8,[1,0]*4,[3,2]*4,
    [5,0]*4,[5,1]*4,[5,2]*4,[5,3]*4,[4,1,3,2,5,0,2,3],
    [5,5,0,0,0,1,1,1],[4,0,2,3,3,5,1,2],[0,1,3,5,3,2,0,1],
    [2,4,1,1,3,3,3,3],[3,5,0,0,2,2,2,2]])


def expect(result,why):
    if not result:
        raise ValueError(str(why))


def sha(obj):
    if isinstance(obj,np.ndarray):
        obj=obj.tobytes()
    if not isinstance(obj,bytes):
        obj=json.dumps(obj,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
    return hashlib.sha256(obj).hexdigest()


def digest(params):
    return sha(b''.join(name.encode()+params[name].tobytes() for name in sorted(params)))


def schedule(group,batch):
    rng=np.random.default_rng([1198001,900+group,batch])
    dims=100,32,8
    x=rng.integers(36,size=dims,dtype=np.int16)
    ids=np.argsort(rng.random((100,4,8)),axis=2).reshape(100,32,1)
    tags=rng.integers(4,size=dims)
    chosen=np.where(rng.random(dims)<.19,8,ids)
    x[::2]=((chosen*4)+tags)[::2]
    coin=np.random.default_rng([734905,group,batch])
    connector=np.argsort(coin.random((50,3,8)),axis=2).reshape(50,24)[:,:22]
    patterns=PATTERNS[coin.integers(16,size=connector.shape)]
    x[1::2,2:24]=patterns+np.where(patterns<4,connector[:,:,None]*4,28)
    x[:,:2]=ANCHORS
    x[:,24:]=coin.integers(36,size=(100,8,8),dtype=np.int16)
    return x


def answers(x,group,batch):
    rng=np.random.default_rng([1198002,900+group,batch])
    signs=rng.choice([-1.,1.],(100,9))
    gains=signs*rng.uniform(.29,.94,size=signs.shape)
    gains[:,8]=.81
    gains[::5,:]=.81
    a=rng.uniform(.39,.61,100)
    b=rng.choice([-1.,1.],100)*rng.uniform(.30,.37,100)
    kind=rng.integers(4,size=100)
    carry=rng.uniform(.34,.92,100)*(kind!=0)
    cross=rng.uniform(-.4,.4,100)*(kind==2)
    strength=rng.uniform(.35,.68,100)
    change=rng.uniform(.36,.93,100)
    u=rng.random(x.shape)
    old=0.
    result=np.empty(x.shape,dtype='i1')
    for i in range(x.shape[-1]):
        token=x[:,:,i]
        q=gains[np.arange(100)[:,None],token//4]*np.where(token%2,1.,-1.)
        special=(kind[:,None]==3)&(token%4>=2)
        regular=q+(carry[:,None]+q*cross[:,None])*old
        gated=(strength[:,None]+q*change[:,None])*old
        old=np.maximum(-1,np.minimum(1,np.where(special,gated,regular)))
        result[:,:,i]=(u[:,:,i]<a[:,None]+old*b[:,None])
    return result


def load_prior(root,group,training):
    d=root/'prior'/f'live-{group}'
    with np.load(d/'10000.npz',allow_pickle=False) as v:
        values={k:v[k] for k in v.files}
    h=digest(values)
    rec=training[group]
    expect(h==rec['hashes']['10000']==rec['records'][-1]['weight']==(d/'10000.sha').read_text(),
           'live snapshot')
    return h,{k:torch.from_numpy(v) for k,v in values.items()}


def reports(x,y):
    # Aggregate each measured within-reset neighborhood by input slot.
    def shift(v,d):
        dst=np.roll(v,d,axis=2)
        if d>0:
            dst[:,:,:d]=0
        else:
            dst[:,:,d:]=0
        return dst
    side=np.where(y[:,1].sum(-1)>y[:,0].sum(-1),1,-1)[:,None,None]
    v=side*(2*y-1)
    slot=x//2
    direction=np.where(x%2,1,-1)
    p=shift(v,1)
    q=shift(v,-1)
    back=shift(v,2)
    fwd=shift(v,-2)
    same=(x//4==shift(x//4,1))&(p!=0)
    code=direction*shift(direction,1)*same
    values=[v*direction,v,direction,direction*v*p,direction*v*q,direction*p,direction*q,p*v,
            v*q,back*direction,fwd*direction,p*q,back*v*direction,v*back,v*fwd*direction,
            same,code,code*v*direction,code*v*p,shift(slot%2,1)*direction*v,np.ones_like(v)]
    offset=slot+np.arange(len(x))[:,None,None]*18
    agg=[np.bincount(offset.ravel(),w.ravel(),minlength=len(x)*18) for w in values]
    f=torch.tensor(np.column_stack(agg),dtype=torch.float32).reshape(len(x),18,-1)
    n=f[:,:,20:]
    aux=torch.tensor([[i%2,int(i>=16)] for i in range(18)],dtype=torch.float32)[None]
    return torch.cat([f[:,:,:20]/torch.sqrt(n+1),torch.log1p(n),aux.expand(len(x),18,2)],2)


def frozen(params,x,y):
    def lin(name,data,both=''):
        return F.linear(data,params[name+'.weight'+both],params[name+'.bias'+both])
    old=F.silu(lin('embed',reports(x,y)))
    for _ in range(2):
        attention=lin('query',old)@lin('key',old).transpose(1,2)/math.sqrt(48)
        msg=torch.softmax(attention,2)@lin('message',old)
        t=torch.cat([old[:,torch.arange(18)^1],msg],dim=2)
        xh=lin('mix',t.reshape(-1,96),'_ih')
        hidden=old.reshape(-1,48)
        gates=lin('mix',hidden,'_hh')
        r,u,c=gates.chunk(3,dim=-1)
        ir,iu,ic=xh.chunk(3,dim=-1)
        r.add_(ir).sigmoid_()
        u.add_(iu).sigmoid_()
        c.mul_(r).add_(ic).tanh_()
        old=(u*(hidden-c)+c).reshape(len(x),18,48)
    final=torch.tanh(lin('out',old)/2)*32
    q=(torch.sign(final)*torch.floor(torch.abs(final)+.5)).numpy()
    return q.astype('i2').reshape(len(x),9,2,3)


def half(t):
    return np.where(t<0,-((1-t)//2),(t+1)//2)


def variants(raw):
    d,b,c=raw.transpose(3,0,1,2)
    d=d*np.where(d[:,8,0]<0,-1,1).astype('i2')[:,None,None]
    two=lambda v:np.repeat(v[...,None],2,axis=2)
    choices=(d,two(d[:,:,0]),two(half(d.sum(2))),np.full_like(d,18))
    feedback=(b,half(b),0*b)
    result=np.empty((len(raw),72,9,2,3),dtype='i2')
    for n,(j,h,k,r) in enumerate(STEPS):
        drive=choices[j]
        out=result[:,n]
        out[...,0]=drive
        if k:
            out[:,:,1,0]=0
        out[...,1]=feedback[h]
        out[...,2]=c if r==0 else 0
        if r==2:
            out[:,:,1,2]=half(drive[:,:,0])
    first=np.empty((len(raw),72),dtype='i4')
    for j,task in enumerate(result):
        seen={}
        for i,v in enumerate(task):
            first[j,i]=seen.setdefault(v.tobytes(),i)
    return result.reshape(len(raw),72,18,3),first


def simulate(bank,x):
    # Precompile each input symbol's affine map once per altered graph.
    n,d=bank.shape[:2]
    coeff=bank.reshape(-1,18,3)
    sg=np.tile([-1,1],18).astype('i2')
    short=np.arange(36)//2
    intercept=(32*coeff[:,short,0]*sg+3072).ravel()
    slope=(coeff[:,short,1]+sg*coeff[:,short,2]).ravel()
    bases=np.arange(len(coeff),dtype='i4').reshape(n,d,1)*36
    state=np.zeros((n,d,x.shape[1]),'i2')
    values=[]
    for j in range(x.shape[-1]):
        addr=bases+x[:,None,:,j]
        state=CURVE[intercept[addr]+slope[addr]*state]
        values.append(state)
    return np.stack(values,axis=-1)


def calibrate(z,y):
    # A single joint histogram of answer and emitted state.
    n,d=z.shape[:2]
    idx=z.astype('i4')+32+65*y[:,None].astype('i4')
    idx+=np.arange(n*d,dtype='i4').reshape(n,d,1,1)*130
    stats=np.bincount(idx.ravel(),minlength=n*d*130).reshape(-1,130)
    p=HEADS[:,0]+(np.arange(-32,33)[:,None]/32)*HEADS[:,1]
    l=stats@np.log(np.vstack([1-p,p]))
    best=np.max(l,axis=1,keepdims=True)
    f=np.exp(l-best)
    norm=f.sum(1,keepdims=True)
    coeff=(f/norm)@HEADS
    logp=(best+np.log(norm/6))/np.prod(y.shape[1:])
    return coeff.reshape(n,d,2),logp.reshape(n,d)


def byte_calibration(z,y):
    # Reproduce only the production floating summation convention for
    # near-zero directional features and bytes. Keep the independent
    # concatenated histogram path above for all heads and all returns.
    b,d=z.shape[:2]
    index=(z.astype('i4')+32)+65*np.arange(b*d,dtype='i4').reshape(b,d,1,1)
    lit=np.broadcast_to(y[:,None],index.shape).astype(bool)
    def hist(v):
        return np.bincount(v,minlength=b*d*65).astype('f8').reshape(b,d,65)
    p=HEADS[:,0]+(np.arange(-32,33)[:,None]/32)*HEADS[:,1]
    log=hist(index[lit])@np.log(p)+hist(index[~lit])@np.log1p(-p)
    peak=log.max(axis=-1,keepdims=True)
    w=np.exp(log-peak)
    t=w.sum(-1,keepdims=True)
    return (w/t)@HEADS,((peak+np.log(t/6))/np.prod(y.shape[1:]))[:,:,0]


def exact_sign(z,y):
    vals=[]
    for a,b in product([640,800,960],[17,-17]):
        p=a+b*z
        vals.append(math.prod(np.where(y,p,1600-p).ravel().tolist()))
    diff=sum(vals[::2])-sum(vals[1::2])
    return (1 if diff>0 else -1 if diff<0 else 0)


def estimate(head,z):
    return head[...,0,None,None]+(head[...,1,None,None]/32)*z


def fields(bank,mask,x,y,z,head,ll):
    def mean(a):
        return a.mean((2,3))
    def prev(a):
        out=np.roll(a,1,axis=-1)
        out[...,0]=0
        return out
    sig=2*(x[:,None]%2)-1
    fmt=x[:,None]%4>=2
    p=estimate(head,z)
    flip=np.where(head[:,:,1]<0,-1,1)
    residue=y[:,None]-p
    delta=p-p[:,:1]
    height=z/32.
    old=prev(height)
    paired=residue*prev(residue)
    lag=old*residue
    v=[ll,ll-ll[:,:1],head[:,:,0],abs(head[:,:,1]),mean(residue**2),mean(abs(residue)),
       mean(paired),flip*mean(lag),flip*mean(residue*sig),mean(lag*sig),mean(abs(delta)),
       mean(abs(height)),mean(z==0),mean((z!=0)&(old==0)),(bank!=0).mean((2,3)),
       mean(delta**2),mean((p-.5)**2),mean((height-old)**2)]
    for region in (fmt,~fmt):
        v.extend((mean(region*residue**2),mean(region*lag)*flip,mean(region*paired),
                  mean(region*abs(delta)),mean(region*abs(height)),mean(region*lag*sig)))
    for side,c in product(range(2),range(3)):
        co=bank[:,:,side::2,c]/16
        v.extend([co.mean(2),abs(co).mean(2),co.std(2)])
    same=np.diff(x//4,axis=2)==0
    samebit=np.diff(x%2,axis=2)==0
    info=[fmt[:,0],same,samebit,x>=32,y,(np.diff(y,axis=2)==0)==samebit,mask]
    for i in info:
        v.append(np.broadcast_to(i.reshape(len(x),-1).mean(1,keepdims=True),ll.shape))
    return np.concatenate([np.stack(v,axis=-1),np.broadcast_to(CODES,(*ll.shape,12))],axis=-1).astype('f4')


def evaluate(raw,x,y,counts=None):
    bank,first=variants(raw)
    mask=first==np.arange(len(STEPS))
    all_states=simulate(bank,x)
    horizon=all_states[:,:,24:]
    outputs=[]
    for n in (16,24):
        h,ll=calibrate(all_states[:,:,:n],y[:,:n])
        if n==16:
            hz,lz=byte_calibration(all_states[:,:,:n],y[:,:n])
            expect(np.max(abs(h-hz))<3.e-13 and np.max(abs(ll-lz))<3.e-13,'calibration parity')
            if counts is not None:
                disagreements=(h[:,:,1]<0)!=(hz[:,:,1]<0)
                counts['alternate_sign']+=int(disagreements.sum())
                counts['alternate_sign_active']+=int((mask&disagreements).sum())
                close=np.abs(hz[:,:,1])<1.e-12
                expect(not np.any(disagreements&~close),'unstable non-small sign')
                for case,edit in zip(*np.nonzero(close),strict=True):
                    sign=exact_sign(all_states[case,edit,:n],y[case,:n])
                    counts['near_zero']+=1
                    counts['exact_zero']+=int(sign==0)
                    counts['exact_zero_active']+=int(sign==0 and mask[case,edit])
                    counts['negative_zero_active']+=int(sign==0 and mask[case,edit] and hz[case,edit,1]<0)
                    counts['exact_disagreement_active']+=int(sign!=0 and mask[case,edit] and
                                                             (sign<0)!=(hz[case,edit,1]<0))
            feat=fields(bank,mask,x[:,:n],y[:,:n],all_states[:,:,:n],hz,lz)
        diff=estimate(h,horizon)-y[:,None,24:]
        outputs.append(np.mean(diff*diff,axis=(2,3)))
    return first,feat,np.stack(outputs,axis=2)
