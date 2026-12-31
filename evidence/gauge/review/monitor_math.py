"""Reference integer calculations and explicit transition readback for Gauge."""
import hashlib
import json
import gzip
import math
from pathlib import Path
from functools import lru_cache
from itertools import product
import numpy as np

G=(-4,-2,2,4)
L=('Keep','Invert','Rewire','Filter','Flux')
S=(('memoryless',0),('current',3),('current',4),('flux',3),('flux',4))
H=tuple(product((640,800,960),(17,-17)))
GRID=np.array([(u/1600,v/50) for u,v in H])
TAPE=['uniform','cycle','info']


def check(ok,why):
    if not ok:
        raise ValueError(str(why))


def canon(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes) else canon(x)).hexdigest()


def archive(path,name):
    raw=gzip.decompress((Path(path)/(name+'.json.gz')).read_bytes())
    v=json.loads(raw)
    check(canon(v)==raw,'encoding')
    check([(q['g'],q['k']) for q in v]==list(product(range(478100,478108),L)),'order')
    return v


def cost(d,cap=math.inf):
    check(set(d)=={'cpu','kib','wall'} and all(x>=0 and math.isfinite(x) for x in d.values())
          and type(d['kib']) is int and d['kib']>0,'cost fields')
    return d['cpu']<=cap and d['kib']<=524288


def design(index,gains):
    mode,r=S[index]
    return dict(r=r,mode=mode,gains=list(gains))


def generator(g,k):
    rng=np.random.default_rng(g)
    gains=[G[j] for j in rng.integers(4,size=8)]
    h=int(rng.integers(2))
    a=40+10*int(rng.integers(3))
    b=34*(-1)**int(rng.integers(2))
    if k in L[:2]:
        gains=[4]*8
        b=34 if k==L[0] else -34
    i=0 if k in L[:3] else (1 if k==L[3] else 3)+h
    return design(i,gains),a,b


def nearest(n,d):
    q,r=divmod(abs(n),d)
    return (-1 if n<0 else 1)*(q+(2*r>=d))


def transition(z,r,e,change):
    # Integrate the hidden pair. r=0 and no change gives the memoryless case.
    mass=moment=0
    for old,new in product((-1,1),repeat=2):
        t=(32+old*z)*(5+r*old*new)*(5+e*(old*new if change else new))
        mass+=t
        moment+=new*t
    return nearest(32*moment,mass)


@lru_cache(None)
def states():
    return np.array([[[[transition(z,r,e,mode=='flux' and f) for e in range(-4,5)]
                       for z in range(-32,33)] for f in range(2)] for mode,r in S])


def specification(v):
    check(set(v)=={'mode','r','gains'} and type(v['r']) is int and len(v['gains'])==8
          and all(type(g) is int and -4<=g<=4 for g in v['gains']),'specification')
    idx=S.index((v['mode'],v['r']))
    sig=np.repeat(v['gains']+[4],4)*np.tile([-1,1],18)
    return states()[idx].transpose(1,0,2)[:,np.arange(36)//2%2,sig+4]


def trace(table,words):
    x=np.asarray(words)
    state=np.zeros(len(x),dtype=np.int64)
    values=[]
    for tick in x.T:
        state=table[state+32,tick]
        values.append(state)
    return np.stack(values,axis=1)


@lru_cache(None)
def lookup(r):
    return [nearest(5*z*(r+e),25+r*e) for z in range(-32,33) for e in range(-4,5)]


@lru_cache(None)
def assimilation():
    return [nearest(32*(5*u+160*e),800+e*u) for u in range(-128,129) for e in range(-4,5)]


def expected(v):
    gains=v['gains']+[4]
    signal=[gains[j//4]*(-1)**(1-j%2) for j in range(36)]
    ns=[['input'],['gather',0,signal]]
    r=v['r']
    if not r:
        ns.extend([['affine',1,1,4],['gather',2,[nearest(32*e,5) for e in range(-4,5)]]])
        return dict(initial=[],nodes=ns,out=3)
    ns.extend([['read',0],['affine',2,r,0],['affine',3,9,1156],['combine',4,1],
               ['gather',5,assimilation()]])
    if v['mode']=='flux':
        ns.extend([['affine',2,9,292],['combine',7,1],['gather',8,lookup(r)],
                   ['gather',0,[j//2%2 for j in range(36)]],['constant',1],
                   ['compare',10,11],['select',12,9,6]])
    out=len(ns)-1
    ns.append(['write',0,out])
    return dict(initial=[0],nodes=ns,out=out)


def vm(entry):
    v=entry['spec']
    want=specification(v)
    raw=entry['raw'].encode()
    check(sha(raw)==entry['sha'] and raw==canon(expected(v)),'program seal')
    src=json.loads(raw)
    nodes=src['nodes']
    units=len(nodes)+sum(len(o[2]) for o in nodes if o[0]=='gather')
    check((entry['nodes'],entry['cells'],entry['units'])==(len(nodes),len(src['initial']),units)
        and len(nodes)<=256 and len(src['initial'])<=32 and units<=65536,'VM charge')
    ops=[]
    writes=[]
    # Evaluate all 2340 distinct input-state pairs in one vector pass.
    for opcode,*args in nodes:
        if opcode=='input':
            q=np.arange(36)[None,:]
        elif opcode=='constant':
            q=args[0]
        elif opcode=='read':
            q=np.arange(-32,33)[:,None]
        elif opcode=='write':
            writes.append(ops[args[1]])
            q=None
        elif opcode=='combine':
            q=ops[args[0]]+ops[args[1]]
        elif opcode=='affine':
            q=ops[args[0]]*args[1]+args[2]
        elif opcode=='select':
            q=np.where(*(ops[i] for i in args))
        elif opcode=='compare':
            q=ops[args[0]]==ops[args[1]]
        elif opcode=='gather':
            j=ops[args[0]]
            check(j.min()>=0 and j.max()<len(args[1]),'gather')
            q=np.asarray(args[1])[j]
        else:
            raise ValueError('opcode')
        ops.append(q)
    t=np.broadcast_to(ops[src['out']],(65,36))
    check(np.array_equal(t,want) and all(np.array_equal(t,w) for w in writes),'step')
    return t


def exact_head(z,bits):
    # All six likelihood numerators have common denominator 1600**n.
    z=np.asarray(z).ravel()
    bits=np.asarray(bits).ravel()
    check(len(z)==len(bits),'head shape')
    nums=[]
    for a,b in H:
        p=a+b*z
        nums.append(math.prod(np.where(bits,p,1600-p).tolist()))
    den=sum(nums)
    v=sum(n*a for n,(a,b) in zip(nums,H))
    s=sum(n*b for n,(a,b) in zip(nums,H))
    lik=[math.log(n)-len(z)*math.log(1600) for n in nums]
    return (v,s,den),[n/den for n in nums],lik


def calibration(z,bits,row):
    (v,s,den),wt,ll=exact_head(z,bits)
    ref=[v/(den*1600),s/(den*50)]
    check(np.allclose(row['head'],ref,rtol=0,atol=1.e-12) and
          np.allclose(row['weights'],wt,rtol=0,atol=1.e-12) and
          np.allclose(row['ll'],ll,rtol=0,atol=2.e-12),'exact head')
    # In addition reproduce the floating evaluation to the archived last bit.
    p=GRID[:,0,None]+(GRID[:,1,None]/32)*z.reshape(-1)
    logs=np.where(np.asarray(bits).reshape(-1),p,1-p)
    l=np.log(logs).sum(axis=1)
    w=np.exp(l-np.max(l))
    w=w/np.sum(w)
    head=w@GRID
    check((head.tolist(),w.tolist(),l.tolist())==(row['head'],row['weights'],row['ll']),'float head')
    return head,(v,s,den)


def seal(z):
    return sha(z.astype('i1').tobytes())


def score(train,test,bits,z,a,b,row,ready):
    (offset,slope),(v,s,den)=calibration(train,bits,row)
    target=(32*a+b*z)/3200
    p=offset+(slope/32)*test
    loss=np.abs(target-p)
    calibration_loss=np.abs(target-(offset+(slope/32)*z))
    graph_loss=np.abs(target-(32*a+b*test)/3200)
    ans=dict(probability_matches=int(np.sum(target==p)),exact=int(np.sum(test==z)),
        train=seal(train),test=seal(test),prediction=sha(p.tobytes()),ok=ready,
        q=1-float(loss.mean()) if ready else 0.,mse=float(np.square(loss).mean()),
        front=float(loss[:,:8].mean()),tail=float(loss[:,8:].mean()),
        true_state_q=1-float(calibration_loss.mean()),true_head_q=1-float(graph_loss.mean()))
    check(set(row)==set(ans)|{'head','weights','ll','artifact','cost'},'score fields')
    check(all(row[k]==v1 for k,v1 in ans.items()),['score',[k for k in ans if row[k]!=ans[k]]])
    cost(row['cost'])
    # Any rational equality implies an exact integer state target. Check per
    # unique program output rather than comparing thousands of large integers.
    count=0
    for val in np.unique(test).tolist():
        tgt,rem=divmod(2*(v+val*s)-32*a*den,b*den)
        if not rem:
            count+=int(np.sum((test==val)&(z==tgt)))
    return count
