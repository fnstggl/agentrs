"""Separate four-record workflow arithmetic, calibration and D01 layout."""
import gzip,json
from hashlib import sha256
from itertools import product
from pathlib import Path
import numpy as np
from lab.graph import Program
from lab.integer_batch import run as batch

ROOT=Path(__file__).resolve().parents[1]
FIRST=974400
RULES=('Keep','Code','Alias','Restart','Thread')
BUYERS=('plain','permute','isolate')
BRIEF=('spec','raw','sha','nodes','charge','bytes','cells')
IDENTITY=[0,1,2,3]*6
TABLE=tuple(v>>j & 3 for v in range(256) for j in (0,2,4,6))


def check(ok,message):
    if not ok:
        raise ValueError(message)


def pack(data):
    return json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sig(x):
    return sha256(x if isinstance(x,bytes) else pack(x)).hexdigest()


def read(root,prefix):
    raw=gzip.decompress((root/(prefix+'.json.gz')).read_bytes())
    data=json.loads(raw)
    check(pack(data)==raw and [(z['g'],z['k']) for z in data]==
          list(product(range(FIRST,FIRST+8),RULES)),('membership',prefix))
    return data


def eligible(cost):
    check(set(cost)=={'cpu','wall','kib'} and type(cost['kib']) is int and
          cost['kib']>0 and all(np.isfinite(cost[w]) and cost[w]>=0 for w in ('cpu','wall')),
          'cost')
    return cost['cpu']<=5 and cost['kib']<=512*1024


def total(*fees):
    for z in fees:
        eligible(z)
    return dict(cpu=sum(z['cpu'] for z in fees),wall=sum(z['wall'] for z in fees),
                kib=max(z['kib'] for z in fees))


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def source(g,k):
    check(FIRST<=g<FIRST+8 and k in RULES,'source')
    gen=rng(g)
    word=gen.integers(6,size=18).tolist()
    j=int(gen.integers(6))
    h=int(gen.integers(4))
    if k in RULES[:2]:
        return [0,[]],int(k=='Code')
    return [int(k=='Thread'),[j] if k=='Alias' else word],h


def goals(g):
    check(FIRST<=g<FIRST+8,'group')
    gen=rng(g+100000)
    roots=gen.integers(4,size=(256,4))
    cells=gen.integers(4,size=(256,4,6,4))
    cells[:128]=np.argsort(gen.random((128,4,6,4)),axis=3)
    return np.dstack((roots,cells.reshape(256,4,24)))


def validate(spec):
    check(type(spec) is list and len(spec)==2 and type(spec[0]) is int and spec[0] in (-1,0,1)
          and type(spec[1]) is list and len(spec[1]) in {-1:(0,),0:(0,1,18),1:(18,)}[spec[0]]
          and all(type(f) is int and 0<=f<6 for f in spec[1]),'law')


def trials(x):
    v=np.array(x)
    check(v.ndim==3 and v.shape[1:]==(2,25) and v.dtype.kind=='i' and
          np.all((0<=v)&(v<4)),'paid pages')
    shifted=v.copy()
    shifted[:,:,0]=(shifted[:,:,0]+1)&3
    return np.stack((v,shifted),axis=1).reshape(-1,2,25)


def trajectory(spec,pages):
    validate(spec)
    check(pages.ndim==3 and pages.shape[2]==25 and pages.dtype.kind=='i' and
          np.all((0<=pages)&(pages<4)),'histories')
    n,p=pages.shape[:2]
    if spec[0]==-1:
        return np.zeros((n,p),dtype=int)
    # Compose all page functions as maps before traversing the page sequence.
    columns=pages[:,:,1:].reshape(-1,6,4)
    rows=np.arange(n*p)[:,None]
    h=np.broadcast_to(np.arange(4),(n*p,4))
    for f in spec[1]:
        h=columns[rows,f,h]
    maps=h.reshape(n,p,4)
    out=np.empty((n,p),int)
    for j in range(p):
        start=out[:,j-1] if spec[0] and j else pages[:,j,0]
        out[:,j]=maps[np.arange(n),j,start]
    return out


def head(f,y):
    delta=(np.asarray(y)-np.asarray(f))%4
    levels=np.bincount(delta.ravel(),minlength=4)
    j=int(np.argmax(levels))
    return j,int(levels[j])


def forecast(spec,x):
    return trajectory(spec,trials(x))[:,-1].reshape(-1,2)


def inputs(pages):
    out=np.empty((*pages.shape[:2],7),int)
    for f in range(6):
        code=np.zeros(pages.shape[:2],int)
        for i in reversed(range(4)):
            code=(code<<2)+pages[:,:,1+4*f+i]
        out[:,:,f]=code
    out[:,:,6]=pages[:,:,0]
    return out.reshape(len(pages),-1)


def encode(spec):
    validate(spec)
    chained,fields=spec
    ops=[]
    shared={}
    def op(*v):
        if v not in shared:
            shared[v]=len(ops)
            ops.append(v)
        return shared[v]
    def literal(k):
        return op('constant',k)
    x=op('input')
    result=literal(0) if chained==-1 else x
    cells=0
    if fields:
        phase=op('read',0)
        op('write',0,op('gather',phase,(1,2,3,4,5,6,0)))
        last=op('compare',phase,literal(6))
        cells=1
        address={}
        for a in sorted(set(fields)):
            condition=op('compare',phase,literal(a))
            old=op('read',cells)
            op('write',cells,op('select',condition,x,old))
            address[a]=old
            cells+=1
        result=op('select',last,x,literal(0))
        if chained:
            ready=op('read',cells+1)
            test=op('compare',ready,literal(1))
            cursor=op('read',cells)
            result=op('select',test,cursor,result)
        for f in fields:
            row=op('affine',address[f],4,0)
            result=op('gather',op('combine',row,result),TABLE)
        if chained:
            op('write',cells,op('select',last,result,cursor))
            op('write',cells+1,op('select',last,literal(1),ready))
            cells+=2
    charge=len(ops)+sum(len(z[2]) for z in ops if z[0]=='gather')
    raw=pack(dict(nodes=ops,initial=[0]*cells,out=result))
    return dict(spec=spec,raw=raw.decode(),sha=sig(raw),bytes=len(raw),nodes=len(ops),
                cells=cells,charge=charge)


def execute(item,blocks,stats):
    check(all(item[k]==v for k,v in encode(item['spec']).items()),'release bytes')
    vm=Program.load(item['raw'])
    check(vm.dump()==item['raw'],'round trip')
    out=[]
    for pages in blocks:
        words=inputs(pages)
        expected=trajectory(item['spec'],pages)
        emitted=batch(vm,words)[:,6::7]
        check(np.array_equal(expected,emitted),'interpreter')
        ix=int(item['sha'][:4],16)%len(words)
        check(vm.run(words[ix].tolist())[6::7]==expected[ix].tolist(),'scalar')
        stats.update(scalar=1,tokens=words.size,page_outputs=emitted.size)
        out.append(emitted[:,-1])
    stats.update(executions=1)
    return out
