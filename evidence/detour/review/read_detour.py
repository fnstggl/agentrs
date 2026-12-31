"""Independent public arithmetic, typed programs and pre/post-page states."""
from collections import Counter
from itertools import product
from pathlib import Path
import gzip,json
import numpy as np
from itinerary.review import read_pages as common
from lab.graph import Program
from lab.integer_batch import run as batch

check=common.check
sig=common.sig
pack=common.pack
rng=common.rng
trials=common.trials
total=common.total
eligible=common.eligible
ROOT=Path(__file__).resolve().parents[1]
FIRST=984800
RULES=('Keep','Code','Alias','Stay','Return')
BLIND=('plain','permute','isolate')
PAIRS=tuple((a,b) for a,b in product(range(6),repeat=2) if a!=b)
IDENTITY=common.IDENTITY


def read(root,stem):
    raw=gzip.decompress((root/(stem+'.json.gz')).read_bytes())
    data=json.loads(raw)
    check(pack(data)==raw and [(r['g'],r['k']) for r in data]==
          list(product(range(FIRST,FIRST+8),RULES)),('members',stem))
    return data


def source(g,k):
    check(FIRST<=g<FIRST+8 and k in RULES,'group')
    gen=rng(g)
    sequence=gen.integers(30,size=9).tolist()
    f=int(gen.integers(6))
    h=int(gen.integers(4))
    if k in RULES[:2]:
        return [0,[]],int(k=='Code')
    return [int(k=='Return'),[f] if k=='Alias' else sequence],h


def goals(g):
    check(FIRST<=g<FIRST+8,'group')
    gen=rng(g+100000)
    roots=gen.integers(4,size=(256,4))
    links=gen.integers(4,size=(256,4,6,4))
    links[:128]=gen.random((128,4,6,4)).argsort(axis=3)
    return np.dstack((roots,links.reshape(256,4,24)))


def validate(spec):
    check(type(spec) is list and len(spec)==2 and type(spec[1]) is list,'syntax')
    if len(spec[1])<2:
        common.validate(spec)
        return
    check(type(spec[0]) is int and spec[0] in (0,1) and len(spec[1])==9 and
          all(type(c) is int and c in range(30) for c in spec[1]),'pair grammar')


def trajectory(spec,pages):
    """Compute four maps per page independently, then read at linked starts."""
    validate(spec)
    if len(spec[1])<2:
        return common.trajectory(spec,pages)
    check(pages.ndim==3 and pages.shape[2]==25 and pages.dtype.kind=='i' and
          np.all((0<=pages)&(pages<4)),'histories')
    back,seq=spec
    n,r=pages.shape[:2]
    table=pages[:,:,1:].reshape(n*r,6,4)
    rows=np.arange(n*r)[:,None]
    # low digit is cursor, high digit its predecessor on this page.
    pair=np.broadcast_to(5*np.arange(4),(n*r,4))
    for k in seq:
        a,b=PAIRS[k]
        at=pair&3
        candidate=table[rows,a,at]
        blocked=candidate==(pair>>2 if back else at)
        pair=4*at+np.where(blocked,table[rows,b,at],candidate)
    maps=(pair&3).reshape(n,r,4)
    z=np.empty((n,r),int)
    cursor=pages[:,0,0]
    for i in range(r):
        cursor=maps[np.arange(n),i,cursor]
        z[:,i]=cursor
    return z


def literal(spec,pages,persist=False):
    """Scalar backup using a different indexing convention."""
    test,word=spec
    if len(word)<2:
        return common.trajectory(spec,np.array([pages]))[0].tolist()
    ans=[]
    c=pages[0][0]
    prev=c
    for page in pages:
        if not persist:
            prev=c
        for obj in word:
            a,j=divmod(obj,5)
            v=page[1+c+4*a]
            if v==(prev if test else c):
                v=page[1+c+4*(j+(j>=a))]
            c,prev=v,c
        ans.append(c)
    return ans


def predict(spec,x):
    return trajectory(spec,trials(x))[:,-1].reshape(-1,2)


def encode(spec):
    validate(spec)
    back,seq=spec
    if len(seq)<2:
        return common.encode(spec)
    ops=[]
    lookup={}
    def op(*record):
        if record not in lookup:
            lookup[record]=len(ops)
            ops.append(record)
        return lookup[record]
    def num(n):
        return op('constant',n)
    token=op('input')
    clock=op('read',0)
    op('write',0,op('gather',clock,(1,2,3,4,5,6,0)))
    end=op('compare',clock,num(6))
    addresses={}
    used=sorted({j for a in seq for j in PAIRS[a]})
    for i,a in enumerate(used,1):
        when=op('compare',clock,num(a))
        memory=op('read',i)
        op('write',i,op('select',when,token,memory))
        addresses[a]=op('affine',memory,4,0)
    cell=len(used)+1
    root=op('select',end,token,num(0))
    active=op('read',cell+1)
    used_before=op('compare',active,num(1))
    prior=op('read',cell)
    prev=cur=op('select',used_before,prior,root)
    for k in seq:
        first,second=(op('gather',op('combine',addresses[f],cur),common.TABLE) for f in PAIRS[k])
        test=op('compare',first,prev if back else cur)
        prev,cur=cur,op('select',test,second,first)
    op('write',cell,op('select',end,cur,prior))
    op('write',cell+1,op('select',end,num(1),active))
    cost=len(ops)+sum(len(z[-1]) for z in ops if z[0]=='gather')
    raw=pack(dict(nodes=ops,out=cur,initial=[0]*(cell+2)))
    return dict(raw=raw.decode(),spec=spec,sha=sig(raw),charge=cost,
                nodes=len(ops),cells=cell+2,bytes=len(raw))


def execute(a,blocks,bill):
    check(all(a[k]==v for k,v in encode(a['spec']).items()),'serialized deployment')
    vm=Program.load(a['raw'])
    check(vm.dump()==a['raw'],'round trip')
    output=[]
    for pages in blocks:
        rows=common.inputs(pages)
        expected=trajectory(a['spec'],pages)
        observed=batch(vm,rows)[:,6::7]
        check(np.array_equal(observed,expected),'trace')
        index=int(a['sha'][:8],16)%len(rows)
        check(observed[index].tolist()==literal(a['spec'],pages[index].tolist())
              ==vm.run(rows[index].tolist())[6::7],'scalar')
        bill.update(scalar=1,tokens=rows.size,ends=observed.size)
        output.append(observed[:,-1])
    bill.update(executions=1)
    return output
