"""Independent quorum simulator, paid transcript seals and unprivileged input tests."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np

L=12
FULL=(1<<L)-1
KINDS=('Keep','Code','Once','Relay','Lag')
FIRST=1061200
ORDER=[(g,k) for g in range(FIRST,FIRST+8) for k in KINDS]
ONES=np.fromiter((i.bit_count() for i in range(FULL+1)),dtype='i2')
POWERS=1<<np.arange(12)


def require(b,reason='mismatch'):
    if not b:
        raise ValueError(reason)


def pack(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(obj if type(obj) is bytes else pack(obj)).hexdigest()


def archive(root,name):
    rows=json.loads(gzip.decompress((root/(name+'.json.gz')).read_bytes()))
    require([(t['g'],t['k']) for t in rows]==ORDER,'cohort')
    return rows


def eligible(*bills):
    for b in bills:
        require(type(b['kib']) is int and b['kib']>0)
        require(all(math.isfinite(b[k]) and b[k]>=0 for k in ('cpu','wall')))
    return sum(b['cpu'] for b in bills)<=5 and max(b['kib'] for b in bills)<=524288


def check(spec):
    require(type(spec) is list and len(spec)==2 and type(spec[0]) is int and spec[0] in range(4))
    law,lines=spec
    require(type(lines) is list and len(lines)==(12 if law else 0))
    for j,v in enumerate(lines):
        require(type(v) is list and len(v)==3 and len(set(v))==3 and j not in v)
        require(all(type(a) is int and 0<=a<12 for a in v))


def world(g,k):
    if k in KINDS[:2]:
        return [0,[]],int(k=='Code')
    r=np.random.default_rng(g)
    rows=[]
    for i in range(12):
        choices=np.delete(np.arange(12),i)
        rows.append(r.choice(choices,size=3,replace=False).tolist())
    return [KINDS.index(k)-1,rows],int(r.integers(2))


def goals(g):
    r=np.random.default_rng([614251,g])
    return [(n,r.integers(4096,size=128)) for n in (3,5)]


def verify_masks(x):
    require(type(x) is list and all(type(m) is int and 0<=m<=FULL for m in x))


def inputs(x,n):
    a=np.asarray(x)
    require(a.ndim==1 and a.dtype.kind in 'iu' and a.min()>=0 and a.max()<=FULL)
    require(type(n) is int and 1<=n<=5)
    return np.column_stack([a&63,(a>>6)|64,np.full((len(a),n),128,'i8')])


def trace(spec,masks,n):
    check(spec)
    law,rows=spec
    start=np.asarray(masks,dtype='i8')
    prev=curr=(start[:,None]>>np.arange(12))&1
    out=[start]
    if law:
        a,b,c=np.transpose(rows)
    for tick in range(n):
        if law and (tick==0 or law!=1):
            next_state=((prev if law==3 else curr)[:,a]+curr[:,b]+curr[:,c])>=2
            prev,curr=curr,next_state.astype('i8')
        out.append(curr@POWERS)
    return np.array(out).T


def scalar(spec,mask,n):
    check(spec)
    law,rows=spec
    before=now=mask
    for _ in range(n if law>1 else min(n,law)):
        nxt=0
        for q,(a,b,c) in enumerate(rows):
            first=(before if law==3 else now)>>a&1
            second,third=now>>b&1,now>>c&1
            nxt|=((first&second)|(first&third)|(second&third))<<q
        before,now=now,nxt
    return now


def head(z,y):
    err=int(ONES[np.asarray(z)[:len(y)]^np.asarray(y)].sum())
    losses=[err,12*len(y)-err]
    return int(losses[1]<losses[0]),losses


def different(first,second):
    a=np.arange(4096)
    p,q=trace(first,a,5),trace(second,a,5)
    require(np.array_equal(p[:,2],q[:,2]))
    for k in (3,5):
        require(all(scalar(first,int(m),k)==p[m,k] and scalar(second,int(m),k)==q[m,k]
                    for m in range(0,4096,31)))
    for v in (p,q):
        require(np.array_equal(v[::-1],v^FULL))
    stats={}
    for k in (1,2,3,5):
        bits=ONES[p[:,k]^q[:,k]]
        pos=np.flatnonzero(bits)
        stats[k]=[int(bits.sum()),len(pos),None if not len(pos) else
                  [int(pos[0]),int(p[pos[0],k]),int(q[pos[0],k])]]
    return stats


def twins():
    # Sites 0,1,2 have identical first-pulse responses. The two current
    # inputs of site 6 agree on pulse two, masking its delayed choice.
    p=[[3,4,5],[3,4,5],[5,3,4],[6,7,8],[6,7,8],[9,10,11],[0,1,2],
       [4,6,3],[4,6,3],[8,7,6],[8,7,6],[8,7,6]]
    q=p[:6]+[[2,0,1]]+p[7:]
    return [3,p],[3,q]


if __name__=='__main__':
    print(json.dumps(different(*twins()),indent=2,sort_keys=True))
