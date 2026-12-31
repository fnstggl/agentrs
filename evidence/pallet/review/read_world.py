"""Independent geometry, D01 lowering, paid interface and deployment reader."""
import gzip
import hashlib
from itertools import product
from pathlib import Path
import json
import math
import numpy as np
from lab.integer_batch import run
from lab.graph import Program


FIRST=1074800
LAWS=('Keep','Code','Slab','Relief','Keyed')
CASES=[(g,k) for g in range(FIRST,FIRST+8) for k in LAWS]
OPEN=[[4]*6,[0,8]*3]
BLOCK=[0,0,0,4,4,4,0,0]
BOTTOM=[list(a) for a in product((0,1,2),repeat=3) if min(a)==0]
SHIFTS=(-2,-1,0,1,2)


def require(v,reason='mismatch'):
    if not v:
        raise ValueError(reason)


def binary(v):
    return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(v):
    return hashlib.sha256(v if type(v) is bytes else binary(v)).hexdigest()


def archive(root,name):
    records=json.loads(gzip.decompress((root/(name+'.json.gz')).read_bytes()))
    require([(w['g'],w['k']) for w in records]==CASES,'membership')
    return records


def eligible(*bills):
    for b in bills:
        require(set(b)=={'cpu','wall','kib'} and type(b['kib']) is int and b['kib']>0)
        require(all(math.isfinite(b[k]) and b[k]>=0 for k in ('cpu','wall')))
    return sum(x['cpu'] for x in bills)<=5 and max(x['kib'] for x in bills)<=512*1024


def profiles(s):
    require(type(s) is list and len(s)==2)
    mode,rows=s
    require(type(mode) is int and mode in range(4))
    require(type(rows) is list and len(rows)==(11 if mode else 0))
    for v in rows:
        require(type(v) is list and len(v)==8 and all(type(x) is int for x in v))
        require(v[:3] in BOTTOM and min(v[3:6])>=3 and max(v[3:6])<=5)
        if mode==1:
            require(sum(v[:3])==0 and v[3]==v[4]==v[5])
        require(all(a in ((1,2) if mode==3 else (0,)) for a in v[-2:]))
    return [BLOCK]+(rows if rows else [BLOCK]*11)


def world(g,k):
    if k in LAWS[:2]:
        return [0,[]],int(k=='Code')
    r=np.random.default_rng(g)
    base=[BOTTOM[i] for i in r.integers(19,size=11)]
    top=r.integers(3,6,size=(11,3)).tolist()
    keys=r.integers(1,3,size=(11,2)).tolist()
    offset=int(r.integers(-2,3))
    if k=='Slab':
        return [1,[[0,0,0]+[max(t)]*3+[0,0] for t in top]],offset
    require(k in ('Relief','Keyed'))
    mode=2+int(k=='Keyed')
    return [mode,[base[j]+top[j]+(keys[j] if mode==3 else [0,0]) for j in range(11)]],offset


def reference(spec):
    rows=profiles(spec)
    if all(v==BLOCK for v in rows):
        return [0,[]]
    k=3 if any(v[6] for v in rows) else 2 if any(max(v[:3]) or len(set(v[3:6]))>1 for v in rows) else 1
    return [k,rows[1:]]


def goals(g):
    r=np.random.default_rng([726284,g])
    return [r.integers(120,size=(64,t)) for t in (12,16)]


def scalar(spec,word):
    rows=profiles(spec)
    h=[0]*7
    key=[0]*7
    answers=[]
    for cmd in word:
        require(type(cmd) is int and 0<=cmd<120)
        row=rows[cmd//10]
        cols=list(range(cmd%10//2,cmd%10//2+3))
        if cmd&1:
            cols.reverse()
        incoming=row[6]
        shift=max(h[c]-row[j]+int(bool(key[c] and incoming and key[c]!=incoming))
                  for j,c in enumerate(cols))
        require(shift>=0)
        for j,c in enumerate(cols):
            h[c]=shift+row[j+3]
            key[c]=row[7]
        answers.append((shift+max(row[3:6]),h.copy(),key.copy()))
    return answers


def simulate(spec,words):
    profile=np.asarray(profiles(spec))
    x=np.asarray(words)
    require(x.ndim==2 and x.dtype.kind in 'iu' and 1<=x.shape[1]<=16)
    require(len(x) and x.min()>=0 and x.max()<120)
    n=len(x)
    selected=np.arange(n)[:,None]
    h=np.zeros((n,7),int)
    keys=h.copy()
    history=[]
    state=[]
    for step,token in enumerate(x.T):
        which=token//10
        col=(token%10//2)[:,None]+np.arange(3)
        coords=np.where((token%2)[:,None]==0,np.arange(3),np.arange(2,-1,-1))
        b=profile[which[:,None],coords]
        t=profile[which[:,None],3+coords]
        under=keys[selected,col]
        incoming=profile[which,6,None]
        mismatch=(under*incoming==2)
        gap=h[selected,col]-b+mismatch
        shift=gap.max(1)
        require((shift>=0).all() and (shift<=6*step).all())
        nxt=t+shift[:,None]
        require((nxt>h[selected,col]).all())
        h[selected,col]=nxt
        keys[selected,col]=profile[which,7,None]
        history.append(nxt.max(1))
        state.append(np.c_[h,keys] if spec[0]==3 else h.copy())
    return np.stack(history,1),np.stack(state,1)


def head(paid,actual):
    residual=np.asarray(actual)-paid[:len(actual)]
    hits=[int(np.count_nonzero(residual==s)) for s in SHIFTS]
    return SHIFTS[hits.index(max(hits))],hits


def lower(spec):
    table=profiles(spec)
    keyed=spec[0]==3
    nodes={}
    def op(*key):
        return nodes.setdefault(key,len(nodes))
    cmd=op('input')
    def choose(values):
        return op('gather',cmd,tuple(values))
    if keyed:
        incoming=choose(3*row[6] for row in table for _ in range(10))
        upper=choose(row[7] for row in table for _ in range(10))
    zero=op('constant',0)
    limit=zero
    later=[]
    # Encode the lift as lift+2. A known top of at least 3 makes
    # zero a unique sentinel outside the footprint.
    for j in range(7):
        heights=[]
        bases=[]
        for row in table:
            for left in range(5):
                for flip in (0,1):
                    a=j-left
                    if a in range(3):
                        b=2-a if flip else a
                        heights.append(row[3+b]-2)
                        bases.append(2-row[b])
                    else:
                        heights.append(0)
                        bases.append(0)
        height=choose(heights)
        skip=op('compare',height,zero)
        h=op('read',j)
        contact=op('combine',h,choose(bases))
        if keyed:
            key=op('read',j+7)
            bump=op('gather',op('combine',incoming,key),tuple(int(a*b==2) for a in range(3) for b in range(3)))
            op('write',j+7,op('select',skip,key,upper))
            contact=op('combine',contact,bump)
        needed=op('select',skip,zero,contact)
        index=op('combine',needed,op('affine',limit,-1,100))
        limit=op('combine',limit,op('gather',index,tuple([0]*100+list(range(101)))))
        later.append((skip,height,h))
    for j,(outside,height,h) in enumerate(later):
        op('write',j,op('select',outside,h,op('combine',limit,height)))
    rise=choose(max(row[3:6])-2 for row in table for _ in range(10))
    goal=op('combine',limit,rise)
    state=[0]*(14 if keyed else 7)
    blob=binary(dict(nodes=list(nodes),initial=state,out=goal))
    charge=len(nodes)+sum(len(entry[2]) for entry in nodes if entry[0]=='gather')
    require(len(nodes)<=256 and charge<=65536 and len(state)<=32 and len(blob)<=10**6)
    return dict(s=spec,raw=blob.decode(),sha=sha(blob),nodes=len(nodes),cells=len(state),charge=charge,bytes=len(blob))


def machine(record):
    expect=lower(record['s'])
    require(all(record[k]==v for k,v in expect.items()),'artifact')
    vm=Program.load(record['raw'])
    require(vm.dump()==record['raw'])
    return vm


def execute(vm,s,x):
    y,states=simulate(s,x)
    require(np.array_equal(y,run(vm,x)),'trajectory')
    for i in {0,len(x)-1}:
        cells=vm.initial
        for j,cmd in enumerate(x[i]):
            cells,z=vm.step(cells,int(cmd))
            require(z==y[i,j] and list(cells)==states[i,j].tolist(),'exposed state')
    return y


def batch(vm,s,x,tests):
    words=[np.asarray(x),*tests]
    # Padding after the scored prefix cannot affect an earlier state.
    a=np.vstack([np.pad(w,((0,0),(0,16-w.shape[1]))) for w in words])
    y=execute(vm,s,a)
    n=len(x)
    return y[:n,:6],np.r_[y[n:n+64,:12].ravel(),y[n+64:].ravel()]
