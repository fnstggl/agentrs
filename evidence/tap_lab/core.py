"""Bit-parallel search. Each bit is a step, never a lookup of a word."""
from itertools import combinations
import json
import numpy as np

TAIL=1023
def check(x):
    if not x:
        raise ValueError('learner invariant')

def parts(max_width=5):
    return tuple((u,k) for n in range(1,max_width+1)
                 for u in combinations(range(8),n) for k in range(1,n+1))

FLAT=parts()
# Raw input 0..7 and synthesized register 8..15. Bind by delay.
# Do not require the earliest constituent to be the new register.
BRANCH=tuple((u,k) for n in (2,3) for u in combinations(range(16),n)
             if max(u)>=8 and (0 in u or 8 in u) for k in range(1,n+1))

def logic(xs,k):
    # Build a Boolean circuit for a threshold using descending updates.
    a=[np.uint32(0xffffffff)]+[np.uint32(0)]*k
    for i,x in enumerate(xs):
        for j in range(min(k,i+1),0,-1):
            a[j]=a[j]|(x&a[j-1])
    return a[k]

def signal(words,fragment):
    args,k=fragment
    return logic([words<<j for j in args],k)

def predict(graph,words):
    frag,outer=graph
    x=np.asarray(words,dtype=np.uint32)
    y=signal(x,frag)
    if outer:
        a,k=outer
        y=logic([(y if j>=8 else x)<<(j%8) for j in a],k)
    return (y>>14)&TAIL

def scalar_table(words):
    x=np.array(words,dtype=np.uint32)
    return np.stack([signal(x,p) for p in FLAT])

# Structure-of-arrays evaluator. A packed forecast table, not part of deployment.
def expand(x,m):
    a,b,c=indices
    v=np.concatenate((np.broadcast_to(x,m.shape)[:,None,:],m[:,None,:]),axis=1)
    r=(v[:,:,None,:]<<np.arange(8,dtype=np.uint32)[None,None,:,None]).reshape(len(m),16,-1)
    u,z,w=r[:,a],r[:,b],r[:,c]
    return np.where(threshold==1,u|z|w,np.where(threshold==2,(u&z)|(z&w)|(u&w),u&z&w))

# For two operands, duplicate the last for either max or min.
indices=np.array([(*p,p[-1])[:3] for p,k in BRANCH]).T
threshold=np.array([3 if len(p)==2 and k==2 else k for p,k in BRANCH])[None,:,None]

def classify(m,y):
    bad=np.bitwise_count(((m>>14)&TAIL)^np.asarray(y,dtype=np.uint32)).sum(axis=-1,dtype=np.int32)
    return np.minimum(bad,len(y)*10-bad),bad>len(y)*5

def deploy(graph,edit='live'):
    u,branch=graph
    nodes=[['input']]
    def add(*ops):
        nodes.append(list(ops))
        return len(nodes)-1
    taps=[0]+[add('read',i) for i in range(7)]
    for i in range(7):
        add('write',i,taps[i])
    def gate(v,values):
        ids,k=v
        h=values[ids[0]]
        for i in ids[1:]:
            h=add('combine',h,values[i])
        return add('gather',h,[int(j>=k) for j in range(len(ids)+1)])
    z=gate(u,taps)
    count=7
    if branch:
        root=0 if edit=='cut' else z
        if edit=='sham':
            root=add('affine',root,1,0)
        bank=[root]+[add('read',7+i) for i in range(7)]
        for i in range(7):
            add('write',7+i,bank[i])
        z=gate(branch,taps+bank)
        count=14
    elif edit=='cut':
        z=0
    elif edit=='sham':
        z=add('affine',z,1,0)
    return json.dumps(dict(initial=[0]*count,nodes=nodes,out=z),separators=(',',':'),sort_keys=True)

def fragment(words,y):
    l,_=classify(table(words),y)
    return FLAT[int(l.argmin())],int(l.min())

groups={}
for j,(u,k) in enumerate(FLAT):
    groups.setdefault((len(u),k),[]).append(j)
groups=[(jj,np.array([FLAT[j][0] for j in jj]).T,k) for (n,k),jj in groups.items()]
def table(words):
    x=np.asarray(words,dtype=np.uint32)
    r=x[None,:]<<np.arange(8,dtype=np.uint32)[:,None]
    out=np.empty((len(FLAT),len(words)),dtype=np.uint32)
    for jj,offsets,k in groups:
        out[jj]=logic([r[t] for t in offsets],k)
    return out
