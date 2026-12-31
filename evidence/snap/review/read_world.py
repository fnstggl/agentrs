"""Independent pointer, focus and display arithmetic and observation protocol."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np

FIRST=1215200
KINDS=('Default','Invert','Shift','Nearest','Capture')
CASES=[(g,k) for g in range(FIRST,FIRST+8)for k in KINDS]
D01=[8,0,[]]
OPEN=[[0]*4,[1,16,17,0]]
HERE=Path(__file__).resolve().parents[1]


def require(cond,why='readback mismatch'):
    if not cond:
        raise ValueError(why)


def binary(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(obj):
    return hashlib.sha256(obj if type(obj) is bytes else binary(obj)).hexdigest()


def archive(folder,stage):
    data=json.loads(gzip.decompress((folder/(stage+'.json.gz')).read_bytes()))
    require([(a['g'],a['k']) for a in data]==CASES,'membership')
    return data


def eligible(*bills):
    for b in bills:
        require(set(b)=={'cpu','wall','kib'} and type(b['kib']) is int and b['kib']>0)
        require(all(math.isfinite(b[k]) and b[k]>=0 for k in ('cpu','wall')))
    return sum(b['cpu'] for b in bills)<=5 and max(b['kib'] for b in bills)<=512*1024


def distance(a,b):
    return (a%16-b%16)**2+(a//16-b//16)**2


def fields(s):
    require(type(s) is list and len(s)==3,'profile')
    threshold,credit,handles=s
    require(type(threshold)is int and type(credit)is int and type(handles)is list)
    require(0<=threshold<=15 and 0<=credit<=16)
    if threshold>0:
        require(credit==0 and not handles)
        return
    require(1<=len(handles)<=8 and handles[0]==[0,0])
    prev=-1
    for slot in handles:
        require(type(slot)is list and len(slot)==2 and all(type(v)is int for v in slot))
        q,color=slot
        require(prev<q<256 and color in (0,1))
        prev=q
    return np.array(handles,dtype='i8').T


def draw(g):
    r=np.random.default_rng(g)
    b=int(r.choice([4,5,6,7,9,10,11,12]))
    rev=int(r.integers(2))
    points=[]
    while len(points)<7:
        v=int(r.integers(256))
        if distance(0,v)>=16 and all(distance(p,v)>=9 for p in points):
            points.append(v)
    colors=r.permutation([0,0,0,1,1,1,1]).tolist()
    return b,rev,[[0,0]]+[[p,c]for p,c in zip(points,colors)]


def world(g,k):
    require(k in KINDS)
    if k in KINDS[:2]:
        return D01,int(k=='Invert')
    b,rev,handles=draw(g)
    return ([b,0,[]] if k=='Shift' else [0,16*int(k=='Capture'),sorted(handles)]),rev


def noise(g):
    return np.random.default_rng([45370,g]).random((32,4))<.05


def goals(g):
    rng=np.random.default_rng([45371,g])
    jump=rng.integers(256,size=(128,12))
    seq=[rng.integers(16,size=(128,2))]
    for v in rng.integers(-3,4,size=(128,11,2)).transpose(1,0,2):
        seq.append(np.clip(seq[-1]+v,0,15))
    walk=np.stack(seq,axis=1)
    return [jump,walk[:,:,0]+16*walk[:,:,1]]


def commands(words):
    x=np.asarray(words)
    require(x.dtype.kind in 'iu' and x.ndim==2 and len(x)>0 and 1<=x.shape[1]<=12)
    require(0<=x.min() and x.max()<=255)
    return x.astype('i8',copy=False)


def signal(s,words):
    data=fields(s)
    x=commands(words)
    if s[0]:
        return (x%16>=s[0]).astype('i8'),np.zeros_like(x)
    slots,bits=data
    state=np.zeros(len(x),dtype=int)
    history=[]
    cost=distance(x[:,:,None],slots)
    for i,score in enumerate(cost.transpose(1,0,2)):
        score[np.arange(len(x)),state]-=s[1]
        state=score.argmin(1)
        history.append(state)
    path=np.stack(history,axis=1)
    return bits[path],path


def scalar(s,word):
    """Literal tuple minimization. Focus always names a position."""
    fields(s)
    prior=0
    out=[]
    for v in word:
        require(type(v)is int and v in range(256))
        y,x=divmod(v,16)
        if s[0]:
            out.append(int(x>=s[0]))
            continue
        def score(slot):
            row,col=divmod(slot[0],16)
            d=(x-col)**2+(y-row)**2
            return d-(s[1] if slot[0]==prior else 0),slot[0]
        prior,color=min(s[2],key=score)
        out.append(color)
    return out


def fit(z,y):
    a,b=np.ravel(z),np.ravel(y)
    require(len(a)==len(b)>0 and a.dtype.kind in 'iub' and b.dtype.kind in 'iub')
    require(np.isin(a,[0,1]).all() and np.isin(b,[0,1]).all())
    return int(np.count_nonzero(a!=b)*2>len(b))


def quality(actual,target):
    hit=np.ravel(actual)==np.ravel(target)
    require(hit.shape==(3072,))
    counts=[int(z.sum())for z in np.split(hit,2)]
    return counts,int(hit.sum()),float(hit.sum()/len(hit))
