"""Independent carousel simulator, byte builder and purchase reader."""
import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import numpy as np
from lab.graph import Program
from lab.integer_batch import run

FIRST=1046400
LAWS=('Keep','Code','Direct','Yield','Dwell')
ORDER=[(g,k) for g in range(FIRST,FIRST+8) for k in LAWS]
NAMES=('plain','pulse','pairs','mixed')
INITIAL=(0,2,4,6,8,10)
BASE=[1,-1,1,-1,1,-1,0]
OPEN=[[0]*5+[p] for p in (0,9)]


def require(value,msg='mismatch'):
    if not value:
        raise ValueError(msg)


def pack(data):
    return json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data if type(data) is bytes else pack(data)).hexdigest()


def archive(root,name):
    records=json.loads(gzip.decompress((root/(name+'.json.gz')).read_bytes()))
    require([(z['g'],z['k']) for z in records]==ORDER,'roster')
    return records


def eligible(*bills):
    for b in bills:
        require(set(b)=={'cpu','wall','kib'} and type(b['kib']) is int and b['kib']>0)
        require(all(math.isfinite(b[m]) and b[m]>=0 for m in ('cpu','wall')))
    return sum(b['cpu'] for b in bills)<=5 and max(b['kib'] for b in bills)<=512*1024


def device(g,k):
    if k in ('Keep','Code'):
        return [0,[BASE.copy() for _ in range(6)]],int(k=='Code')
    r=np.random.default_rng(g)
    return [LAWS.index(k)-2,r.integers(-1,2,(6,7)).tolist()],int(r.integers(7))


def jobs(g):
    r=np.random.default_rng([531274,g])
    pages=[]
    for length in (8,11):
        a=r.integers(8,size=(128,length))
        b=r.integers(13,size=(128,1))
        pages.append(np.hstack((a,b)))
    return pages


def valid(spec):
    require(type(spec) is list and len(spec)==2 and type(spec[0]) is int and spec[0] in range(3))
    require(type(spec[1]) is list and len(spec[1])==6)
    require(all(type(row) is list and len(row)==7 and
                all(type(v) is int and -1<=v<=1 for v in row) for row in spec[1]))


def step(state,delta,law):
    pos,old=state
    proposed=tuple((p+d*(1-b))%13 for p,d,b in zip(pos,delta,old))
    freq=Counter(proposed)
    hit=tuple(freq[p]>1 for p in proposed)
    if law==1:
        proposed=tuple(q if not h else p for p,q,h in zip(pos,proposed,hit))
    return proposed,tuple(int(law==2 and h and not b) for h,b in zip(hit,old))


def tokens(x):
    q=np.asarray(x)
    require(q.dtype.kind in 'iu' and q.ndim==2 and q.shape[1]>=2 and q.min()>=0)
    require(q[:,:-1].max()<8 and q[:,-1].max()<13)
    a=q[:,:-1].astype('i8')
    a[:,-1]|=q[:,-1].astype('i8')<<3
    return a


def trajectory(spec,x):
    valid(spec)
    op,binding=spec
    words=tokens(x)
    jump=np.vstack((np.zeros(6,int),np.array(binding).T))
    pos=np.tile(INITIAL,(len(words),1))
    held=np.zeros_like(pos,bool)
    values=[]
    states=[]
    for word in words.T:
        nxt=(pos+jump[word%8]*(~held))%13
        collisions=np.count_nonzero(nxt[:,:,None]==nxt[:,None,:],axis=2)>1
        pos=np.where(collisions,pos,nxt) if op==1 else nxt
        if op==2:
            held=~held & collisions
        states.append(np.hstack((pos,held)) if op==2 else pos)
        values.append(np.count_nonzero((pos-(word//8)[:,None])%13<4,axis=1))
    return np.stack(values,1),np.stack(states,1)


def graph(spec):
    valid(spec)
    store={}
    def node(kind,*args):
        k=(kind,*args)
        return store.setdefault(k,len(store))
    x=node('input')
    cmd=node('gather',x,tuple(range(8))*13)
    p=node('gather',x,tuple(13*i for i in range(13) for _ in range(8)))
    no=node('constant',0)
    yes=node('constant',1)
    mode,rows=spec
    old=[node('read',j) for j in range(6)]
    proposal=[]
    for j,rule in enumerate(rows):
        delta=node('gather',cmd,tuple([1]+[v+1 for v in rule]))
        if mode==2:
            ready=node('compare',node('read',6+j),yes)
            delta=node('select',ready,yes,delta)
        proposal.append(node('gather',node('combine',old[j],delta),(12,*range(13),0)))
    conflict=[no]*6
    if mode:
        for high in range(6):
            for low in range(high):
                same=node('compare',proposal[low],proposal[high])
                for seat in (low,high):
                    conflict[seat]=node('select',same,yes,conflict[seat])
    out=no
    window=tuple(int(j in ((i+d)%13 for d in range(4))) for i in range(13) for j in range(13))
    for j,c in enumerate(proposal):
        if mode==1:
            c=node('select',node('compare',conflict[j],yes),old[j],c)
        if mode==2:
            hit=node('select',node('compare',node('read',6+j),yes),no,conflict[j])
            node('write',6+j,hit)
        node('write',j,c)
        out=node('combine',out,node('gather',node('combine',c,p),window))
    return dict(initial=list(INITIAL)+[0]*(6 if mode==2 else 0),nodes=list(store),out=out)


def artifact(spec):
    g=graph(spec)
    raw=pack(g)
    charge=sum(1+(len(op[2]) if op[0]=='gather' else 0) for op in g['nodes'])
    require(len(g['nodes'])<=256 and len(g['initial'])<=32 and charge<=65536)
    return dict(raw=raw.decode(),spec=spec,sha=sha(raw),charge=charge,nodes=len(g['nodes']),
                cells=len(g['initial']),bytes=len(raw))


def machine(v):
    expected=artifact(v['spec'])
    require(all(v[k]==q for k,q in expected.items()),'bytecode or charge')
    vm=Program.load(v['raw'])
    require(vm.dump()==v['raw'])
    return vm


def exercise(vm,spec,x,scalar=True):
    words=tokens(x)
    expected,state=trajectory(spec,x)
    require(np.array_equal(run(vm,words),expected),'batch')
    if scalar:
        for i in {0,len(x)-1}:
            s=vm.initial
            for j,token in enumerate(words[i]):
                s,a=vm.step(s,int(token))
                require(a==expected[i,j] and list(s)==state[i,j].tolist(),'scalar')
    return expected[:,-1]


def fixed(name,g):
    seed=[824612,NAMES.index(name),g-FIRST]
    r=np.random.default_rng(seed)
    x=OPEN.copy()
    for i in range(30):
        p=int(r.integers(13))
        d=('pulse' if i<7 else 'pairs' if i<19 else 'plain') if name=='mixed' else name
        if d=='pulse':
            n=int(r.integers(1,6))
            a=[0]*(5-n)+[1+i%7]*n
        elif d=='pairs':
            low=1+i%6
            a=[0]*5
            while min(a)==max(a):
                a=r.integers(low,low+2,5).tolist()
        else:
            a=r.integers(8,size=5).tolist()
        x.append(a+[p])
    return x,seed


def verify(t,d,reference=False):
    x,y=t['x'],t['y']
    require(len(x)==len(y)==len(t['seals'])==32 and x[:2]==OPEN)
    require(all(type(r) is int and r in range(7) for r in y))
    require(all(type(w) is list and len(w)==6 and all(type(a) is int for a in w) for w in x))
    if d in NAMES:
        require((x,t['stream'])==fixed(d,t['g']) and t['events']==[],'fixed sequence')
    for n,w in enumerate(x):
        require(t['seals'][n]==sha([x[:n],y[:n],w]),'pre-reply seal')
    require(t['sha']==sha([x,y]))
    spec,c=device(t['g'],t['k'])
    values=trajectory(spec,x)[0][:,-1]
    require(((values+c)%7).tolist()==y and ((y[0]-2)%7)==c==((y[1]-1)%7))
    require([t[k] for k in ('moves','resets','broadcasts','sites','replies','extra_moves')]==[256,32,160,32,32,0])
    require(t['ok'] is eligible(t['cost']))
    eligible(t['replay'])
    if reference:
        vm=machine(artifact(spec))
        exercise(vm,spec,x)
        for page in jobs(t['g']):
            exercise(vm,spec,page)


def probe(root,d):
    rows=archive(root,'buy-'+d)
    colliding=Counter()
    for t in rows:
        verify(t,d,reference=True)
        if t['k'] in LAWS[2:]:
            spec,c=device(t['g'],t['k'])
            alt=[]
            for mode in range(3):
                y=trajectory([mode,spec[1]],t['x'])[0][:,-1]
                alt.append((y+c)%7)
            for a,b in ((0,1),(1,2),(0,2)):
                for n in (16,32):
                    colliding[f'{a}{b}-{n}']+=int(t['k']=='Direct' and np.array_equal(alt[a][:n],alt[b][:n]))
    return dict(units=len(rows),sha=sha([t['sha'] for t in rows]),same_law_counts=dict(colliding),
                ok=sum(t['ok'] for t in rows),maxcpu=max(t['cost']['cpu'] for t in rows),
                **{k:sum(t[k] for t in rows) for k in ('moves','resets','broadcasts','sites','replies','extra_moves')})


def args():
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+')
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    return p.parse_args()


if __name__=='__main__':
    a=args()
    print(json.dumps({d:probe(a.root,d) for d in a.names},indent=2,sort_keys=True))
