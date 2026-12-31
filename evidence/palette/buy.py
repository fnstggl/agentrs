"""Random edits, balanced coverage or binary partition of live rule sets."""
import sys
import numpy as np
from .records import FIRST,archive,require,digest,canonical,eligible,measure
from . import host,port,local

THIRD=[[0,0]]+[[49,j] for j in (63,199,248,9,18)]+[[8,0],[9,0]]


def editing(r):
    u=r.random((30,8))
    keys=r.integers(24,size=u.shape)
    v=r.integers(256,size=u.shape)
    words=[]
    for i in range(30):
        row=[]
        depth=0
        for j in range(8):
            val=u[i,j]
            cmd=int(keys[i,j])
            if .32<=val<.56 and depth<5:
                cmd+=24
                depth+=1
            elif val>=.56:
                if val<.78 and depth:
                    cmd=48
                    depth-=1
                else:
                    cmd=49
            row.append([cmd,int(v[i,j])])
        words.append(row)
    return words


def cover():
    r=np.random.default_rng(9511)
    options=[r.permutation(np.arange(1,256)).tolist() for j in range(24)]
    for j in [63,199,248,9,18]:
        options[0].remove(j)
    count=[1]*10+[0]*14
    schedule=[THIRD]
    for _ in range(29):
        order=[]
        for i in sorted(range(24),key=lambda j:count[j])[:8]:
            count[i]+=1
            order.append([i,options[i].pop()])
        schedule.append(order)
    return schedule


def play(ask,name,seed):
    if name=='active':
        from .review.active import active
        return active(ask)
    choices=editing(np.random.default_rng(seed)) if name=='editing' else cover()
    x,y,logs=[],[],[]
    for j in range(32):
        event={}
        if j<2:
            word=port.OPEN[j]
        elif name=='split' and j>=3:
            sets=local.supports(local.unpack(x,y))
            if sets:
                m=local.timing(sets)
                a=sets[m]
                order=sorted(range(24),key=lambda k:-len(a[k]))[:8]
                word=[[k,local.split(a[k])] for k in order]
                event=dict(mode=m,sizes=list(map(len,a)),keys=order,
                    counts=[int(local.TABLE[a[k],p].sum()) for k,p in word])
            else:
                word=choices[j-2]
        else:
            word=choices[j-2]
        x.append([p.copy() for p in word])
        logs.append(event)
        y.append(ask(word))
    return dict(x=x,y=y,events=logs,seed=seed if name=='editing' else None,
                work=dict(partitions=sum(len(z.get('keys',[])) for z in logs)))


def acquire(spec,h,name,seed):
    x,y=[],[]
    def ask(word):
        port.validate(word)
        require(len(x)<32 and (len(x)>=2 or word==port.OPEN[len(x)]),'purchase')
        x.append([v.copy() for v in word])
        y.append(host.response(spec,h,[word])[0].tolist())
        return y[-1].copy()
    a=play(ask,name,seed)
    require(len(x)==32 and x==a['x'] and y==a['y'],'archive')
    return dict(a,sha=digest(canonical([x,y])),moves=576,bits=2048,replies=256)


def run(name):
    def do(g,k):
        z,c=measure(acquire,*host.device(g,k),name,g-FIRST+465510)
        return dict(z,cost=c,g=g,k=k,ok=eligible(c))
    archive('buy-'+name,do)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
