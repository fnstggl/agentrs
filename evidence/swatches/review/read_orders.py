"""Independent order generation and inference from reports available before each script."""
from collections import Counter
import numpy as np
if __package__:
    from . import read_math as m
else:
    import read_math as m
check=m.check


def verify(t,stats):
    x,y=t['x'],t['y']
    check(x[:2]==m.OPEN and len(x)==len(y)==32 and
          all(len(row)==32 and all(type(v) is int and 0<=v<cap for v in row)
              for data,cap in ((x,64),(y,2)) for row in data),'purchase format')
    spec,h=m.device(t['g'],t['k'])
    check(t['sha']==m.sig([x,y]) and (m.simulate(spec,x)^h).tolist()==y,'receipts')
    check((t['orders'],t['moves'],t['keys'],t['replies'])==(32,1088,1024,1024)
          and m.eligible(t['cost'])==t['ok'],'charges')
    stats.update(tapes=1,orders=32,moves=1088,keys=1024,replies=1024,
                 cpu_buy=t['cost']['cpu'],late=int(not t['ok']))
    return spec,h


def observe(edges,x,y):
    run=0
    for j in range(1,32):
        if j-run<=2 and x[run]!=x[j]:
            edges[tuple(sorted((x[run],x[j])))]=int(y[j])
        if not y[j]:
            run=j


def chain(edges,counts,stream,settled):
    adj=[set() for _ in range(64)]
    for (a,b),v in edges.items():
        if v:
            adj[a].add(b)
            adj[b].add(a)
    pending={0:[],-1:[]}
    prefix=[]
    forecast={}
    if not settled:
        for a in range(64):
            for c in range(64):
                prior=edges.get(tuple(sorted((a,c))),-1)
                if a!=c and prior!=1 and adj[a]&adj[c]:
                    pending[prior].append((a,c))
        pool=pending[0] or pending[-1]
        if pool:
            a,c=pool[int(stream.integers(len(pool)))]
            b=min(adj[a]&adj[c])
            prefix=[a,b,b,c]
            forecast=dict(confirmed=bool(pending[0]),path=[a,b,c],
                          votes=[0 if pending[0] else -1,1])
    used=counts.copy()
    used[prefix]=1000000
    while len(prefix)<32:
        weights=used+.7*stream.random(64)
        for a in prefix[-2:]:
            weights+=np.array([2 if tuple(sorted((a,b))) in edges else 0 for b in range(64)])
        v=int(np.argmin(weights))
        prefix.append(v)
        used[v]=1000000
    return prefix,dict(observed=len(edges),forecast=forecast)


def replay(t,log,name,spec,h,stats):
    x,y=t['x'],t['y']
    trace={k:v for k,v in t.items() if k not in
           ('g','k','sha','moves','cost','ok','orders','keys','replies')}
    check(log['sha']==t['sha'] and log['trace']==m.sig(trace) and log['additional_moves']==0,
          'replay')
    m.eligible(log['cost'])
    stats.update(cpu_replay=log['cost']['cpu'])
    if name=='active':
        return
    r=m.rng(152091+t['g']-m.START if name=='plain' else 925801)
    counts=np.zeros(64,int)
    edges={}
    queried=set()
    settled=False
    for i,(w,a,event) in enumerate(zip(x,y,t['events'],strict=True)):
        work={}
        if i<2:
            choice=m.OPEN[i]
        elif name=='plain':
            choice=r.integers(64,size=32).tolist()
        elif name=='deck':
            choice=r.permutation(64)[:32].tolist()
        elif name in ('star','spread'):
            j=((i-2)*(17 if name=='spread' else 1))%64
            choice=[v for b in range(j+1,j+17) for v in (j,b%64)]
            queried.update(zip(choice[::2],choice[1::2]))
        else:
            check(name in ('chain','balanced'),'policy')
            choice,work=chain(edges,counts,r,settled)
        check(w==choice and event==dict(before=m.sig([x[:i],y[:i],choice]),work=work),'forecast')
        stats.update(seals=1)
        clean=np.asarray(a)^h
        if name in ('chain','balanced'):
            f=work.get('forecast')
            if f and f['confirmed']:
                settled=True
                stats.update(triangles=1)
                if spec[0]>=2:
                    check(clean[3]==f['votes'][spec[0]-2],'tool diagnostic')
                    stats.update(structural=1)
            if i>=2 or name=='chain':
                np.add.at(counts,w,1)
            observe(edges,w,clean)
            if spec[0]>=2:
                p=spec[1]
                check(all(v==m.NEAR[p[b],p[c]] for (b,c),v in edges.items()),'direct contacts')
        if name in ('star','spread') and i>=2 and spec[0]>=2:
            p=np.asarray(spec[1])
            check(np.array_equal(clean[1::2],m.NEAR[p[choice[0]],p[choice[1::2]]]),'stationary')
    if name in ('star','spread'):
        check(len(queried)==480 and len({v for w in x for v in w})==(46 if name=='star' else 64),'star reach')
    check(t['work']==dict(confirmed=settled),'order log')
