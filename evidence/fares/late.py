"""Start from one 16-order graph. Change only later evidence or reopening rules."""
import sys
import numpy as np
from . import fit,port,host,buy,grade,search,guided
from .records import (FIRST,measure,total,canonical,digest,require,read,archive,eligible)

START=FIRST+2000


def words(h):
    r=np.random.default_rng([81399,h])
    x=[w[:]for w in port.OPEN]
    for i in range(2,32):
        name='pairs'if i<16 else ('wide','dense','star','pairs')[i%4]
        w=buy.shaped(r.permutation(24),name)
        if i in (16,19,24,31):
            w=[1]*8
        x.append(w)
    return x


def order(x,reply):
    log,y=[],[]
    for j,w in enumerate(x):
        port.order(j,w)
        log.append(dict(n=j,forecast=-8 if sum(y)<0 else 8,before=digest(canonical([x[:j],y,w]))))
        y.append(reply(w,j))
    return dict(x=x,y=y,events=log,moves=len(x)*26,sha=digest(canonical([x,y])))


def tape(g,k):
    x=words(g-START)
    y=host.meter(host.device(g,k),host.noise(g))
    primary,c=measure(order,x,y)
    constant,d=measure(order,x[:16]+[[3]*8 for _ in range(16)],y)
    require(primary['y'][:16]==constant['y'][:16],'history')
    return dict(g=g,k=k,primary=dict(primary,cost=c,ok=eligible(c)),
                neutral=dict(constant,cost=d,ok=eligible(d)))


def alter(t,name):
    q=t['neutral'if name=='neutral'else 'primary']
    x,y=q['x'][:],q['y'][:]
    if name=='replay':
        x,y=x[:16]*2,y[:16]*2
    if name=='mutate':
        y[-1]=(-1 if min(y)<0 else 1)*((abs(y[-1])+4)%9)
    return dict(q,x=x,y=y,sha=digest(canonical([x,y])))


def generate(h,x,y,old=b''):
    a,e,_,meta=guided.hypotheses(h,x,y,guided.SETTINGS['guide'])
    if old:
        b=np.frombuffer(old,'u1').reshape(-1,26)[24:]
        if len(b):
            v=(search.simulate(b,x)!=np.abs(y)).sum(1)
            e=np.r_[e,v]
            a=np.vstack([a,b])
            meta.update(errors=e.tolist(),proposals=a.tobytes().hex(),
                        ticks=meta['ticks']+len(b)*np.size(x))
        meta['initial']=digest(old)
    return guided.score(a,e,meta)


def refit(h,t,n,old=b''):
    x,y=t['x'][:n],t['y'][:n]
    (s,w),c=measure(generate,h,x,y,old)
    return fit.package(s,w,c,digest(canonical([x,y])))


def updated(fitted,extra):
    return dict(fitted,cost=total(fitted['cost'],extra))


def unit(t):
    g,k=t['g'],t['k']
    h=g-START
    base=t['primary']
    goals=host.goals(g,k)
    checkpoint=refit(h,base,16)
    prev=grade.one(base,checkpoint,16,goals)
    old=bytes.fromhex(checkpoint['work']['proposals'])
    rows={}
    for n in (24,32):
        arms={}
        for name in ['frozen','reopen','fresh','replay','neutral']+(['mutate','suppress']if n==32 else []):
            q=alter(t,name)
            if name=='frozen':
                code=checkpoint
            elif name=='suppress':
                code=rows[24]['reopen']['body']
            elif name=='fresh':
                code=refit(h,q,n)
            else:
                code=updated(refit(h,q,n,old),checkpoint['cost'])
            marks=grade.one(q,code,n,goals)
            arms[name]=dict(body=code,marks=marks,exposed=n if name!='replay'else 16,
                            requests=n if name!='replay'else 16,
                            represented=16 if name=='frozen'else 24 if name=='suppress'else n)
        rows[n]=arms
    changed=rows[32]['mutate']['body']
    final=rows[32]['reopen']['body']
    require(changed['prefix']!=final['prefix'] and
            changed['work']['tensors']!=final['work']['tensors'],'final reply')
    return dict(g=g,k=k,checkpoint=checkpoint,first=prev,rows=rows,sha=base['sha'])


if __name__=='__main__':
    archive('delay',tape,start=START)
    tapes=read('delay',START)
    for g in range(START,START+8):
        a,b=[tapes[g,k]['primary']for k in ('Issue','Extend')]
        require(a['x']==b['x'] and a['y'][:16]==b['y'][:16] and a['y'][16]!=b['y'][16],
                'first evidence')
    archive('late',lambda g,k:unit(tapes[g,k]),start=START)
