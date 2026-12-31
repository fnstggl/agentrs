"""Recompute interval filtering, retained visits, terminal votes and Active menus."""
from collections import Counter
from pathlib import Path
from functools import lru_cache
import argparse
import ctypes as C
import json
import os
import numpy as np
if __package__:
    from .read_world import FIRST,OPEN,archive,profiles,require,sha,simulate
    from .read_tape import FIXED,layout,verify
    from .read_deploy import conditional
else:
    from read_world import FIRST,OPEN,archive,profiles,require,sha,simulate
    from read_tape import FIXED,layout,verify
    from read_deploy import conditional


@lru_cache
def generator():
    f=C.CDLL(os.environ['PALLET_POOL_CHECK']).regenerate
    f.argtypes=[C.c_int]*4+[C.c_void_p]*4
    f.restype=C.c_int
    return f


def infer(x,y,stats,active=False):
    off=y[0][0]-4
    u=np.asarray(x,dtype='<i4',order='C')
    v=np.asarray(y,dtype='<i4',order='C')-off
    require(u.shape==v.shape==(len(x),6) and 13<=len(x)<=32)
    require(u.min()>=0 and u.max()<120 and v.min()>=3 and v.max()<=35)
    public=[0,[]]
    base=int(np.sum(simulate(public,u)[0]==v))
    w=dict(offset=off,base=base,direct=base==u.size)
    if w['direct']:
        stats['bypass']+=1
        return ([public],{}) if active else (public,dict(w,minimum=public))
    reps,steps=(16,10) if active else (32,16)
    logs=[]
    specs=[]
    hits=[]
    gaps=[]
    modes=[]
    canonical=[]
    cache={}
    for mode in (1,2,3):
        bill=np.zeros(18,'<i8')
        out=np.zeros((reps,89),'<i4')
        n=generator()(mode,len(x),reps,steps,u.ctypes.data,v.ctypes.data,
                      out.ctypes.data,bill.ctypes.data)
        require(n in (0,reps))
        s=bill.tolist()
        logs.append(dict(seed=695155+mode,reps=reps,steps=steps,counts=s[:12],tried=s[12],
                         passes=s[13],intervals=s[14],pruned=s[15],terms=s[16],edits=s[17],
                         loss=out[:n,0].tolist(),visits=sha(out[:n].tobytes())))
        stats.update(laws=1,pruned=s[15],terms=s[16],visits=n,empty=int(n==0))
        modes.append(n)
        for row in out[:n]:
            key=tuple(row[1:].tolist())
            model=[mode,row[1:].reshape(11,8).tolist()]
            if key not in cache:
                delta=np.abs(simulate(model,u)[0]-v)
                cache[key]=(int((delta==0).sum()),int(delta.sum()),conditional(model,x,v))
            h,e,l=cache[key]
            require(l==row[0],'local versus global objective')
            specs.append(model)
            canonical.append(key)
            hits.append(h)
            gaps.append(e)
    require(specs)
    best=max(hits)
    dedup={}
    for j,key in enumerate(canonical):
        if hits[j]==best:
            dedup.setdefault(key,j)
    indices=[dedup[k] for k in sorted(dedup)]
    rows=[specs[j] for j in indices]
    stats.update(distinct=len(cache),top=len(rows),tied=len(rows)>1)
    if active:
        return rows,dict(visits=sha(logs),tests=sum(a['intervals'] for a in logs),
                terms=sum(a['terms'] for a in logs),edits=sum(a['edits'] for a in logs),
                top=best,modes=modes)
    first=min(range(len(specs)),key=lambda i:(-hits[i],gaps[i]))
    context=np.random.default_rng(695160).integers(120,size=(80,14))
    pred=np.stack([simulate(m,context)[0] for m in rows]).astype('u1')
    scores=[int(np.count_nonzero(p==pred)) for p in pred]
    idx=indices[scores.index(max(scores))]
    stats.update(changed=int(idx!=first),different=int(specs[idx]!=specs[first]))
    return specs[idx],dict(w,runs=logs,minimum=specs[first],index=idx,first=first,
        equal=len(rows),hits=hits,gap=gaps,agreement=scores,synthetic=sha(pred.tobytes()))


def options(n):
    r=np.random.default_rng([665072,n])
    paths=np.array([[0,1,2,3,4,4],[0,2,4,3,2,1],[0,1,2,2,3,4],
                    [0,2,4,2,0,1],[0,0,1,1,2,2],[0,1,1,2,2,3]])
    parts=r.integers(1,12,(512,6))
    loc=paths[r.integers(6,size=512)]
    parts[:128]=r.integers(12,size=(128,6))
    loc[:64]=r.integers(5,size=(64,6))
    return 10*parts+2*loc+r.integers(2,size=loc.shape)


def rank(x,y,menu,stats):
    models,work=infer(x,y,stats,True)
    bank=np.asarray([profiles(s) for s in models],dtype='u1')
    pred=np.stack([simulate(m,menu)[0] for m in models]).astype('<i8')
    gain=np.zeros(len(menu),dtype='<i8')
    for j,m in enumerate(pred):
        gain+=2*(m!=pred[:j]).sum((0,2))
    i=int(gain.argmax())
    forecast=[int(np.bincount(p).argmax()+y[0][0]-4) for p in pred[:,i].T]
    return dict(work,count=len(models),index=i,forecast=forecast,disagreements=int(gain[i]),
        menu=sha(menu.tobytes()),proposals=sha(bank.tobytes()),logits=sha(gain.tobytes()),
        replies=sha(pred[:,i].tobytes()),before=sha([x,y,menu[i].tolist()]))


def replay(root,all_groups):
    output={}
    schedules=(*FIXED,'active','rival','bridge')
    for b in schedules:
        stats=Counter()
        digests=[]
        for t,p in zip(archive(root,'buy-'+b),archive(root,'base-'+b),strict=True):
            if not all_groups and t['g']!=FIRST:
                continue
            verify(t,b)
            for n,suffix in [(16,''),(32,'-cold')]:
                a=p['arms']['consensus'+suffix]
                s,w=infer(t['x'][:n],t['y'][:n],stats)
                require(s==a['s'] and w==a['work'],str((b,t['g'],t['k'],n)))
                stats['fits']+=1
                digests.append(sha([s,w]))
        output[b]=dict(stats=stats,digest=sha(digests))
    active=Counter()
    events=[]
    for t in archive(root,'buy-active'):
        verify(t,'active')
        x,y=t['x'],t['y']
        require(x[:13]==OPEN+layout()[:11] and len(t['events'])==32)
        z=simulate([0,[]],x[:13])[0]
        z[1:]+=y[0][0]-4
        require(t['events'][:13]==z.tolist())
        for j in range(13,32):
            menu=options(j)
            e=t['events'][j]
            i=e['index']
            require(0<=i<len(menu) and menu[i].tolist()==x[j])
            require(e['menu']==sha(menu.tobytes()) and e['before']==t['seals'][j])
            active['menus']+=1
            if not all_groups and t['g']!=FIRST:
                continue
            out=rank(x[:j],y[:j],menu,active)
            require(out==e,str((t['k'],j)))
            events.append(out)
            active['full']+=1
    output['purchase']=dict(stats=active,digest=sha(events))
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--all',action='store_true')
    a=p.parse_args()
    print(json.dumps(replay(a.root,a.all),sort_keys=True,indent=2))
