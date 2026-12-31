"""Replay a deterministic sample of the optimized trajectories and hindsight reach."""
import argparse
from collections import Counter
import ctypes as C
from functools import lru_cache
import json
import os
from pathlib import Path
import numpy as np
if __package__:
    from .read_active import decode,divider,predictions,profiled
    from .read_world import HERE,FIRST,archive,eligible,goals,require,sha,signal,world
else:
    from read_active import decode,divider,predictions,profiled
    from read_world import HERE,FIRST,archive,eligible,goals,require,sha,signal,world


@lru_cache(None)
def library():
    dll=C.CDLL(os.environ['SNAP_TRAJECTORY_READ'])
    dll.replay.argtypes=[C.c_int]*5+[C.c_void_p]*5
    dll.replay.restype=None
    return dll


def paths():
    r=np.random.default_rng(456781)
    jump=r.integers(256,size=(32,12))
    z=r.integers(16,size=(32,2))
    track=[z[:,0]+16*z[:,1]]
    for move in r.integers(-3,4,size=(11,32,2)):
        z=np.minimum(15,np.maximum(0,z+move))
        track.append(z[:,0]+16*z[:,1])
    return np.vstack([jump,np.stack(track,axis=1)])


def regenerate(x,y,whole=False):
    trial,loss=divider(x,y)
    a,b=np.ascontiguousarray(x,dtype='<i4'),np.ascontiguousarray(y,dtype='<i4')
    require(a.shape==b.shape==(len(x),4) and 2<=len(x)<=32)
    require(a.min()>=0 and a.max()<256 and b.min()>=0 and b.max()<=1)
    stop=not whole and loss<=int(.05*a.size+3*np.sqrt(a.size*.05*.95))
    seed,chains,steps=(372454,48,1536)if whole else (372453,32,1024)
    count=1 if stop else 1+chains*2
    bank=np.zeros((count,18),dtype='<i4')
    losses=np.zeros(count,dtype='<i4')
    meter=np.zeros(2,dtype='<i4')
    bank[0,0]=trial[0]
    losses[0]=loss
    if count>1:
        library().replay(seed,int(whole),a.size,chains,steps,*(z.ctypes.data for z in
            (a,b,bank[1:],losses[1:],meter)))
    return bank,losses,meter.tolist()


def decision(x,y,arm,whole):
    w=arm['work']
    bank,losses,meter=regenerate(x,y,whole)
    require(w['sites']==meter[0] and w['accepted']==meter[1],'trajectory charges')
    require(w['proposals']==sha(bank.tobytes()) and w['errors']==losses.tolist(),'bank')
    require(w['ticks']==(w['cases']+len(bank))*4*len(x))
    by_spec={}
    for j,row in enumerate(bank.tolist()):
        by_spec.setdefault(tuple(row),j)
    cost=losses.copy()
    cost[0]-=4
    ids=sorted(by_spec.values(),key=lambda j:(cost[j],bank[j].tolist()))
    require(w['candidates']==ids and w['first']==ids[0])
    require(w['minimum']==decode(bank[ids[0]].tolist()))
    candidates=bank[ids]
    paid=predictions(candidates,x)
    errors=np.sum(paid!=y,axis=(1,2))
    flips=(errors>2*len(x)).astype('u1')
    require(np.array_equal(np.minimum(errors,4*len(x)-errors),losses[ids]))
    score=np.exp((cost[ids[0]]-cost[ids])/.95)
    score/=score.sum()
    f=(predictions(candidates,paths())^flips[:,None,None]).reshape(len(ids),-1)
    require(w['context']==sha(np.packbits(f).tobytes()))
    require(w['forecasts']==len(f)*(768+4*len(x)))
    # A second form computes the expected disagreement from the Gram matrix.
    F=f.astype(float)
    m=F.sum(1)
    pair=(m[:,None]+m[None,:]-2*F@F.T)/F.shape[1]
    risk=pair@score
    require(np.max(abs(risk-w['risk']))<1.e-12)
    proba=score@f
    logged=np.where(f!=0,1.-proba,proba).mean(1)
    selected=int(logged.argmin())
    require(w['risk']==logged.tolist()and w['index']==ids[selected])
    require(arm['s']==decode(bank[ids[selected]].tolist()))
    return candidates,flips,selected,losses[ids]


def reach(candidates,flips,j,losses,true,x,ids,cost):
    raw=predictions(candidates,x)^flips[:,None,None]
    acc=(raw==true).mean((1,2))
    best=int(np.argmax(acc))
    misses=raw[j]!=true
    correctable=np.any(raw==true,axis=0)&misses
    return dict(kept=ids,selected=j,held=acc.tolist(),actual=float(acc[j]),
        correctable=int(correctable.sum()),wrong=int(misses.sum()),attainable=float(acc[best]),
        attaining=best,loss=losses.tolist(),direction=flips.tolist(),
        fingerprint=sha(np.packbits(raw).tobytes()),tied=int((losses==losses[j]).sum()),
        best_tied=float(acc[losses==losses[j]].max()),all_ticks=int(raw.size),replay=cost)


def check(root,b,all_rows=False):
    records=[archive(root,f+'-'+b)for f in ('buy','base','grade-base','reach')]
    stats=Counter()
    refs=[]
    for t,r,g,f in zip(*records,strict=True):
        require(t['sha']==r['sha']==g['sha']==f['sha'] and eligible(f['cost']))
        field=np.vstack(goals(t['g']))
        s,sign=world(t['g'],t['k'])
        truth=signal(s,field)[0]^sign
        for label,check in f['checks'].items():
            arm=r['arms'][label]
            w=arm['work']
            n=32 if label.endswith('-cold')else 16
            grade=g['arms'][label][str(n)]
            x,y=t['x'][:n],t['y'][:n]
            i=check['selected']
            a=np.array(check['held'])
            loss=np.array(check['loss'])
            require(check['kept']==w['candidates'] and check['kept'][i]==w['index'])
            require(check['direction'][i]==grade['head'])
            require(check['actual']==a[i]==grade['hits']/3072)
            require(check['attaining']==int(np.argmax(a))and check['attainable']==a.max())
            require(a[loss==loss[i]].max()==check['best_tied'])
            require(int((loss==loss[i]).sum())==check['tied'])
            require(loss.tolist()==[w['errors'][j]for j in check['kept']])
            require(len(loss)==len(a) and check['all_ticks']==3072*len(a))
            require(check['wrong']==3072-grade['hits'] and 0<=check['correctable']<=check['wrong'])
            require(check['replay']==w['ticks'])
            stats['linked']+=1
            if all_rows or t['g']==FIRST:
                bank,flip,j,errors=decision(x,y,arm,label.startswith('whole'))
                mine=reach(bank,flip,j,errors,truth,field,w['candidates'],w['ticks'])
                require(check==mine,'reach mismatch')
                stats['replayed']+=1
                stats['candidates']+=len(bank)
                stats['trials']+=w['cases']
                stats['accepted']+=w['accepted']
                stats['stops']+=int(w['stop'])
            refs.append([t['sha'],label,w['proposals'],sha(check)])
    require(stats['linked']==160)
    return dict(stats=stats,digest=sha(refs))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--all',action='store_true')
    p.add_argument('buyers',nargs='+')
    a=p.parse_args()
    print(json.dumps({b:check(a.root,b,a.all)for b in a.buyers},sort_keys=True,indent=2))
