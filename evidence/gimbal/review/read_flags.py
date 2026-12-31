"""Privileged conditional prediction diagnostics. No program release or buying."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
if __package__:
    from .read_tape import FIXED,verify
    from .read_world import HERE,MUL,PROJ,archive,goals,require,sha,signal
else:
    from read_tape import FIXED,verify
    from read_world import HERE,MUL,PROJ,archive,goals,require,sha,signal

BITS=np.column_stack([np.zeros(4096), (np.arange(4096)[:,None]>>np.arange(12))&1]).astype('i1')


def predictions(s,free,flags,x):
    """Preserve the other flag family. Index 2 means multiplication side."""
    require(s[0]>=free>=2)
    p=np.array([0]+s[1])
    f=flags if free==2 else np.array([[0]+s[2]])
    c=flags if free==3 else np.array([[0]+(s[3] or [0]*12)])
    u=np.zeros((len(flags),len(x)),dtype='i1')
    t=np.zeros_like(u)
    y=[]
    for command in np.asarray(x).T:
        k,i=divmod(command,9)
        a=p[k]
        pos=t^f[:,k]
        u=np.where(pos,MUL[a,u],MUL[u,a]).astype('i1')
        y.append(PROJ[u,i].astype('i1'))
        t=t^c[:,k]
    return np.stack(y,axis=2)


def bounds(values,mass,gain):
    """Optimal unrestricted posterior utility, interval for omitted mass."""
    require(abs(mass.sum()-1.)<1.e-10 and len(mass)>=len(values))
    h=np.maximum(0.,1.-.5*abs(gain)*abs(np.arange(3)[:,None]-np.arange(3)))
    kept=mass[:len(values)]
    unseen=mass[len(values):].sum()
    predictive=np.stack([kept@(values==j)for j in (-1,0,1)])
    optimal=np.max(h@predictive,axis=0)
    lo=float(optimal.mean())
    return lo,min(1.,lo+float(unseen))


def inspect(s,a,b,x,y,tests,free):
    """Condition on true catalog, mode, calibration and opposite flag type."""
    original=sum(i<<j for j,i in enumerate(s[free]))
    flip=original^(1<<np.arange(12))
    paid=predictions(s,free,BITS,x)
    require(np.array_equal(paid[original],signal(s,x)[0]))
    error=((paid*a+b-y)/.32)**2
    ll=-.5*error.sum(axis=(1,2))
    rank=np.argsort(-ll,kind='stable')
    kept=rank[:int(np.sum(ll>=ll.max()-40.))]
    selected=np.unique(np.r_[kept,flip,original])
    other=np.setdiff1d(rank,selected)
    masses=np.exp(ll-ll.max())
    masses/=masses.sum()
    fresh=np.hstack([predictions(s,free,BITS[selected],u).reshape(len(selected),-1)for u in tests])
    lo,hi=bounds(fresh,masses[np.r_[selected,other]],a)
    i=np.searchsorted(selected,original)
    j=np.searchsorted(selected,flip)
    gold=np.concatenate([signal(s,u)[0].ravel()for u in tests])
    require(np.array_equal(fresh[i],gold))
    # When exactly one uniformly distributed bit is missing, the best eventwise
    # choice is always the more likely prediction at each point of disagreement.
    delta=ll[flip]-ll[original]
    weak=1/(1+np.exp(-abs(delta)))
    loss=np.minimum(1.,abs(a)*.5*abs(fresh[j]-gold)).mean(axis=1)
    q=1.-(1.-weak)*loss
    count=np.count_nonzero(paid[flip]!=paid[original],axis=(1,2))
    close=int((paid==paid[original]).all(axis=(1,2)).sum())
    return dict(alias=close,map=float(masses.max()),p_true=float(masses[original]),
        omitted=float(masses[other].sum()),
        eval=len(selected),lo=lo,hi=hi,pairs=[[int(n),float(d),float(l),float(z)]
        for n,d,l,z in zip(count,delta,loss,q)])


def mean(xs):
    return round(math.fsum(xs)/len(xs),10)


def run(root,buyer):
    rows=[]
    summary={}
    for t in archive(root,'buy-'+buyer):
        if t['k'] not in ('Frame','Clutch'):
            continue
        s,a,b=verify(t,buyer)
        x,y=t['x'],np.array(t['y'])
        for free in range(2,s[0]+1):
            for n in (16,32):
                row=inspect(s,a,b,x[:n],y[:n],goals(t['g']),free)
                rows.append(dict(group=t['g'],kind=t['k'],plane='fc'[free-2],n=n,**row))
    for name in ('Frame f','Clutch f','Clutch c'):
        for n in (16,32):
            panel=[z for z in rows if z['kind']+' '+z['plane']==name and z['n']==n]
            require(len(panel)==8)
            pairs=[p for z in panel for p in z['pairs']]
            summary[name+' '+str(n)]=dict(oracle_q=mean([z['hi']for z in panel]),
                worst=round(min(z['hi']for z in panel),10),
                alias=sum(z['alias']>1 for z in panel),
                map=mean([z['map']for z in panel]),p_true=mean([z['p_true']for z in panel]),
                pair_q=mean([p[3]for p in pairs]),low_pair_q=round(min(p[3]for p in pairs),10),
                undetected=sum(p[0]==0 and p[2]>0 for p in pairs),
                alias_bits=sum(p[0]==0 for p in pairs))
    return dict(n=len(rows),binary=len(rows)*12,sha=sha(rows),summary=summary,
        max_omitted=max(z['omitted']for z in rows),max_kept=max(z['eval']for z in rows)),rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--save',type=Path)
    p.add_argument('buyers',nargs='*',default=FIXED)
    args=p.parse_args()
    result={}
    details={}
    for b in args.buyers:
        result[b],details[b]=run(args.root,b)
    if args.save is not None:
        args.save.write_text(json.dumps(details,sort_keys=True,separators=(',',':'))+'\n')
    print(json.dumps(result,sort_keys=True,indent=2))
