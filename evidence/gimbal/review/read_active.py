"""Reconstruct Active's menus and paid scoring from its nominated programs."""
from collections import Counter
import json
import argparse
import math
from pathlib import Path
import numpy as np
if __package__:
    from .read_tape import verify
    from .read_world import HERE,OPEN,archive,fields,MUL,PROJ,ols,require,sha
else:
    from read_tape import verify
    from read_world import HERE,OPEN,archive,fields,MUL,PROJ,ols,require,sha


def predict(specs,x):
    """A row for every model, then every order, then time."""
    p,f,c=map(np.array,zip(*(fields(s) for s in specs)))
    bind=np.array([s[0]<2 for s in specs])[:,None]
    orient=np.zeros((len(specs),len(x)),dtype=int)
    latch=orient.copy()
    out=[]
    for w in np.asarray(x).T:
        k,i=divmod(w,9)
        r=p[:,k]
        v=np.where(f[:,k]^latch,MUL[r,orient],MUL[orient,r])
        orient=np.where(bind&(k!=0),r,v)
        latch^=c[:,k]
        out.append(PROJ[orient,i])
    return np.stack(out,axis=2)


def penalty(z,y):
    """Constrained least squares with one zero-valued pseudopoint."""
    u=np.r_[0,z.ravel()]
    r=np.r_[0,np.ravel(y)]
    slope,offset=ols(u,r)
    a=math.copysign(min(max(abs(slope),.90),1.10),slope)
    e=a*u-r
    return float(np.square(e-e.mean()).sum())


def menus():
    rng=np.random.default_rng(819309)
    early=OPEN.copy()
    for k in range(2,13):
        scan=rng.permutation(9)[:8].tolist()
        scan[0]+=9*k
        early.append(scan)
    rows=[]
    for j in range(19):
        row=rng.integers(117,size=(256,8))
        for i in range(80):
            a,b=rng.choice(12,2,replace=False)+1
            row[i]=rng.integers(9,size=8)+9*np.array([a,b,b,a,0,a,b,0])
        rows.append(row)
    return early,rows


def check(t,early,rows,stats):
    x,y=t['x'],t['y']
    require(t['seed']==819309 and x[:13]==early)
    tape=[]
    for n,(w,e) in enumerate(zip(x,t['events'])):
        if n<13:
            pred=[float(j%4==0)for j in OPEN[0]]
            if n:
                pred=[sum(v for j,v in zip(OPEN[0],y[0])if j%4)/5]*8
            require(e==dict(forecast=pred))
            continue
        choices=rows[n-13]
        require(sha(choices.tobytes())==e['menu'])
        log=e['visits']
        require((log['seed'],log['steps'],log['chains'],log['style'],log['force'])==
                (453762+n,1050,10,0,True))
        hist=np.asarray(log['logs'])
        require(hist.shape==(21,5) and np.isfinite(hist).all())
        require(hist[:,2].sum()==log['evaluations'] and hist[:,4].sum()==log['ticks'])
        pool=e['bank']
        order=e['indices']
        require(1<=len(pool)==len(order)==len(set(order))<=16 and min(order)>=0 and max(order)<21)
        z=predict(pool,x[:n]).reshape(len(pool),-1)
        target=np.ravel(y[:n])
        loss=np.array([penalty(u,target)for u in z])
        diff=float(np.max(abs(loss-hist[order,0])))
        require(diff<1.e-9,'paid energy')
        stats['max_loss_err']=max(stats['max_loss_err'],diff)
        cost=hist[order,0]+np.array([(-3.5,-3.5,0.,1.25)[s[0]]for s in pool])
        require(np.all(np.diff(cost)>=0),'rank')
        weights=np.exp(-(cost-cost[0])/2)
        weights/=weights.sum()
        require(np.array_equal(weights,e['weights']))
        projection=predict(pool,choices)
        heads=np.array([ols(u,target)for u in z])
        estimates=projection*heads[:,0,None,None]+heads[:,1,None,None]
        mean=np.tensordot(weights,estimates,axes=1)
        centered=(estimates-mean)*np.sqrt(weights[:,None,None])
        matrix=np.moveaxis(centered,1,0)
        covariance=matrix.transpose(0,2,1)@matrix
        scores=np.log1p(np.linalg.eigvalsh(covariance)/.1024).sum(axis=1)
        chosen=e['selection']
        require(np.isfinite(scores).all() and abs(e['gain']-scores[chosen])<1.e-10)
        require(np.max(abs(e['forecast']-mean[chosen]))<1.e-10)
        require(scores.max()-scores[chosen]<1.e-10,'volume regret')
        # Reproduce public summation order separately for exact tie/digest checking.
        m=z.mean(axis=1)
        d=z-m[:,None]
        scale=np.square(d).sum(1)
        a=(d*(target-target.mean())).sum(1)/np.where(scale,scale,1.)
        b=target.mean()-a*m
        require(np.allclose(np.array([a,b]).T,heads,atol=1.e-12,rtol=0))
        revised=projection*a[:,None,None]+b[:,None,None]
        avg=np.einsum('ijk,i->jk',revised,weights)
        residual=(revised-avg)*np.sqrt(weights)[:,None,None]
        cv=np.einsum('ijk,ijl->jkl',residual,residual)
        volume=np.linalg.slogdet(cv/.1024+np.eye(8))[1]
        require(np.max(abs(scores-volume))<1.e-10)
        require(sha(volume.tobytes())==e['score'],'score digest')
        require(float(volume[chosen])==e['gain'] and avg[chosen].tolist()==e['forecast'])
        require(chosen==int(volume.argmax()) and choices[chosen].tolist()==w,'selected menu')
        stats['ties']+=int((volume==volume.max()).sum()>1)
        stats['sensitive']+=int(chosen!=scores.argmax())
        stats['scan_competitors']+=len(pool)
        stats['winner_special']+=int(chosen<80)
        stats['decisions']+=1
        stats['evaluations']+=log['evaluations']
        stats['ticks']+=log['ticks']
        tape.append([n,chosen,e['score'],e['gain']])
    return tape


def run(root):
    stats=Counter()
    early,rows=menus()
    records=[]
    for t in archive(root,'buy-active'):
        verify(t,'active')
        rec=check(t,early,rows,stats)
        records.append([t['sha'],rec])
    return dict(stats=stats,sha=sha(records))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(run(p.parse_args().root),indent=2,sort_keys=True))
