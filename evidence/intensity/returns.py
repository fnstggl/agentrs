"""Single-axis paired counterfactuals. Reuse exactly the previous purchases."""
import sys,gzip,json
import numpy as np
from .practice import buy
from .train import N,signature
from .veto import samples
from .records import FIRST,CACHE,canonical,digest,measure,require,commit_once,pack,path


def moment(g,start,receipt):
    x,y=buy(g,start,N)
    require(receipt['tape']==signature(x,y),'wrong practice')
    d,r,p,i,j=samples(x,y)
    v=d.reshape(-1,d.shape[-1])
    u=v.T*p.ravel()
    t=r.ravel()
    return dict(start=start,ref=np.stack([i,j],1).tolist(),sha=signature(d,r,p),
                gram=(u@v).tolist(),true=(u@t).tolist(),shift=(u@np.roll(r,1,axis=0).ravel()).tolist(),
                count=len(t),tape=receipt['tape'])


def fit(g,receipts):
    bank=[]
    base=CACHE/'returns'/str(g)
    base.mkdir(exist_ok=True,parents=True)
    for i in range(50):
        p=base/f'{i}.json'
        if not p.exists():
            z,c=measure(moment,g,N*i,receipts[i])
            commit_once(p,canonical(dict(z,cost=c)))
        z=json.loads(p.read_bytes())
        require(z['start']==N*i and z['tape']==receipts[i]['tape'],'paired record')
        bank.append(z)
    mat=sum(np.array(z['gram']) for z in bank)
    coef={m:np.linalg.solve(mat+np.eye(len(mat))*.1,sum(np.array(z[m]) for z in bank))
          for m in ('true','shift')}
    stats=[]
    for i in range(50,55):
        x,y=buy(g,N*i,N)
        require(receipts[i]['tape']==signature(x,y),'calibration')
        d,r,p,*_=samples(x,y)
        val={}
        for m,pred in [('none',r*0)]+[(m,d@w) for m,w in coef.items()]:
            val[m]=dict(squared=float((p*(pred-r)**2).sum()),
                        regret=float((p*np.abs(r)*((pred<0)!=(r<0))).sum()))
        stats.append(dict(start=N*i,sha=signature(d,r,p),results=val))
    return dict(g=g,fit={m:a.tolist() for m,a in coef.items()},check=stats,
                train=[{k:z[k] for k in ('start','ref','sha','cost','tape','count')} for z in bank],
                gram=digest(mat.tobytes()),orders=0)


def file(g):
    return CACHE/'returns'/f'veto-{g}.json'


def load(g):
    z=json.loads(file(g).read_bytes())
    require(z['g']==g,'prior')
    return {m:np.array(v) for m,v in z['fit'].items()}


if __name__=='__main__':
    data=json.loads(gzip.decompress(path('practice').read_bytes()))
    if sys.argv[1]=='collect':
        commit_once(path('returns'),pack([json.loads(file(g).read_bytes()) for g in range(FIRST,FIRST+8)]))
    else:
        for i in map(int,sys.argv[1].split(',')):
            g=FIRST+i
            require(data[i]['g']==g,'identity')
            if not file(g).exists():
                q,c=measure(fit,g,data[i]['log'])
                commit_once(file(g),canonical(dict(q,all=c)))
            print('returns',g,flush=True)
