"""A small search over conditional locations. No case key or generator fields in the fit."""
from functools import lru_cache
import json,sys
import numpy as np
from .records import FIRST,read,archive,canonical,digest,measure,require,total
from .port import check
from .bind import LIMIT,best,materialize,restrict
from .edits import flags,target,count,parents,descriptors,bank
from .learn import new,STORE,predict,load,checksum

MODELS=dict(init=('live',0),hundred=('live',100),live=('live',1000),
            shift=('shift',1000),repeat=('repeat',1000),
            extended=('live',10000),rotated=('shift',10000),rehearse=('repeat',10000))
FIXED=('residual','balanced','random','ungrown')
CUTS=('cut','sham','restore')


def model(h,m,n):
    if n!=10000:
        return load(h,m,n)
    from torch import from_numpy
    net=new(h)
    q=json.loads((STORE/f'{h}-{m}-extended.json').read_bytes())
    with np.load(STORE/f'{h}-{m}-{n}.npz',allow_pickle=False) as f:
        net.load_state_dict({k:from_numpy(f[k]) for k in net.state_dict()})
    sig=checksum(net)[1]
    require(sig==q['ratings'][str(n)]['sha'],'weights')
    return net.eval(),sig


@lru_cache(1)
def prior(h):
    return {m:measure(model,h,*v) for m,v in MODELS.items()}


def prepare(x,y):
    check(x,y)
    v,z=flags(x),target(y)
    raw=count(v^z)
    j=int(raw.argmin())
    if raw[j]==0:
        return v,z,j,np.empty((0,2),dtype='int64'),np.array([]),None,None
    rows,d=parents(v,z)
    return v,z,j,rows,d,descriptors(v,z,rows),bank(v,True)


def nominate(data,m,network):
    v,y,flag,rows,loss,features,bank=data
    if not len(rows) or m=='ungrown':
        return np.array([],dtype='int64'),None
    n=min(3*len(rows),LIMIT)
    if m in ('balanced','residual'):
        ids=np.argsort(loss,kind='stable')
        if m=='balanced':
            # Take the next best parent at each location. The first item starts at read.
            out=(ids[:,None]*3+np.arange(3)).ravel()[:n]
        else:
            out=np.argsort(np.tile(loss,3),kind='stable')[:n]
            out=out%len(rows)*3+out//len(rows)
        return out,None
    if m=='random':
        rng=np.random.default_rng(8970+len(y))
        return rng.choice(3*len(rows),n,replace=False),None
    values=predict(network[0],features)
    if m=='diverse':
        chosen=values.argmin(1)
        idx=np.argsort(values.min(1),kind='stable')[:n]
        order=idx*3+chosen[idx]
    else:
        order=np.argsort(values.ravel(),kind='stable')[:n]
    return order,dict(model=network[1],scores=digest(values.tobytes()),
                      estimated=values.ravel()[order].tolist())


def propose(data,m,network):
    v,y,flag,rows,residual,features,bank=data
    idx,log=nominate(data,m,network)
    require(len(set(idx))==len(idx)<=LIMIT,'budget')
    offers=restrict(v,y,rows,bank,idx)
    code,loss=best(v,y,flag,rows,residual,offers)
    require(loss>=0,'error')
    return code,dict(forecast=log,offers=offers,loss=loss)


def fit(x,y,models,only=False):
    data,base=measure(prepare,x,y)
    v,z,flag,rows,residual,features,terms=data
    arms={}
    notes={}
    for m in (('live',) if only else (*MODELS,'diverse',*FIXED)):
        params=models.get('live' if m=='diverse' else m)
        (code,detail),fee=measure(propose,data,m,params[0] if params else None)
        selected,c=measure(materialize,code,x,y)
        require(selected['head']['errors']==min(detail['loss'],len(y)*8-detail['loss']),'execution')
        charges=[base,fee]+([params[1]] if params else [])
        arms[m]=dict(selected,code=code,cost=total(*charges,c),selection=fee,release=c)
        notes[m]=detail
        if m=='live':
            for name in CUTS:
                variant,cc=measure(materialize,code,x,y,'track' if name=='restore' else name)
                arms[name]=dict(variant,code=code,cost=total(*charges,cc),selection=fee,release=cc)
            require(arms['restore']['sha']==selected['sha'] and
                    len({tuple(arms[name][k] for k in ('nodes','units','cells'))
                         for name in (*CUTS,'live')})==1,'matched edits')
    return arms,dict(prefix=digest(canonical([x,y])),prepare=base,rows=len(rows),
        parents=digest(rows.tobytes()),features=digest(features.tobytes()) if len(rows) else '',
        bank=0 if terms is None else len(terms),notes=notes)


def unit(t,h,only=False):
    x,y=t['x'],t['y']
    models=prior(h) if not only else {'live':measure(model,h,*MODELS['live'])}
    logs,arms={},{}
    require(t['sha']==digest(canonical([x,y])),'archive')
    for n,tag in ((16,''),(32,'-cold')):
        (v,l),c=measure(fit,x[:n],y[:n],models,only)
        arms.update({k+tag:a for k,a in v.items()})
        logs[str(n)]=dict(l,all=c)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],logs=logs,arms=arms)


def stable(v):
    main={k:[a['sha'],a['head'],a['code']] for k,a in v['arms'].items()
          if k.removesuffix('-cold') in ('live',*CUTS)}
    paths={p:[l['prefix'],l['parents'],l['features'],l['notes']['live']] for p,l in v['logs'].items()}
    return digest(canonical([v['sha'],main,paths]))


def replay(t,h,ref):
    r,c=measure(unit,t,h,True)
    require(stable(r)==stable(ref),'replay')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],seal=stable(r),actions=0,cost=c)


if __name__=='__main__':
    for name in sys.argv[1:]:
        b=name.removeprefix('again-')
        t=read('tapes-'+b)
        if name==b:
            archive('search-'+b,lambda g,k:unit(t[g,k],g-FIRST))
        else:
            ref=read('search-'+b)
            archive('search-'+name,lambda g,k:replay(t[g,k],g-FIRST,ref[g,k]))
