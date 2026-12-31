"""Check retained layouts and reconstruct all 64 predictions and value features."""
from copy import deepcopy
from functools import lru_cache
import json
import gzip
import numpy as np
if __package__:
    from .follow_core import m,check,predict,passage
    from . import precedence_practice as p,precedence_guidance as gg
else:
    from follow_core import m,check,predict,passage
    from precedence.review import precedence_practice as p,precedence_guidance as gg


@lru_cache(None)
def histories(root):
    def get(name):
        return json.loads(gzip.decompress((root/(name+'.json.gz')).read_bytes()))
    return get('practice'),get('gate-practice')


@lru_cache(maxsize=8)
def weights(root,h,checkpoint):
    a,b=histories(root)
    check(a[h]['g']==h==b[h]['h'],'donor identity')
    sa=a[h]['snapshots']['10000']['true']
    sb=b[h]['snapshots']['1000']['weights']
    theta=w=None
    if checkpoint is not None:
        t=json.loads((checkpoint/'practice'/str(h)/'10000.json').read_bytes())
        u=json.loads((checkpoint/'gate-train'/str(h)/'fit-1000.json').read_bytes())
        theta=[np.asarray(v,float) for v in t['src']['true'][0]]
        w=np.array(u['weights'])
        check(p.signature(*theta)==sa and p.signature(w)==sb,'checkpoint')
    return sa,sb,theta,w


def lag(x,y):
    return [min(d,24*len(x)-d) for d in
            (np.count_nonzero(predict([k,[]],x)!=y) for k in (0,1))]


def retain(log,count):
    if not count or not log or 'terminal' not in log:
        return {}
    return {str(k):[row[1:31] for row in sorted(log['terminal'],key=lambda z:z[31])
                    if row[0]==k][:count] for k in (2,3)}


def check_layout(z,x,y,prior,stats,saved=None,appended=False):
    log=z['work']
    costs=lag(x,y)
    if 100*min(costs)<=19*24*len(x):
        check(log==dict(errors=costs) and z['layout']==[int(np.argmin(costs)),[]],
              'control bypass')
        stats.update(lag_choices=1)
        return
    sa,_,theta,_=prior
    width=3 if appended else 6
    check((appended or log['initial_model']==sa) and log['evaluations']==24576 and
          log['attempts']==2048*width,'training reference')
    X,Y=np.array(x),np.array(y)
    f,_=p.features(X[None],Y[None],gg.KEYS)
    check(p.signature(f)==log['features'],'pair features')
    if theta is not None:
        prob=p.predict(f,theta)
        check(p.signature(prob)==log['logits'],'pair values')
    start=deepcopy(log['initial'])
    q=np.array(start)
    check(q.shape==(2,width,30) and np.all(np.sort(q)==np.arange(30)),'proposals')
    if saved:
        for k in (2,3):
            v=saved[str(k)]
            start[k-2][:(0 if appended else len(v))]=v
            stats.update(retained=len(v))
    check(start==log['starts'],'retention')
    t=np.array(log['terminal'])
    check(t.shape==(12,33) and np.all(np.sort(t[:,1:31])==np.arange(30)) and
          np.all((t[:,32]>=0)&(t[:,32]<2048)),'search outputs')
    for i in range(2):
        chunk=t[6*i:6*i+6]
        check(np.all(chunk[:,0]==2+i),'policy roster')
        if theta is not None:
            candidates=np.concatenate((gg.starting(2+i,len(x),width),q[i]))
            values=gg.objective(prob,candidates,2+i).reshape(2,width).T
            check(np.max(np.abs(values-log['scores'][i]))<1.e-6 and
                  np.min(values[:,1]-values[:,0])>=-1.e-8,'pair ranking')
        for j,candidates in enumerate((np.array(start[i]),chunk[:,1:31])):
            direct=(m.orders(2+i,candidates,X)!=Y).sum((1,2))
            cost=np.minimum(direct,X.size-direct)
            check(np.all(cost==chunk[:,31] if j else cost>=chunk[:,31]),'script agreement')
    idx=int(t[:,31].argmin())
    check(idx==log['rank'] and (appended or int(t[idx,31])==log['loss']) and
          z['layout']==[int(t[idx,0]),t[idx,1:31].tolist()],'first best')
    stats.update(search_choices=1,restarts=12,model_values=int(theta is not None))


def covariates(mode,f,y):
    masks=np.arange(64)
    bits=1<<np.arange(6)
    enabled=((masks[:,None]&bits)>0).astype(int)
    def rate(v):
        return v.sum((1,2))/(v.shape[1]*v.shape[2])
    residual=f!=(np.array(y)^int(np.count_nonzero(y[:2])>24))
    err=rate(residual)
    advantage=err[0]-err
    one=enabled@advantage[bits]
    minus=enabled@(err[63-bits]-err[63])
    portion=enabled.sum(1)/6
    none=rate(f!=f[0])
    all_slots=rate(f!=f[63])
    means=rate(f)
    late=rate(residual[:,:,-6:])
    design=np.column_stack([portion,portion**2,advantage,none,all_slots-all_slots[0],
                           means-means[0],one,minus,advantage-one,advantage-minus,
                           late[0]-late])
    attrs=np.array([1.,mode==3,len(y)==32,err[0],err[63],advantage[63],
                    means[0],means[63],none[63]])
    return (design[...,None]*attrs).reshape(64,-1),err


def best_mask(scores,size=None):
    allowed=[j for j in range(64) if size is None or j.bit_count()==size]
    return min(allowed,key=lambda i:(-scores[i],i))


def menu(layout,log,x,y,prior,stats,size=None):
    mode,labels=layout
    if mode<2:
        check(log=={},'lag menu')
        return layout
    f=passage(mode,labels,x,range(64))
    features,loss=covariates(mode,f,y)
    check(log['tests']==64 and log['features']==p.signature(features) and
          log['forecasts']==m.sha(f.tobytes()) and np.array_equal(loss,log['loss']),
          'ablation forecasts')
    w=prior[3]
    values=np.array(log['value'])
    if w is not None:
        check(np.max(np.abs(features@w-values))<1.e-12,'mask values')
    v=values[:,0]
    live=best_mask(v)
    matched=[j for j in range(64) if j.bit_count()==live.bit_count()]
    expected=dict(gate=live,shift=best_mask(values[:,1]),paid=int(np.argmin(loss)),cut=0,
                  full=63,random=int(m.rng(490544+len(x)).integers(64)),
                  wrong=min(matched,key=lambda j:(v[j],-j)))
    check(log['choice']==expected,'slot controls')
    pick=best_mask(v,size)
    stats.update(menus=1,slot_forecasts=64,weight_values=int(w is not None),
                 ties=int(sum((x==v[pick]) and (size is None or i.bit_count()==size)
                              for i,x in enumerate(v))>1))
    return [mode+4,labels,pick]


def choice(z,x,y,prior,stats,saved=None):
    check_layout(z,x,y,prior,stats,saved)
    check(z['prefix']==m.sha([x,y]) and z['weights']==prior[1],'commitment')
    expected=menu(z['layout'],z['menu'],x,y,prior,stats)
    check(expected==z['spec'],'emission')
