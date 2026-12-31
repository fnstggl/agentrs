"""Post-screen check. Keep measured selection and future examiner scoring separate."""
import numpy as np
from . import port,buy,host,reuse,search,grade
from .records import (canonical,digest,FIRST,measure,archive,read,require)

NAMES=('intact','wrong','misleading')


def alternatives(w):
    ages=w['ages']
    return [reuse.slot(s,i,ages)for s in w['local']if len(s[0])==len(ages)
            for i in range(len(s))]


def orientation(s,x,y):
    z=search.simulate(s,port.windows(x))
    a=np.asarray(y).ravel()
    return (z==7-a).sum(1)>(z==a).sum(1)


def predict(s,flip,x):
    z=search.simulate(s,port.windows(x))
    return np.where(flip[:,None],7-z,z)


def fold(t,arms,j):
    fit=[i for i in range(8) if i not in (j,j+1)]
    x,y=[[t[k][i]for i in fit]for k in ('x','y')]
    test=t['x'][j:j+2]
    out={}
    for name in ('absent',)+NAMES:
        msg=bytes.fromhex(arms[name]['message'])
        body,w=reuse.bind(x,y,msg,True)
        flip=grade.refit(body['raw'],x,y)
        z=grade.bits(body['raw'],test)
        out[name]=dict(selected=body['s'],sha=body['sha'],head=flip,ticks=w['ticks'],
                       bank=w['proposals'],options=w['options'],choice=w['borrow'],
                       forecasts=(7-z if flip else z).tolist())
    # Selection and predictions are complete before collecting any held loss.
    for name,r in out.items():
        r['loss']=int(np.count_nonzero(np.asarray(r['forecasts'])!=t['y'][j:j+2]))
    return dict(training=fit,held=j,out=out)


def trial(g,k,r):
    a,t=r['arms'],r['tape']
    schedule,seed=buy.schedule(g-FIRST,'cover')
    x,y=t['x'],t['y']
    require(schedule[:8]==x,'cover')
    _,_,generator=search.pool(x,y,force=True)
    for name,v in a.items():
        w=v['work']
        require(w['proposals']==digest(canonical(w['local'])) and len(w['local'])==97,'unpruned')
        require(all(w[u]==val for u,val in generator.items()if u not in ('count','ticks','force')),'logged bank')
        require(generator['ticks']+32*w['count']==w['ticks'],'binding ticks')
        expected=reuse.bind(x,y,bytes.fromhex(v['message']),name.startswith('always'))
        require(expected==(v['body'],w),'selection')
    splits=[fold(t,a,j)for j in (2,4,6)]
    loss={m:sum(row['out'][m]['loss']for row in splits)for m in ('absent',)+NAMES}
    # Only now introduce examiner goals and compare the ranking of all options.
    d=reuse.receiver(g-1000,k)
    goals=host.paths(g)
    test=np.vstack(goals).tolist()
    target=np.array([host.answer(d,b)for b in test]).ravel()
    report={}
    for m in NAMES:
        v=a[m]['work']
        options=alternatives(v)
        require(digest(canonical(options))==v['options'],'options')
        default=a['absent']['score']['hits']
        info=dict(local=default,held_gain=loss['absent']-loss[m],available=len(options))
        if options:
            b=orientation(options,x,y)
            z=predict(options,b,test)
            hits=(z==target).sum(1)
            best=int(np.argmin(v['losses']))
            chosen=int(hits[best])
            if m!='wrong':
                require(chosen==a['always'if m=='intact'else'always-misleading']['score']['hits'],'forced')
            info.update(available_hits=hits.tolist(),forced=chosen,maximum=int(max(hits)),
                        paid_gain=min(v['errors'][0]-6,*v['errors'][1:])-min(v['losses']),
                        diagnostic=chosen if info['held_gain']>=2 else default)
        else:
            info.update(forced=default,maximum=default,diagnostic=default)
        report[m]=info
    return dict(g=g,k=k,stream=seed,sha=t['sha'],generator=generator,folds=splits,loss=loss,report=report)


def unit(g,k,r):
    z,c=measure(trial,g,k,r)
    return dict(z,charge=c)


if __name__=='__main__':
    tapes=read('reuse',FIRST+1000)
    archive('credit',lambda g,k:unit(g,k,tapes[g,k]),start=FIRST+1000)
