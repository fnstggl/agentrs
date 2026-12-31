"""Reconstruct the selected proposal. Change only how two uncertain sites are compared."""
from functools import lru_cache
import sys
import numpy as np
from lab.relative import build,CHANGE,STEP,FIXED
from .calibrate import data,confidence
from .grammar import derive,masks
from .train import load_net
from .reason import combine
from .solve import emit
from .records import FIRST,read,archive,canonical,digest,measure,require

METHODS=('direct','blank','pooled','geometry','shift','cut','sham','restore')
# Lossless substitutions for two invariant literal arrays in the released bytes.
TABLES=[(canonical(list(v)).decode(),tag) for v,tag in [(CHANGE,'@change@'),(STEP,'@move@')]]


def compress(raw):
    for a,b in TABLES:
        raw=raw.replace(a,b)
    return raw


def expand(raw):
    for a,b in TABLES:
        raw=raw.replace(b,a)
    return raw


def release(spec):
    vm=build(**spec)
    raw=vm.dump()
    saved=compress(raw)
    require(expand(saved)==raw,'codec')
    return dict(raw=saved,sha=digest(raw.encode()),spec=spec,nodes=len(vm.ops),cells=len(vm.initial),
                units=len(vm.ops)+sum(len(z[2]) for z in vm.ops if z[0]=='gather'))


@lru_cache(1)
def policy(group):
    return load_net(group,'live',10000)


def reconstruct(x,y,group,log,original):
    net,seal=policy(group)
    calibration=data()[group]
    require(seal==log['net']['live']['hash']==calibration['weight'],'history')
    plans=derive(x,y)
    require([p[0] for p in plans]==log['candidates'],'support')
    labels=np.array([p[1] for p in plans])
    grid,inv=np.unique(masks(labels,len(x)),axis=0,return_inverse=True)
    values,h=confidence(net,grid)
    require(h==log['net']['live']['logits'],'forecast')
    ix=log['choices']['live']
    scores=values[inv[ix],0]
    require((scores>0).astype(int).tolist()==original['field'] and
            original['code']==plans[ix][0]['code'],'point control')
    return scores.astype(int).tolist(),calibration


def settings(d):
    a=d['live']['tau']
    return dict(direct=a,blank=[0]*7,pooled=d['pooled']['tau']*7,geometry=FIXED,
               shift=d['shifted']['tau'],cut=a,sham=a,restore=a)


def unit(t,old,group):
    arms,log={},{}
    require(t['sha']==old['sha']==digest(canonical([t['x'],t['y']])),'source')
    for n,tag in [(16,''),(32,'-cold')]:
        prior=old['arms']['live'+tag]
        source=prior['spec']
        a,y=t['x'][:n],t['y'][:n]
        info=old['log'][str(n)]
        require(info['prefix']==digest(canonical([a,y])),'inputs')
        extra=[]
        settings_by_arm=None
        if source['kind']=='program':
            (values,d),cost=measure(reconstruct,a,y,group,info,source)
            extra=[cost]
            settings_by_arm=settings(d)
        for m in METHODS:
            if settings_by_arm is None:
                v,fee=measure(emit,source)
            else:
                spec=dict(values=[-q for q in values] if m=='sham' else values,code=source['code'],
                    tau=settings_by_arm[m],blank=m=='sham',cut=m=='cut')
                v,fee=measure(release,spec)
            arms[m+tag]=dict(v,cost=combine([prior['cost'],*extra,fee]),emission=fee)
        require(arms['direct'+tag]['raw']==arms['restore'+tag]['raw'],'restoration')
        log[str(n)]=dict(prefix=info['prefix'],parent=prior['sha'],original=prior['cost'],extra=extra)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],log=log,arms=arms)


if __name__=='__main__':
    for b in sys.argv[1:]:
        tapes=read('tapes-'+b)
        old=read('learn-'+b)
        archive('relation-'+b,lambda g,k:unit(tapes[g,k],old[g,k],g-FIRST))
