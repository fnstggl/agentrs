"""Compose learned edits. Share exactly the same temperature and random tapes."""
from ctypes import CDLL,c_int,c_void_p
from functools import lru_cache
import sys
import numpy as np
from . import credit as c,editor,search,train,port
from .fit import package
from .records import require,digest,canonical,total,measure,read,archive,FIRST,CACHE

ARMS=('joint','uniform','likelihood','marginal','shuffled')
PATHS=12
LENGTH=1600


@lru_cache
def native():
    lib=CDLL(str(CACHE/'walk.so'))
    lib.trajectories.argtypes=[c_int]+[c_void_p]*3+[c_int]*3+[c_void_p]*5
    lib.trajectories.restype=None
    return lib


def chain(s,x,y,actions,pref):
    port.check(x,y)
    require(s[0] in (2,3) and np.array_equal(editor.candidates(s),actions)
            and pref.shape==(len(actions),) and np.isfinite(pref).all(),'allowed edits')
    w=np.array(x,np.int32)
    h=np.array(y,np.float64)
    old=search.pack(s)
    moves=np.ascontiguousarray(actions,np.int32)
    z=np.ascontiguousarray(pref,np.float64)
    result=np.empty((PATHS,86),np.int32)
    trace=np.empty((PATHS,LENGTH),np.int32)
    log=np.empty((PATHS,5))
    native().trajectories(len(w),w.ctypes.data,h.ctypes.data,old.ctypes.data,PATHS,LENGTH,
                          len(moves),moves.ctypes.data,z.ctypes.data,result.ctypes.data,
                          trace.ctypes.data,log.ctypes.data)
    j=int(log[:,0].argmin())
    accepted=[int(v) for v in trace[j,:int(log[j,1])] if v%2]
    return search.unpack(result[j]),dict(paths=PATHS,length=LENGTH,prior=digest(z.tobytes()),
              log=log.tolist(),trace=[digest(v.tobytes())for v in trace],selection=j,
              unique=len(np.unique(result,axis=0)),distinct=int((result!=old).any(1).sum()),
              best=digest(result.tobytes()),sequence=accepted,orders=int(log[:,4].sum()),
              evaluations=int(log[:,2].sum()))


def prepare(h,s,x,y):
    port.check(x,y)
    port.valid(s)
    if s[0]<2:
        return None
    a,_,f,log=editor.alternatives(s,x,y)
    params=train.load(h,100)
    score=c.estimates(params,f)
    score['joint']=score.pop('learned')
    score['uniform']=np.zeros_like(score['joint'])
    return a,{m:score[m][0] for m in ARMS},dict(log,parameters=train.seal(params))


def apply(s,x,y,data,m):
    if data is None:
        return s,dict(evaluations=0,sequence=[])
    actions,scores,shared=data
    r,w=chain(s,x,y,actions,scores[m])
    return r,dict(w,proposal=shared)


def unit(t,z):
    h=t['g']-FIRST
    require((t['g'],t['k'],t['sha'])==(z['g'],z['k'],z['sha']) and
            t['sha']==digest(canonical([t['x'],t['y']])),'input')
    arms={}
    for n,suffix in ((16,''),(32,'-cold')):
        x,y=t['x'][:n],t['y'][:n]
        v=z['arms']['reheat-minimum'+suffix]
        key=digest(canonical([x,y]))
        require(key==v['prefix'],'basis')
        # The separate editor audit already verifies regeneration of this anchor.
        data,fee=measure(prepare,h,v['s'],x,y)
        for m in (*ARMS,'identity'):
            if m=='identity':
                data,fee=measure(prepare,h,v['s'],x,y)
            method='joint' if m=='identity' else m
            (s,w),cst=measure(apply,v['s'],x,y,data,method)
            arms[m+suffix]=package(s,dict(w,anchor=v['sha']),total(v['cost'],fee,cst),key)
        require(arms['joint'+suffix]['work']==arms['identity'+suffix]['work'],'audit')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],audit='joint',arms=arms)


if __name__=='__main__':
    for b in sys.argv[1:]:
        t,z=read('buy-'+b),read('base-'+b)
        archive('walk-'+b,lambda g,k:unit(t[g,k],z[g,k]))
