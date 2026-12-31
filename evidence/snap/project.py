"""Synthesize new sites and colors, with and without preserving the reference choice."""
import sys
from functools import lru_cache
from ctypes import CDLL,c_int,c_void_p
import numpy as np
from . import port,search,choose,train,judgment as j,fit
from .records import total,measure,digest,canonical,require,read,FIRST,archive,CACHE

MODES=('protected','free','value','vote','shuffle')


@lru_cache
def native():
    lib=CDLL(str(CACHE/'sculpt.so'))
    lib.sculpt.argtypes=[c_int]*4+[c_void_p]*10
    lib.sculpt.restype=None
    return lib


def geometry(x,y,paths,score,starts,free):
    port.check(x,y)
    t,v=np.array(x,'i4'),np.array(y,'i4')
    u=np.ascontiguousarray(port.encode(paths),'i4')
    s=np.ascontiguousarray(score,'f8')
    a=np.ascontiguousarray(starts,'i4')
    require(u.shape==(64,12) and s.shape==(u.size,) and np.isfinite(s).all()
            and a.shape==(len(a),18) and 0<len(a)<=4 and a.max()<256 and a.min()>=0,'work')
    for row in a:
        require(not search.unpack(row)[0],'geometric seed')
    extra=np.random.default_rng(93811).integers(256,size=(4,2,7,16),dtype='i4')
    out=np.zeros(18,'i4')
    count=np.zeros(5,'u8')
    log=np.zeros((68,21),'i4')
    values=np.zeros(68,'f8')
    native().sculpt(t.size,u.size,len(a),int(free),
                    *(q.ctypes.data for q in (t,v,u,s,a,extra,out,count,log,values)))
    attempts,invalid,profiles,credits,n=count.tolist()
    require(0<n<=68 and profiles==len(a)+attempts-invalid+credits//17*16,'cost')
    require(any(np.array_equal(out,row[3:])for row in log[:n]),'trace')
    artifacts=log[:n,3:]
    flip=(np.sum(search.simulate(artifacts,t)!=v,axis=(1,2))*2>t.size).astype('u1')
    z=search.simulate(artifacts,u).reshape(n,-1)^flip[:,None]
    verify=(z*2.-1.)@s
    require(np.max(abs(verify-values[:n]))<1.e-8,'utility')
    return out,float(np.max(values[:n])/u.size),dict(attempts=attempts,rejected=invalid,
                profiles=profiles,colors=128*profiles,credit=credits,ticks=(profiles+n)*(u.size+t.size),
                rows=log[:n].tolist(),payoff=values[:n].tolist(),menu=digest(extra.tobytes()))


def prepare(x,y):
    bank,z,f,o,w=choose.generate(x,y)
    cost=np.asarray(w['errors'])[w['ix']]-4*(bank[:,0]>0)
    r=np.exp((cost[0]-cost)/.95)
    r/=r.sum()
    avg=r@z
    risk=np.where(z!=0,1-avg,avg).mean(1)
    anchor=int(risk.argmin())
    return bank,z,f,o,w,avg,anchor


def synthesize(h,x,y,inputs,method):
    bank,z,f,o,w,avg,anchor=inputs
    require(method in MODES,'method')
    free=method=='free'
    key=method if method in ('value','shuffle') else 'paired'
    if method=='vote':
        score=2.*avg-1.
        param='ordinary'
    else:
        col=choose.CONFIG[key][1]
        weights=train.load(h)[col:col+1]
        score=np.ascontiguousarray(j.predict(f,o,weights)[0,:,0])
        param=digest(weights.tobytes())
    rank=(z*2.-1.)@score/z.shape[1]
    allowed=np.ones(len(z),bool) if free else (
        (bank[:,0]==bank[anchor,0])&(bank[:,1]==bank[anchor,1]))
    ix=[int(i)for i in np.argsort(-rank,kind='stable')if allowed[i]]
    seeds=[i for i in ix if not bank[i,0]][:4]
    best=bank[ix[0]]
    prior=float(rank[ix[0]])
    opt=prior
    trace={}
    if seeds:
        out,val,trace=geometry(x,y,search.paths(),score,bank[seeds],free)
        if val>prior+1.e-10:
            opt,best=val,out
    require(free or best[:2].tolist()==bank[anchor,:2].tolist(),'fixed decision')
    return search.unpack(best),dict(w,method=method,model=param,h=h,
               anchor=search.unpack(bank[anchor]),base=search.unpack(bank[ix[0]]),
               starts=seeds,novel=not bool(np.any((bank==best).all(1))),rank=rank.tolist(),
               before=prior,after=opt,trace=trace,estimate=digest(score.tobytes()))


def candidates(h,x,y):
    prefix=digest(canonical([x,y]))
    result={}
    inputs,c=measure(prepare,x,y)
    for m in (*MODES,'identity'):
        if m=='identity':
            inputs,c=measure(prepare,x,y)
        (s,w),v=measure(synthesize,h,x,y,inputs,'protected' if m=='identity' else m)
        result[m]=fit.package(s,w,total(c,v),prefix)
    require(all(result['identity'][k]==result['protected'][k] for k in ('work','raw')),'repeat')
    return result


def unit(t,r):
    h=t['g']-FIRST
    a=fit.unit(t,lambda x,y:candidates(h,x,y),'protected')
    for suffix in ('','-cold'):
        ref=r['arms']['consensus'+suffix]
        for m in MODES:
            v=a['arms'][m+suffix]['work']
            require(v['anchor']==ref['s'] and v['proposals']==ref['work']['proposals'],'anchor')
    return a


if __name__=='__main__':
    for b in sys.argv[1:]:
        t,r=read('buy-'+b),read('base-'+b)
        archive('project-'+b,lambda g,k:unit(t[g,k],r[g,k]))
