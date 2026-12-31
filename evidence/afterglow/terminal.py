"""One exported point per trajectory and survival strategy. No goal queries."""
import sys
import numpy as np
from . import survivors as s,walk,search,retrain,train,port
from .fit import package
from .records import require,digest,canonical,read,archive,total,measure,FIRST

NAMES=('learning','exchange','unweighted','medoid','soft','early','middle','zero','stable')
BOTH=('joint','uniform')


def proposals(start,x,y,preparation,m,reference=None):
    if preparation is None:
        return search.pack(start)[None],None
    actions,score,log=preparation
    packed=search.pack(start)
    prior=score[m]
    block,keep,trace,stats=s.recover(packed,x,y,prior)
    tape=[digest(t.tobytes()) for t in trace]
    if reference:
        require(tape==reference['work']['trace'] and stats.tolist()==reference['work']['log'] and
                reference['s']==search.unpack(block[0]),'identical walk')
    r=np.random.default_rng([933122,len(x)])
    future=r.integers(8192,size=(1,4,6))
    future[0,1]=future[0,0]
    future[0,1,0]^=32
    f=s.describe(block[None],keep[None],np.array([x]),np.array([y]),future)
    details=dict(trace=digest(canonical(tape)),bank=digest(block.tobytes()),unique=int(keep.sum()),
                 retained=digest(keep.tobytes()),features=digest(f[0].tobytes()),
                 forecast=digest(f[1].tobytes()),risks=digest(np.stack(f[2]).tobytes()),
                 losses=digest(f[3].tobytes()),work=stats.tolist())
    return block,(keep[None],f,details)


def choose(h,start,x,y,preparation,m,reference=None):
    block,context=proposals(start,x,y,preparation,m,reference)
    if context is None:
        return {name:(start,dict(index=0,unique=1)) for name in NAMES}
    keep,f,detail=context
    p={b:retrain.load(h,b) for b in train.STOPS}
    ix=s.predict(f,p[100],keep)
    for name,b in [('early',1),('middle',10),('zero',0)]:
        ix[name]=s.predict(f,p[b],keep)['learning']
    # Keep the *initial* graph on a numerical tie with the best visit.
    ix['stable']=np.array([len(block)-1 if f[3][0,-1]<=f[3][0,0]+1.e-7 else 0])
    out={}
    for name,ids in ix.items():
        j=int(ids[0])
        require(keep[0,j] or name=='stable','duplicate')
        out[name]=(search.unpack(block[j]),dict(detail,index=j,score=float(f[3][0,j]),
                                                 models=train.seal(p)))
    return out


def unit(t,z,r):
    h=t['g']-FIRST
    require(all((j['g'],j['k'],j['sha'])==(t['g'],t['k'],t['sha']) for j in (r,z)) and
            t['sha']==digest(canonical([t['x'],t['y']])),'input')
    arms={}
    for n,suffix in ((16,''),(32,'-cold')):
        x,y=t['x'][:n],t['y'][:n]
        v=z['arms']['reheat-minimum'+suffix]
        key=digest(canonical([x,y]))
        require(key==v['prefix'],'basis')
        for m in (*BOTH,'identity'):
            kind='joint' if m=='identity' else m
            start,fee=measure(walk.prepare,h,v['s'],x,y)
            ref=r['arms'][kind+suffix]
            result,bill=measure(choose,h,v['s'],x,y,start,kind,ref)
            if m=='joint':
                saved=result
            if m=='identity':
                require(result==saved,'identical survival')
            for method,(a,w) in result.items():
                if m=='identity' and method!='learning':
                    continue
                if m=='uniform' and method not in ('learning','exchange','medoid','stable'):
                    continue
                name='identity' if m=='identity' else m+'-'+method
                arms[name+suffix]=package(a,dict(w,anchor=v['sha'],visit=ref['sha']),
                                          total(v['cost'],fee,bill),key)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,audit='joint-learning')


if __name__=='__main__':
    for b in sys.argv[1:]:
        t,z,r=[read(p+'-'+b) for p in ('buy','base','walk')]
        archive('last-'+b,lambda g,k:unit(t[g,k],z[g,k],r[g,k]))
