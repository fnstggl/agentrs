"""Branch from one actual selected graph. Generate and retain each permitted revision."""
from functools import lru_cache
import json,sys,gzip
import numpy as np
from .records import FIRST,CACHE,path,commit_once,pack,read,archive,digest,canonical,measure,require
from .port import OPEN,history,price
from .generate import infer
from .train import load
from .rank import load as load_rank,predict
from .edits import explore
from .preserve import emit
from .release import expand
from .solve import total
from .head import fit
from lab.condition import execute

ALT=518100


@lru_cache(1)
def prior(group):
    def create():
        return load(group,'live',10000),load_rank(group,'both')
    return measure(create)


def solve(x,y,models):
    history(x,y,len(x))
    (net,h),sel=models
    w,log=infer(net,x,y)
    bank,mask,features,_,_,_,z=explore([w],[x],[y])
    v=predict(features,sel)[0]
    ids=np.flatnonzero(mask[0])
    j=int(ids[v[ids].argmax()])
    d=emit(bank[0,j].astype(int).tolist())
    require(np.array_equal(z[0,j],execute(expand(d['raw']),x)),'arithmetic')
    return dict(d,proposer=h,prior=sel[3],index=j,forecast=log['forecast'],
                candidates=digest(bank.tobytes()),scores=digest(v.tobytes()))


def decide(x,y,a,b):
    def likelihood(q):
        z=execute(expand(q['raw']),x)
        return float(np.logaddexp.reduce(fit(z,y)['ll'])-np.log(6))
    scores=list(map(likelihood,(a,b)))
    return dict(support=scores,replaced=scores[1]>scores[0])


def trials(t,extra):
    x,y=t['x'],t['y']
    history(x,y,32)
    ids=dict(actual=list(range(32)),replay=list(range(16))*2,neutral=list(range(16))+[0,1]*8)
    if extra:
        ids['withhold']=list(range(24))+list(range(8))
    else:
        ids['late']=list(range(16))+list(range(8))+list(range(16,24))
    return {key:([x[i] for i in steps],[y[i] for i in steps]) for key,steps in ids.items()}


def experiment(t,g,extra=False,source=None):
    models,fee=prior(g)
    v,first=measure(solve,t['x'][:16],t['y'][:16],models)
    original=dict(v,cost=total(first,fee))
    if not extra:
        require(v['sha']==source['arms']['both']['sha'],'early release')
        original['cost']=source['arms']['both']['cost']
    rows={}
    for branch,(x,y) in trials(t,extra).items():
        out={}
        for n in (24,32):
            a,d=x[:n],y[:n]
            r,c=measure(solve,a,d,models)
            decision,dc=measure(decide,a,d,v,r)
            if not extra and n==32 and branch=='actual':
                require(r['sha']==source['arms']['both-cold']['sha'],'fresh release')
            out[str(n)]=dict(prefix=digest(canonical([a,d])),fresh=r,choice=decision,
                      fresh_cost=total(c,fee),revised_cost=total(c,fee,dc),compare=dc)
        rows[branch]=out
    return dict(g=t['g'],k=t['k'],sha=t['sha'],source=original,early=first,load=fee,branches=rows)


def special(r,k,change):
    return dict(gains=([-4]*4+[4]*5) if change else [4]*9,rho=r,change=k=='Flux',a=50,b=34)


def probe(g,r,k,change):
    from .host import port
    sensor=port(special(r,k,change),np.random.default_rng(g+100000).random((32,8)))
    x=OPEN*12+[[0]*8,[1]*8]*4
    y=[sensor(w) for w in x]
    return dict(x=x,y=y,sha=digest(canonical([x,y])),prices={str(n):price(n) for n in (16,32)})


def generate(g):
    out=[]
    for r in (3,4):
        for k in ('Filter','Flux'):
            for change in (False,True):
                p,c=measure(probe,g,r,k,change)
                t=dict(g=g,k=k,**p,cost=c)
                v=experiment(t,g-ALT,True)
                out.append(dict(tape=t,fit=v,r=r,change=change))
                if change:
                    base=out[-2]
                    require(t['y'][:24]==base['tape']['y'][:24] and
                            v['source']['sha']==base['fit']['source']['sha'],'twins')
    return out


def extra_archive(stage,fn):
    if path(stage).exists():
        return extra_read(stage)
    out=[]
    for g in range(ALT,ALT+8):
        p=CACHE/stage/f'{g}.json'
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            commit_once(p,canonical(fn(g)))
        out.append(dict(g=g,rows=json.loads(p.read_bytes())))
        print(stage,g,flush=True)
    commit_once(path(stage),pack(out))
    return out


def extra_read(stage):
    t=json.loads(gzip.decompress(path(stage).read_bytes()))
    require([z['g'] for z in t]==list(range(ALT,ALT+8)) and all(len(z['rows'])==8 for z in t),'groups')
    return t


if __name__=='__main__':
    if sys.argv[1]=='common':
        ts=read('tapes-horizon')
        old=read('preserve-horizon')
        archive('late',lambda g,k:experiment(ts[g,k],g-FIRST,False,old[g,k]))
    else:
        require(sys.argv[1]=='twins','mode')
        extra_archive('twins',generate)
