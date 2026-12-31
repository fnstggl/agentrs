"""One compositional step after a cold fit. Only public arrays at inference."""
import sys
import numpy as np
from . import credit as c,train,search,port
from .records import measure,total,require,digest,canonical,archive,read,FIRST
from .fit import package

CONDITIONS=('learned','marginal','shuffled','paid','likelihood','random-pair',
            'n0','n100','n1000')


def candidates(s):
    if s[0]<2:
        return np.empty((0,4),int)
    t=c.EDITS[c.EDITS[:,2]<(5 if s[0]==3 else 2)]
    return np.concatenate([np.column_stack([np.full(len(t),p),t]) for p in range(8)])


def alternatives(s,x,y):
    actions=candidates(s)
    block=c.compose(search.pack(s)[None],actions[None])
    r=np.random.default_rng([87433,len(x)])
    synth=r.integers(8192,size=(1,4,6))
    synth[:,1]=synth[:,0]
    synth[:,1,0]^=32
    f=c.describe(block,actions[None],np.array([x]),np.array([y]),synth)
    count=len(actions)
    logs=dict(proposals=count,alternatives=len(block[0]),synthetic=synth[0].tolist(),
              edits=digest(actions.tobytes()),candidates=digest(block.tobytes()),
              forecasts=train.seal(f),evaluations=(len(x)+4)*len(block[0]))
    return actions,block[0],f,logs


def select(h,condition,actions,block,f):
    b={'n0':0,'n100':1,'n1000':10}.get(condition,100)
    params=train.load(h,b)
    scores=c.estimates(params,f)
    label='learned' if condition.startswith('n') else condition
    if condition=='random-pair':
        z=np.random.default_rng(69616).random((1,len(actions)))
    else:
        z=scores[label]
    j=int(c.choose(z)[0])
    idx=2*len(actions)+j if j else 0
    log=dict(step=b,parameters=train.seal(params),index=j,trial=idx,
             rank=digest(z.tobytes()),maximum=float(z.max()),
             action=actions[j-1].tolist() if j else [],
             loss=[float(f['loss'][0,i]) for i in (0,idx)])
    return search.unpack(block[idx]),log


def deploy(h,s,x,y,conditions=CONDITIONS):
    port.check(x,y)
    port.valid(s)
    out={}
    if s[0]<2:
        for m in conditions:
            out[m]=(s,dict(index=0,action=[],proposals=0))
        return out
    actions,block,f,logs=alternatives(s,x,y)
    for m in conditions:
        result,event=select(h,m,actions,block,f)
        out[m]=(result,dict(logs,**event))
    return out


def replay(h,x,y):
    _,work=search.solve(x,y,20,6600,1)
    s=work['minimum']
    result=deploy(h,s,x,y)
    return s,work,result


def unit(t,z):
    require((t['g'],t['k'],t['sha'])==(z['g'],z['k'],z['sha']) and
            t['sha']==digest(canonical([t['x'],t['y']])),'pair')
    h=t['g']-FIRST
    arms={}
    for n,suffix in ((16,''),(32,'-cold')):
        x,y=t['x'][:n],t['y'][:n]
        key=digest(canonical([x,y]))
        v=z['arms']['reheat-minimum'+suffix]
        require(key==v['prefix'],'basis')
        choices,cost=measure(deploy,h,v['s'],x,y)
        (s,work,check),fee=measure(replay,h,x,y)
        require(s==v['s'] and work==v['work'] and choices==check,'proposal identity')
        # Charge each arm for scoring every counterfactual and all nominations.
        for m,(selection,log) in choices.items():
            arms[m+suffix]=package(selection,dict(log,anchor=v['sha']),total(v['cost'],cost),key)
        a,log=check['learned']
        arms['identity'+suffix]=package(a,dict(log,anchor=v['sha']),fee,key)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,audit='learned')


if __name__=='__main__':
    for b in sys.argv[1:]:
        t,z=read('buy-'+b),read('base-'+b)
        archive('edit-'+b,lambda g,k:unit(t[g,k],z[g,k]))
