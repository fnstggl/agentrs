"""Diagnostic only. Measure unchosen states with no refitting on goal outcomes."""
import sys
import numpy as np
from .records import read,archive,measure,require,canonical,digest
from . import host,port

SOURCE,TARGET=np.array(port.PAIRS,np.uint8).T
BITS=(1<<np.arange(6)).astype(np.uint8)


def simulate(inp,options):
    x=np.asarray(inp)
    p=np.asarray([q for m,q in options])
    change=np.array([m==3 for m,q in options])[:,None]
    state=np.zeros((len(p),len(x),6),np.uint8)
    ans=np.zeros((len(p),*x.shape),np.uint8)
    i=np.arange(len(p))[:,None]
    j=np.arange(len(x))
    for t,k in enumerate(x.T):
        code=p[:,k]
        a,b=SOURCE[code],TARGET[code]
        dest=state[i,j,b]
        conflict=(dest&BITS[a])!=0
        ans[:,:,t]=conflict
        state&=np.where(change&conflict,~BITS[a],255)[:,:,None].astype(np.uint8)
        right=state[i,j,b]|BITS[b]
        adjust=((state&BITS[a][:,:,None])!=0)|(a[:,:,None]==np.arange(6))
        state|=(adjust&(~conflict|change)[:,:,None])*right[:,:,None]
    return ans


def score(t,options,n,goal,gold):
    paid=simulate(t['x'][:n],options)
    miss=(paid!=np.asarray(t['y'][:n])).sum((1,2))
    loss=np.minimum(miss,n*24-miss)
    h=miss>n*12
    pred=simulate(goal,options)^h[:,None,None]
    hits=(pred==gold).sum((1,2))
    return dict(paid=loss.tolist(),hits=hits.tolist(),best=int(hits.max()),
                chosen=int(hits[loss.argmin()]),met=int((hits>=.95*gold.size).sum()))


def inspect(t,data,grades,methods):
    g,k=t['g'],t['k']
    goal=host.goals(g)
    target,h=host.device(g,k)
    gold=host.goal_bits(target,h,goal)
    result={}
    require(data['sha']==t['sha']==grades['sha'],'source')
    for arm in methods:
        z=data['arms'][arm]
        w=z['work']
        if 'terminal' not in w:
            result[arm]=dict(search=False)
            continue
        n=32 if arm.endswith('-cold') else 16
        sets=w['terminal']
        final=score(t,[[p[0],p[1:31]] for p in sets],n,goal,gold)
        if 'rank' in w:
            final['chosen']=final['hits'][w['rank']]
        require(final['paid']==[p[31] for p in sets] and
                grades['arms'][arm][str(n)]['hits']==final['chosen'],'terminal repricing')
        initial=None
        if 'initial' in w:
            pool=[[m,r] for m,q in enumerate(w['initial'],2) for r in q]
            initial=score(t,pool,n,goal,gold)
        result[arm]=dict(search=True,final=final,initial=initial)
    return dict(g=g,k=k,sha=t['sha'],arms=result)


def run(stage,name,methods):
    t=read('buy-'+name)
    data=read(stage+'-'+name)
    grades=read('grade-'+stage+'-'+name)
    def inspect_one(g,k):
        z,c=measure(inspect,t[g,k],data[g,k],grades[g,k],methods)
        return dict(z,cost=c)
    archive('bank-'+stage+'-'+name,inspect_one)


if __name__=='__main__':
    names=sys.argv[1:]
    for name in names:
        run('learn',name,['live','disabled','shift','live-cold','live-long-cold'])
        run('fit',name,['anneal','anneal-cold'])
