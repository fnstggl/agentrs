"""Persistent candidate set. Construct a less parsimonious challenger when
the selected detector has no remaining competitor. Reopen the causal search
when an observation refutes every survivor.
"""
import time
import numpy as np
from .chamber import (ALL,PLAIN,senses,frontier,say,choose,rise,wordbank,grade,
                      disambiguate,localize,responses,learner,check)

def extra(live,X,Z):
    m=live[0]
    G,j,(g,b)=m
    models=[]
    paid=0
    for i,pair in enumerate(G):
        if j>=0 and i!=j:continue
        other=G[:i]+G[i+1:]
        y=Z-responses([other],X)[0]
        if y.min()<0 or y.max()>1:continue
        variants,n=frontier(senses(pair,np.array(X)),y,start=len(g)+1,
                            limit=min(len(g)+1,5),cap=1200,up_to=8)
        paid+=n
        models.extend((G,i,t) for t in variants)
    return models,paid

def proposals(seed,q):
    return (rise if q==0 else disambiguate if q<3 else wordbank)(seed,q)

def rollout(seed,donor,measure,prefix,script=None,challenge=True,construct=True):
    X=prefix.copy()
    Y=list(map(measure,X))
    work=[0,0,0]
    pool,z,flip=learner(donor,X,Y,work)
    live=[(g,-1,PLAIN) for g in pool]
    events=[]
    for q in range(8):
        offers=proposals(seed,q)
        challengers,fee=[],0
        if challenge and q>=3 and len(live)==1:
            challengers,fee=extra(live,X,z)
        panel=live+challengers
        count=tries=0
        if script is None and construct and q>=3:
            offers,count,tries=splice(panel,offers)
            if live and live[0][1]>=0:
                offers[0]=audit_word(live[0],X,offers[0])
                count+=1
        j,v,c=choose(panel,offers,seed) if script is None else (script[q],0,0)
        x=offers[j]
        pred=[]
        if panel:
            # Store two actual pre-purchase forecasts with maximal disagreement.
            sample=panel[::(len(panel)+95)//96]
            if all(k<0 for _,k,_ in sample):
                M=responses([g for g,k,t in sample],[x])[:,0]
            else:M=np.array([say(m,[x])[0] for m in sample])
            r=int(np.argmax((M!=M[0]).sum(1)))
            pred=[M[0].tolist(),M[r].tolist()]
        X.append(x)
        Y.append(measure(x))
        z=grade(Y,donor,X,flip)
        tried=[0,0,0]
        if q<3:
            p=responses(pool,[x])[:,0]
            pool=[g for g,k in zip(pool,(p==z[-1]).all(1)) if k]
            survivors=[(g,-1,PLAIN) for g in pool]
        else:
            survivors=[m for m in panel if np.array_equal(say(m,[x])[0],z[-1])]
        carried=len(survivors)
        if q>=3 and not survivors:
            survivors,tried=localize(pool,X,z)
        events.append([j,len(live),len(challengers),fee,v,c,carried,tried,len(survivors),pred,count,tries])
        live=survivors
    live.sort(key=lambda m:len(m[2][0]))
    return (live[0] if live else ((),-1,PLAIN)),X,Y,events,work

def batch(donor,X,Y,budget,states):
    # Eight monotone commissioning rows plus three one-cycle trials,
    # same in all arms. Account fresh search on every later reply.
    work=[0,0,0]
    pool,_,flip=learner(donor,X[:8],Y[:8],work)
    z=grade(Y,donor,X,flip)
    if pool:
        ok=(responses(pool,X[8:11])==z[8:11]).all((1,2))
        pool=[g for g,k in zip(pool,ok) if k]
    live,c=localize(pool,X,z,budget,states)
    live.sort(key=lambda m:len(m[2][0]))
    return (live[0] if live else ((),-1,PLAIN)),work+c,len(live)

def library(donor,X,Y):
    # Exhaustive reranking over feasible ordinary wirings in the retained pool.
    work=[0,0,0]
    gs,_,flip=learner(donor,X[:8],Y[:8],work)
    if not gs:return ((),-1,PLAIN),0
    z=grade(Y,donor,X,flip)
    best=(float('inf'),-1)
    for i in range(0,len(gs),400):
        err=(responses(gs[i:i+400],X)!=z).sum((1,2))
        best=min(best,(int(err.min()),int(err.argmin())+i))
    return (gs[best[1]],-1,PLAIN),len(gs)

def splice(panel,offers):
    """Find separating words among competing machines with the same
    wiring and locus, then realize them as actual control inputs.
    Equal guards on the other components cancel in the comparison.
    """
    if len(panel)<2:return offers,0,0
    by={}
    seen=set()
    plans=[]
    attempts=0
    for G,j,t in panel:
        if j<0:continue
        if (G,j) not in by:
            by[G,j]=t
            continue
        f,u=by[G,j]
        g,v=t
        todo=[(0,0,[])]
        met={(0,0)}
        path=None
        for a,b,p in todo:
            for e in (0,1,2):
                attempts+=1
                s,r=f[a][e],g[b][e]
                if u[s]!=v[r]:
                    path=p+[e]
                    break
                if (s,r) not in met:
                    met.add((s,r))
                    todo.append((s,r,p+[e]))
            if path:break
        if path is None:continue
        inlet,outlet=G[j]
        # Fill by all high, drain by all low, otherwise set one outlet
        # bit that cannot complete the entire inlet conjunction.
        quiet=next((1<<i for i in range(16) if (1<<i)&outlet and (1<<i)!=inlet),None)
        if quiet is None and 0 in path:continue
        w=tuple((quiet,ALL,0)[a] for a in path)
        if w not in seen and len(w)<=32:plans.append(w)
        seen.add(w)
        if len(plans)>=12:break
    bundle=offers.copy()
    for i,w in enumerate(plans):
        bundle[i]=list(w)+bundle[i][len(w):]
    return bundle,len(plans),attempts

def audit_word(model,X,offer):
    """Roll out the proposed component. Exercise rare two-action paths
    from each inferred state, considering reachable states only."""
    G,j,(g,y)=model
    if j<0:return offer
    a,b=G[j]
    neutral=next((1<<i for i in range(16) if (1<<i)&b and (1<<i)!=a),None)
    if neutral is None:return offer
    counts=np.zeros((len(g),3,3),int)
    for row in senses((a,b),np.asarray(X)):
        s=0
        for u,v in zip(row,row[1:]):
            counts[s,u,v]+=1
            s=g[s][u]
    s=0
    words=[]
    for i in range(16):
        best=min((int(counts[s,u,v]),int(counts[g[s][u],v].min()),
                  (int(offer[i])+u*3+v)%9,u,v) for u in range(3) for v in range(3))
        u,v=best[-2:]
        counts[s,u,v]+=1
        s=g[g[s][u]][v]
        words.extend([(neutral,ALL,0)[u],(neutral,ALL,0)[v]])
    return words
