"""Restart multiple interventions from a shared 16-reading inference state."""
import json
import numpy as np
from . import challenge
from .branches import inputs
from .infer import update,design,head_grid
from .fit import emit
from .induce import once
from .synthesis import Workspace,export,mass,pair,eligible_indices
from .records import (ROOT,measure,archive,read,eligible,require,canonical,digest,
                      receipt,setup,path)


def run(model,w,old,x,y):
    z = design(model.tokens,x)
    steps = []
    for i in range(old,len(y)):
        w = update(w,z[i],y[i])
        steps.append(dict(n=i+1,h=digest(w.tobytes())))
    candidates = pair(w)
    ids = eligible_indices(candidates,'live')
    h = head_grid(z,y)
    risk = model.risk(h,w,False)
    j = int(ids[np.argmin(np.round(risk[ids],12))])
    info = dict(index=j,pair=candidates,count=len(ids),risk=float(risk[j]),
                winning_head=h[j].tolist(),states=steps[-1]['h'])
    rec = dict(export(j,'intact'),info=info,steps=steps)
    return rec,w


def start(model,p,x,y):
    w = np.repeat(mass(p['late'])[:,None]/18,18,axis=1)
    rec,arr = run(model,w,0,x,y)
    return rec,arr.tobytes()


def fork(model,checkpoint,x,y):
    w = np.frombuffer(checkpoint,dtype=np.float64).reshape(-1,18).copy()
    return run(model,w,16,x,y)[0]


def row(t,model,pi):
    x,y = inputs(t,'early')
    (orig,checkpoint),cost = measure(start,model,pi,x,y)
    sha = digest(checkpoint)
    common = orig.pop('steps')
    require(common[-1]['h']==sha,'checkpoint bytes')
    first = dict(orig,cost=cost,within=eligible(cost),prefix=digest(canonical([x,y])))
    arms = dict(early=first,frozen=first)
    for mode in ('revise','suppress','rebuild','pooled','challenge',
                 'repeat','neutral','old','mutate','restore'):
        a,b = inputs(t,mode)
        if mode=='suppress':
            a,b = a[:24],b[:24]
        if mode in ('rebuild','pooled'):
            item,charge = measure(once,model,a,b,pi,'live' if mode=='rebuild' else 'pooled')
        elif mode=='challenge':
            item,charge = measure(lambda:emit(challenge.fit(a,b)))
        else:
            item,charge = measure(fork,model,checkpoint,a,b)
        valid = eligible(charge)
        if mode not in ('rebuild','pooled','challenge'):
            valid = valid and eligible(cost) and charge['cpu']+cost['cpu']<=10
        arms[mode] = dict(item,cost=charge,within=valid,prefix=digest(canonical([a,b])))
    require(arms['restore']['steps']==arms['revise']['steps'] and
            arms['revise']['raw']==arms['restore']['raw']==arms['rebuild']['raw'],'restoration')
    require(arms['revise']['steps'][:8]==arms['suppress']['steps'],'first 24')
    require(arms['revise']['steps'][8:]!=arms['mutate']['steps'][8:],'unreachable late data')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],checkpoint=sha,bytes=len(checkpoint),
                common=common,arms=arms)


def init():
    a = Workspace()
    return a,dict(learned=a.stats(),challenge=challenge.setup())


def main():
    tag = 'late-fits'
    if path(tag).exists():
        read(tag)
        return
    model = setup(tag,init)
    training = json.loads((ROOT/'learning.json').read_bytes())
    t = read('late-tapes')
    archive(tag,lambda g,k:row(t[g,k],model,training[g-340200]['priors']))
    receipt(tag)


if __name__=='__main__':
    main()
