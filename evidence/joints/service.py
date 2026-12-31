"""Deadline comparison with ordinary caching and direct, optimized batch fitting."""
import json
import numpy as np
from lab.joints import LEVELS,execute,fit
from .synthesis import Workspace,mass,pair,eligible_indices,export,N
from .infer import design,posterior,update
from .records import (ROOT,read,receipt,setup,measure,eligible,archive,path,
                      canonical,digest,require)

NAMES = ('live','reset','counts','cache','batch')
DEADLINES = {'multi':(4,8,16,32),'final':(32,)}


class Service(Workspace):
    def __init__(self):
        super().__init__()
        self.grid = {}
        for n in DEADLINES['multi']:
            total,v,k = np.indices((n+1,)*3)[...,None]
            a,b = LEVELS.T
            # v positive clean, k both positive. Impossible slots unused.
            p = ((a**np.maximum(0,total-k))*((1-a)**np.maximum(0,n-total-v+k))
                 *(b**k)*((1-b)**np.maximum(0,v-k)))
            self.grid[n] = (p,(p@LEVELS)/p.sum(axis=-1,keepdims=True))

    def stats(self):
        return dict(super().stats(),lookup_bytes=sum(a.nbytes+b.nbytes for a,b in self.grid.values()))


class Worker:
    def __init__(self,model,prior,name):
        self.model,self.name = model,name
        self.prior = mass(prior)
        self.x,self.y = [],[]
        self.memo = {}
        if name=='live':
            self.w = np.repeat(self.prior[:,None]/18,18,axis=1)
        if name in ('counts','cache','live'):
            self.v,self.k = np.zeros((2,N),dtype=np.int32)

    def observe(self,x,y):
        self.x.append(x.copy())
        self.y.append(y)
        if self.name in ('reset','batch'):
            return
        key = bytes(x)
        row = self.memo.get(key)
        if row is None:
            row = design(self.model.tokens,[x])[0]
            if self.name=='cache':
                self.memo[key] = row
        self.v += row
        if y:
            self.k += row
        if self.name=='live':
            self.w = update(self.w,row,y)

    def retained(self):
        size = self.prior.nbytes+len(canonical([self.x,self.y]))
        if self.name in ('counts','cache','live'):
            size += self.v.nbytes+self.k.nbytes
        if self.name=='live':
            size += self.w.nbytes
        return size+sum(len(key)+v.nbytes for key,v in self.memo.items())

    def decision(self):
        n = len(self.x)
        total = sum(self.y)
        if self.name in ('reset','batch'):
            z = design(self.model.tokens,self.x)
            v,k = z.sum(axis=0),self.y@z
        else:
            v,k = self.v,self.k
        table,heads = self.model.grid[n]
        if self.name=='live':
            w = self.w
        elif self.name=='reset':
            w = posterior(z,self.y,self.prior)
        else:
            w = self.prior[:,None]*table[total,v,k]
            w /= w.sum()
        ids = eligible_indices(pair(w),'live')
        risk = self.model.risk(heads[total,v,k],w,False)
        j = int(ids[np.argmin(np.round(risk[ids],12))])
        result = export(j,'intact')
        clean = execute(result['raw'],self.x)
        head = fit(clean,self.y)
        result.update(head=head.tolist(),index=j,prefix=digest(canonical([self.x,self.y])),
                      retained_bytes=self.retained(),cache_entries=len(self.memo))
        # Include framing and serialization of the actual public answer.
        result['response_bytes'] = len(canonical([result['raw'],result['head']]))
        return result


def serve(model,prior,name,stream,deadlines):
    worker = Worker(model,prior,name)
    output = {}
    for n,(word,bit) in enumerate(stream,1):
        worker.observe(word,bit)
        if n in deadlines:
            output[str(n)] = worker.decision()
    return output


def row(t,model,prior):
    tests = {}
    idx = (t['g']-340200)*5+('Plain','Reverse','Rewire','Mesh','Stop').index(t['k'])
    schedules = ('multi','final') if t['g']%2==0 else ('final','multi')
    order = list(NAMES[idx%5:]+NAMES[:idx%5])
    x,y = t['data']['x'],t['data']['y']
    for schedule in schedules:
        runs = {}
        for name in order:
            decisions,cost = measure(serve,model,prior,name,zip(x,y),DEADLINES[schedule])
            runs[name] = dict(decisions=decisions,cost=cost,within=eligible(cost),
                              payload=max(v['retained_bytes'] for v in decisions.values()))
        tests[schedule] = runs
    return dict(g=t['g'],k=t['k'],sha=t['sha'],tests=tests,order=order,schedules=schedules)


def init():
    model = Service()
    return model,model.stats()


def main():
    if path('service').exists():
        read('service')
        return
    data = json.loads((ROOT/'learning.json').read_bytes())
    t = read('tapes-seeker')
    model = setup('service',init)
    archive('service',lambda g,k:row(t[g,k],model,data[g-340200]['priors']['late']))
    receipt('service')


if __name__=='__main__':
    main()
