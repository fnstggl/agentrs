"""Learned ranking with explicit, paid simulation work for a later calibration."""
import json
import sys
import numpy as np
from lab.joints import LEVELS
from .interface import history
from .records import (ROOT, BUYERS, measure, eligible, archive, path, receipt, read,
                      setup, digest, canonical, require)
from .infer import design,head_grid,posterior
from .seek import POLICIES,prior
from .synthesis import Workspace,N,pair,eligible_indices,export
from .design import pair as joint

DRAWS = 256
MODES = ('plan','future','repeated','flat','scrambled','known')
BUY = BUYERS+POLICIES


def all_heads(ones):
    # Given the total positive responses, choose each bin count and positive count.
    # Fill inaccessible cells too but never use them.
    counts,hits = np.indices((33,33))
    a,b = LEVELS.T
    yes = hits[...,None]
    no = counts[...,None]-yes
    p = ((a**np.maximum(0,ones-yes))*((1-a)**np.maximum(0,32-ones-no))
         *(b**yes)*((1-b)**np.maximum(0,no)))
    return p@LEVELS/p.sum(axis=2,keepdims=True)


class Planner(Workspace):
    def __init__(self):
        super().__init__()
        self.cov = self.goals.T@self.goals/len(self.goals)
        self.heads = np.stack([all_heads(i) for i in range(33)])
        tests = [[3,4]]+[[i,2+j,joint(k)] for k in range(5)
                         for i in range(2) for j in range(2)]
        self.basis = design(self.tokens,tests)
        rng = np.random.Generator(np.random.PCG64(244006))
        self.strata = (np.arange(DRAWS)+rng.random(DRAWS))/DRAWS
        self.sampling = np.array([rng.choice(21,size=16,replace=False) for _ in range(DRAWS)])
        self.epsilon = rng.random((DRAWS,16))

    def stats(self):
        return dict(super().stats(),future_bytes=sum(a.nbytes for a in (
            self.cov,self.heads,self.basis,self.strata,self.sampling,self.epsilon)),
            products=self.cov.size*len(self.goals),draws=DRAWS,
            stream=digest(self.strata.tobytes()+self.sampling.tobytes()+self.epsilon.tobytes()))

    def sample(self,w,z,repeat):
        cdf = np.cumsum(w.ravel())
        index = np.searchsorted(cdf,self.strata*cdf[-1],side='right')
        truth,cal = np.divmod(index,len(LEVELS))
        if repeat:
            label = z[:,truth].T
        else:
            label = self.basis[self.sampling,truth[:,None]]
        p = LEVELS[cal[:,None],label.astype(int)]
        return truth,cal,self.epsilon<p

    def changes(self,ids,z,y,h,simulation,repeat):
        # Only hypothetical later observations enter these counts.
        truth,cal,reply = simulation
        base = z[:,ids].astype(float)
        if repeat:
            count = 2*base.sum(axis=0)[None,:]
            positives = (reply+np.array(y,dtype=int))@base
        else:
            n = np.zeros((DRAWS,21))
            a = np.zeros_like(n)
            n[np.arange(DRAWS)[:,None],self.sampling] = 1
            a[np.arange(DRAWS)[:,None],self.sampling] = reply
            count = base.sum(axis=0)+n@self.basis[:,ids]
            positives = y@base+a@self.basis[:,ids]
        total = reply.sum(axis=1)+sum(y)
        head = self.heads[total[:,None],count.astype(int),positives.astype(int)]
        # E of the displayed latent probability and the same moment times z.
        p = LEVELS[cal,0,None]
        d = LEVELS[cal,1,None]-p
        freq = self.freq[ids]
        mu = p+d*self.freq[truth,None]
        cross = p*freq+d*self.cov[np.ix_(truth,ids)]
        def partial(u,v):
            return u*(u-2*mu)+(v-u)*((v+u)*freq-2*cross)
        delta = partial(head[:,:,0],head[:,:,1])-partial(h[ids,0],h[ids,1])
        return delta.mean(axis=0),delta.std(axis=0),head

    def choose_plan(self,x,y,pi,mode):
        history(x,y,16)
        tag = {'flat':'flat','scrambled':'scramble','known':'known'}.get(mode,'seeker')
        z = design(self.tokens,x)
        w = posterior(z,y,prior(tag,pi))
        nominated = pair(w)
        ids = eligible_indices(nominated,'full' if mode=='known' else 'live')
        h = head_grid(z,y)
        current = self.risk(h,w,False)[ids]
        repeat = mode=='repeated'
        simulation = self.sample(w,z,repeat)
        change,sd,heads = self.changes(ids,z,y,h,simulation,repeat)
        value = current+(1 if mode=='future' else .5)*change
        q = int(np.argmin(np.round(value,12)))
        j = int(ids[q])
        info = dict(index=j,baseline=int(ids[np.argmin(np.round(current,12))]),
                    prior=tag,pair=nominated,count=len(ids),draws=DRAWS,
                    simulations=DRAWS*16,refits=len(ids)*DRAWS,risk=float(current[q]),
                    change=float(change[q]),score=float(value[q]),spread=float(sd[q]),
                    winning_head=h[j].tolist(),posterior=digest(w.tobytes()),
                    scenarios=digest(b''.join(a.tobytes() for a in simulation)),
                    membership=digest(ids.tobytes()),risk_vector=digest(value.tobytes()),
                    continuations=digest(heads[:,q].tobytes()))
        return dict(export(j,'intact'),info=info)


def init():
    model = Planner()
    return model,model.stats()


def fit(model,x,y,p):
    # The fitting boundary receives a 16-word copy and no reference to future data.
    history(x,y,16)
    prefix = digest(canonical([x,y]))
    arms = {}
    for mode in MODES:
        rec,cost = measure(model.choose_plan,x,y,p,mode)
        arms[mode] = {'16':dict(rec,cost=cost,within=eligible(cost),prefix=prefix)}
    source = arms['plan']['16']
    j = source['info']['index']
    for edit in ('cut','sham','restore'):
        rec,cost = measure(export,j,'intact' if edit=='restore' else edit)
        valid = eligible(cost) and source['within'] and cost['cpu']+source['cost']['cpu']<=10
        arms['plan_'+edit] = {'16':dict(rec,cost=cost,within=valid,prefix=prefix,
                                  info=dict(index=j,base=source['hash']))}
    return arms


def main(b):
    require(b in BUY,'buyer')
    tag = 'forecast-'+b
    if path(tag).exists():
        read(tag)
        return
    t = read('tapes-'+b)
    training = json.loads((ROOT/'learning.json').read_bytes())
    model = setup(tag,init)
    def row(g,k):
        p = training[g-340200]
        require(p['h']==g-340200,'prior')
        own = t[g,k]
        data = own['data']
        arms = fit(model,data['x'][:16],data['y'][:16],p['priors'])
        return dict(g=g,k=k,sha=own['sha'],practice=digest(canonical(p)),arms=arms)
    archive(tag,row)
    receipt(tag)


if __name__=='__main__':
    main(sys.argv[1])
