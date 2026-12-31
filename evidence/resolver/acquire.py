"""Question ranking under earned and counterfactual write-rule probabilities."""
from functools import lru_cache
from pathlib import Path
from random import Random
import ctypes as ct
import sys
import json
import numpy as np
from .collect import ROOT,read,archive,buy,measure
from .info import menu
from .product import TERMS
from .syntax import rules
from .induce import forecast
from .predict import priors
from work.route import canonical,digest,require

NAMES = ('earned','neutral','scrambled')


@lru_cache(1)
def core():
    p = Path(__file__).resolve().parents[1]/'work'/'.cache'/'resolver'/'belief.so'
    f = ct.CDLL(str(p)).belief
    f.argtypes = [ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    f.restype = ct.c_int
    return f


def moments(bits,n):
    m = len(rules())
    s,q = np.empty((m,120)),np.empty((m,120,120))
    require(bits.shape==(m*120,) and bits.dtype==np.uint32 and bits.flags.c_contiguous,'prefix')
    require(core()(n,m,bits.ctypes.data,s.ctypes.data,q.ctypes.data)==0,'moments')
    return s,q


def probes():
    r = Random(6810517)
    return [[r.randrange(20) for _ in range(r.randint(12,18))] for _ in range(128)]


def purchase(ask,prior,tag):
    j = NAMES.index(tag)
    p = prior[[0,2,3]]
    horizon = probes()
    future = forecast(horizon,TERMS).astype(float).T.copy()
    r = len(rules())
    x,y,events = [],[],[]
    events.append(dict(n=0,orient=True,forecast=.5))
    x.append([])
    y.append(ask([]))
    bits = np.ones(r*120,dtype=np.uint32)
    plain = 1
    paths = []
    total = 0
    for n in range(1,32):
        s,q = moments(bits,n)
        v = q.sum(2)
        words = menu(n)
        u = forecast(words,TERMS).astype(float)
        # Integrate products only within a clause, since latent hypotheses
        # coincide for both forecasts. The two route draws are independent.
        pure = np.outer(u[:,0],future[0])[None]
        left = u[:,1:].T.copy().reshape(r,120,-1).transpose(0,2,1)
        right = future[1:].reshape(r,120,-1)
        one = (left*s[:,None,:])@right
        many = left@(q@right)
        joint = np.concatenate([plain*pure,np.stack((one,many),axis=1).reshape(2*r,len(u),-1)])
        w = p[:,1:].reshape(len(p),r,2)
        slots = w[:,:,0,None]*s+w[:,:,1,None]*v
        before = np.column_stack((p[:,0]*plain,slots.reshape(len(p),-1)))
        evidence = before.sum(1)
        require(evidence.min()>0,'history')
        post = before/evidence[:,None]
        pred,goal = post@u.T,post@future
        same = (p@joint.reshape(1+2*r,-1)).reshape(len(p),len(u),-1)/evidence[:,None,None]
        covariance = same-pred[:,:,None]*goal[:,None,:]
        den = pred*(1-pred)
        gain = np.divide(np.mean(covariance**2,axis=2),den,out=np.zeros_like(den),where=den>1.e-14)
        choice = np.argsort(-gain.round(12),axis=1,kind='stable')[:,:2]
        order = int(choice[j,0])
        query = words[order]
        response = 1-pred if y[0] else pred
        event = dict(n=n,menu=digest(canonical(words)),prior=digest(bits.tobytes()),
                evidence=evidence.tolist(),choice=choice.tolist(),index=order,
                forecast=response.tolist(),gain=gain.tolist(),voting=digest(u.tobytes()))
        paths.append(query.copy())
        total+=len(words)
        events.append(event)
        x.append(query)
        y.append(ask(query.copy()))
        yes = u[order]==(y[-1]^y[0])
        bits |= yes[1:].astype(np.uint32)<<n
        plain *= int(yes[0])
    return dict(x=x,y=y,events=events,work=dict(tag=tag,arms=NAMES,prior=p.tolist(),
                 horizon=digest(canonical(horizon)),readings=32,proposals=total,ranked=3*total,
                 evaluations=(total+len(horizon))*len(TERMS),cross=total*128*(2*r+1),
                 triples=31*295240*r,final=digest(bits.tobytes()),plain=plain,
                 repeats=len(paths)-len(set(map(tuple,paths)))))


def run(tag,replay=False):
    require(tag in NAMES,'policy')
    weights = json.loads((ROOT/'learning.json').read_bytes())
    original = read('tapes',tag) if replay else None
    def unit(g,k):
        p = priors(weights,(g-593400)%4)
        if not replay:
            return buy(g,k,lambda ask:purchase(ask,p,tag))
        history = original[g,k]['data']
        i = 0
        def ask(w):
            nonlocal i
            require(w==history['x'][i],'first different order '+str(i))
            i+=1
            return history['y'][i-1]
        out,c=measure(purchase,ask,p,tag)
        require(i==32 and canonical(out)==canonical(history),'replay')
        return dict(g=g,k=k,cost=c,sha=digest(canonical(out)),requests=i)
    archive('replay' if replay else 'tapes',tag,unit)


if __name__=='__main__':
    run(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='replay')
