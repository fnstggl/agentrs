"""Compose one-part predicates into local programs on novel multi-part assemblies."""
from itertools import product
from random import Random
import numpy as np
from lab.joints import LEVELS,build
from .predicate import GROUPS
from .infer import compile_bits,design,head_grid,update,forecast,RISK
from .design import random_words
from .records import require,digest,canonical

STRUCTURES = [(False,m) for group in GROUPS for m in product(group,repeat=5)]
STRUCTURES.append((True,(15,)*5))
N = len(STRUCTURES)
ENDS = np.cumsum([0]+[len(g)**5 for g in GROUPS])
STATIC = tuple(Random(514301).sample(range(6),2))
LOTTERY = np.array(Random(514302).sample(range(N-2),N-2))
ARMS = ('live','uniform','early','shuffled','untrained_proposal','untrained_ranking',
        'full','random','random_binding','direct','pooled')
EDITS = ('cut','sham','restore')


def mass(w):
    a = np.empty(N)
    for p,i,j in zip(w,ENDS[:-1],ENDS[1:],strict=True):
        a[i:j] = .4*p/(j-i)
    a[-2] += .4
    a[-1] = .2
    require(abs(a.sum()-1)<1e-12,'invalid learned distribution')
    return a


def marginal(w):
    return np.add.reduceat(w.sum(axis=1),ENDS)


def pair(w):
    return np.argsort(-np.round(marginal(w)[:6],13),kind='stable')[:2].tolist()


def eligible_indices(nominated,scheme):
    if scheme in ('full','pooled'):
        return np.arange(N)
    ids = np.arange(N)
    keep = ids>=N-2
    for i in nominated:
        keep[ENDS[i]:ENDS[i+1]] = True
    out = ids[keep]
    if scheme=='random_binding':
        out = np.r_[np.sort(LOTTERY[:len(out)-2]),ids[-2:]]
    return out


def pooled(z,y,prior):
    hits = np.asarray(y)@z
    n = z.sum(axis=0)
    a,b = LEVELS.T
    freq = hits[:,None]
    pos = n[:,None]
    neg = sum(y)-freq
    full = prior[:,None]*(a**neg)*((1-a)**(len(y)-pos-neg))*(b**freq)*((1-b)**(pos-freq))
    return full/full.sum()


class Workspace:
    def __init__(self):
        require(len(set(STRUCTURES))==N==2147,'distinct syntax')
        self.tokens = compile_bits(STRUCTURES)
        self.integration = random_words(418866,RISK,True)
        self.goals = design(self.tokens,self.integration).astype(float)
        self.freq = self.goals.mean(axis=0)

    def stats(self):
        return dict(structures=N, groups=GROUPS, ends=ENDS.tolist(), integration=RISK,
                    digest=digest(canonical(self.integration)), setup_bytes=self.tokens.nbytes
                    +self.goals.nbytes+self.freq.nbytes, proposals=digest(canonical(STRUCTURES)))

    def risk(self,h,w,fresh):
        mean = forecast(self.goals,w)
        if fresh:
            pred = h[:,0]+self.goals*(h[:,1]-h[:,0])
            return np.square(pred-mean[:,None]).mean(axis=0)
        u,v = h.T
        return (u*u-2*u*mean.mean()+mean@mean/RISK+
                (v-u)*((v+u)*self.freq-2*(mean@self.goals)/RISK))

    def choose(self,x,y,priors,arm,trace=False):
        require(arm in ARMS,'arm')
        tag = dict(uniform='uniform',early='early',shuffled='late_shuffled').get(arm,'late')
        prior = mass(priors[tag])
        z = design(self.tokens,x)
        events = []
        def online(base,record):
            w = np.broadcast_to(base[:,None]/len(LEVELS),(N,len(LEVELS)))
            for i,(r,b) in enumerate(zip(z,y,strict=True)):
                if record:
                    event = dict(n=i,p=float(forecast(r[None,:],w)[0]),pair=pair(w),
                                 state=digest(w.tobytes()))
                    event['before'] = digest(canonical([x[:i+1],y[:i],event]))
                    events.append(event)
                w = update(w,r,b)
            return w
        w = pooled(z,y,prior) if arm=='pooled' else online(prior,trace)
        nominal = w
        if arm=='untrained_proposal':
            nominal = online(mass(priors['uniform']),False)
        if arm=='untrained_ranking':
            w = online(mass(priors['uniform']),False)
        nominated = list(STATIC) if arm=='random' else pair(nominal)
        ids = eligible_indices(nominated,arm)
        h = head_grid(z,y)
        risk = self.risk(h,w,arm=='pooled')
        value = -w.sum(axis=1) if arm=='direct' else risk
        ordered = np.round(value[ids],12)
        j = int(ids[np.argmin(ordered)])
        info = dict(index=j,pair=nominated,count=len(ids),risk=float(risk[j]),
                    prior=tag,base=prior[-2:].tolist(),bank=N,goals=RISK,
                    masses=marginal(nominal).tolist(),rank_masses=marginal(w).tolist(),
                    states=digest(w.tobytes()),risks=digest(risk.tobytes()),
                    membership=digest(ids.tobytes()),forecasts=events,
                    winning_head=h[j].tolist(),p_selected=float(w[j].sum()))
        return j,info


def export(index,edit):
    shift,m = STRUCTURES[index]
    masks = list(m)
    p = build(shift,masks,edit)
    raw = p.dump()
    return dict(shift=shift,masks=masks,raw=raw,hash=digest(raw.encode()),
                nodes=len(p.ops),cells=len(p.initial),bytes=len(raw.encode()))
