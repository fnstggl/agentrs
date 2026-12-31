"""Fixed probes and all information ranks, including a second finite posterior."""
from collections import Counter
from functools import lru_cache
from itertools import product
from math import log
from random import Random
from pathlib import Path
import json
import sys
import numpy as np
if __package__:
    from . import joint_history as h
else:
    import joint_history as h
s=h.s
require=s.require
CATALOG=[(False,(15,)*5),(True,(15,)*5)]
CATALOG.extend((False,r) for r in product((6,9),repeat=5))
CATALOG.extend((False,r) for r in product((14,13,11,7),repeat=5))
MULTIPLICITY=np.array([2048,1024]+[32]*32+[1]*1024)
HYPOTHESES=sorted(s.HEADS,key=lambda t:(int(t[0]>10),t[0] if t[0]<10 else 20-t[0],
                                      20-t[1] if t[0]<10 else t[1]))
PRICES=np.asarray(HYPOTHESES)/20
SCALES=np.array([(-p*log(p)-(1-p)*log(1-p) if 0<p<1 else 0) for p in np.arange(21)/20])


def words(seed,n,long=False):
    r=Random(seed)
    return [s.candidate(r,128 if long and i>=n//2 else 0) for i in range(n)]


def slice_test(k,p,column):
    first,last=(4,8) if column else (1,2)
    base=8+16*k
    return [p,2,5,base+first,base+last]


def crossing(k):
    return [0,5,9+16*k,17+16*k]


def fixed(buyer):
    if buyer=='blind':
        return s.START+words(481724,30)
    require(buyer=='coverage','fixed buyer')
    a=[[0,2,9+16*k] for k in range(5)]
    a+=[slice_test(k,0,False) for k in range(5)]
    a += [crossing(0),[3,4],*s.START]
    a += [slice_test(k,p,axis) for k in range(5) for p,axis in ((1,0),(0,1),(1,1))]
    return s.START+a+[crossing(1)]


def menu():
    out=[*s.START,[3,4]]
    for k in range(5):
        out.append(crossing(k))
        for left,right in product(range(2),repeat=2):
            out.extend((slice_test(k,left,right),[left,2+right,9+16*k]))
    return out+words(387190,384)


@lru_cache(None)
def token_effects():
    return np.array([s.table(shift,v)+[s.UNIVERSE] for shift,v in CATALOG],np.uint16).T.copy()


def designs(lines):
    effects=token_effects()
    return np.stack([np.bitwise_and.reduce(effects[w+[88]],axis=0)>0 for w in lines])


@lru_cache(None)
def setup():
    pool=menu()
    surrogate=words(418866,2048,True)
    a,b=designs(pool).astype(float),designs(surrogate).astype(float)
    info=dict(queries=len(pool),goals=len(surrogate),models=len(CATALOG),pool=s.sha(pool),
              integration=s.sha(surrogate),bytes=a.nbytes+b.nbytes+token_effects().nbytes)
    return pool,a,b,info


@lru_cache(None)
def cell(n,positive,code):
    # Condition exactly within a single set of four counts. All hypothesis
    # denominators are 20**n, so the posterior installation weights can be
    # formed in integers before normalization.
    hot,ones=divmod(code,33)
    c=(n-positive-hot+ones,positive-ones,hot-ones,ones)
    require(min(c)>=0,'contingency')
    mass=[(20-a)**c[0]*a**c[1]*(20-b)**c[2]*b**c[3] for a,b in HYPOTHESES]
    total=sum(mass)
    heads=s.integrate(c)
    entropy=[sum(q*SCALES[price] for q,price in zip(mass,level))/total for level in zip(*HYPOTHESES)]
    return total,float(heads[0]),float(heads[1]),*entropy


def exact(z,y):
    n=len(y)
    key=33*z.sum(0)+np.asarray(y,dtype=int)@z
    codes,which=np.unique(key,return_inverse=True)
    rates=[cell(n,sum(y),int(c)) for c in codes]
    weights=[rates[int(j)][0]*int(w) for j,w in zip(which,MULTIPLICITY)]
    total=sum(weights)
    p=np.fromiter((v/total for v in weights),float)
    u=np.array([t[1:] for t in rates])[which]
    return p,u[:,:2],u[:,2:]


def mean(predicted,posterior,heads):
    lo=posterior*heads[:,0]
    hi=posterior*heads[:,1]
    return lo.sum()+predicted@(hi-lo)


def entropy(p):
    return -(p*np.log(p)+(1-p)*np.log1p(-p))


def laws(p):
    return [float(p[0]),float(p[1]),float(p[2:34].sum()),float(p[34:].sum())]


def replay(z,y):
    # Match the original summation order only to check binary commitments.
    prior=np.array([.4,.2]+[.2/32]*32+[.2/1024]*1024)
    w=np.broadcast_to((prior/18)[:,None],(len(CATALOG),18)).copy()
    for j,answer in enumerate(y):
        v=PRICES.T[z[j].astype(np.int64)]
        w*=v if answer else 1-v
        w/=w.sum()
    return w


def forecast(v,w):
    q=w@PRICES
    return q[:,0].sum()+v@(q[:,1]-q[:,0])


def study(folder,buyer):
    require(buyer in s.BUYERS[:3],'rated buyer')
    pool,actions,_,info=setup()
    records=h.read(folder,'tapes',buyer)
    evidence=h.acquisition(records)
    setups=json.loads((folder/f'tapes-{buyer}-setup.json').read_bytes())
    require(setups and all(r['detail']==info for r in setups),'setup')
    report=dict(paid=evidence,setup=h.timing(r['cost'] for r in setups),setup_calls=len(setups))
    fixed_schedule=fixed(buyer) if buyer!='info' else None
    errors=[]
    dev=[]
    ties=[]
    predicted=0
    for key,row in records.items():
        x,y=row['data']['x'],row['data']['y']
        if fixed_schedule:
            require(x==fixed_schedule,'fixed tape')
        z=designs(x)
        for j,ev in enumerate(row['data']['events']):
            mass,head,noise=exact(z[:j],y[:j])
            if fixed_schedule:
                expected=mean(z[j],mass,head)
            else:
                v=mean(actions,mass,head)
                scores=entropy(v)-mean(actions,mass,noise)
                i=ev['index']
                require(0<=i<len(pool) and x[j]==pool[i] and ev['options']==len(pool),'proposal')
                expected=v[i]
                modes=np.array(laws(mass))
                require(max(abs(modes-ev['mode']))<1e-12 and
                        abs(scores[i]-ev['gain'])<1e-12,'posteriors')
                if j>=2:
                    top=int(np.round(scores,13).argmax())
                    if top!=i:
                        require(abs(scores[top]-scores[i])<2e-13,'rank')
                        ties.append([*key,j,i,top])
                else:
                    require(i==j,'openers')
                w=replay(z[:j],y[:j])
                p=forecast(actions,w)
                noise2=w@entropy(PRICES)
                gain=entropy(p)-(noise2[:,0].sum()+actions@(noise2[:,1]-noise2[:,0]))
                require(s.sha(p.tobytes()+gain.tobytes())==ev['proposals'] and
                        (j<2 or i==int(np.round(gain,13).argmax())),'committed menu')
                dev.append(max(float(np.max(abs(v-p))),float(np.max(abs(scores-gain)))))
                predicted+=len(pool)
            errors.append(abs(float(expected)-ev['p']))
    require(max(errors+dev)<1e-12,'predictive probability')
    return dict(**report,forecast_error=max(errors),menu_entries=predicted,
           rank_ties=ties,menu_error=max(dev,default=0.))


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints')
    print(s.canonical({k:study(folder,k) for k in sys.argv[2:] or s.BUYERS[:3]}).decode())
