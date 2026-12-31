"""Replay both pre-freeze buyers from signed legal deliveries and the live checkpoint."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import sys

import numpy as np

from lab.retry_credit import infer
from receiver.inquiry import restore
from receiver.review import buy_check as cold

check=cold.check


@lru_cache(None)
def signals():
    # Lexicographic signed clauses, derived directly from the public feature table.
    f=cold.FEATURES
    return np.array([(f[:,i]==a)&(f[:,j]==b) for i in range(8) for a in range(2)
                     for j in range(i+1,8) for b in range(2)],dtype=float)


def soft_check(logits,mode,pred,score):
    # Independent double-precision approximation of the last projection.
    raw=np.asarray(logits,dtype=float)
    weights=np.exp(raw-raw.max(axis=0))
    a,d=1-(1-(weights/weights.sum(0)).T@signals())**3
    x,j=np.divmod(np.arange(8192),32)
    z=x//32*32+j
    rev=cold.SWAP[z]
    accepted=np.where(x==rev,0,a[x]*(1-a[rev]))
    enter=np.where(x==z,0,(1-a[x])*a[z]*d[x])
    flip=enter*(1-d[z])
    p=.5+.5*math.tanh(mode*.5)
    expected=np.concatenate((a,accepted+enter-p*flip))
    change=np.concatenate((np.zeros(256),flip))
    error=max(float(np.abs(raw-exact).max()) for raw,exact in ((pred,expected),(score,change)))
    check(error<3e-6,'soft projection')
    return error


POLICIES=('seek','toggle')
EXTRA={'eligible_queries','toggle_units','forecast','learned_unsigned','paired','mode_logit','fallback'}


def checksum(*a):
    h=hashlib.sha256()
    for q in a:
        h.update(np.array(q,dtype='<f4').tobytes(order='C'))
    return h.hexdigest()


def options(n,votes,excluded,values):
    """Lexicographic order on score, exact minority count and canonical code."""
    minority=np.minimum(votes,n-votes)
    available=np.ones(len(votes),bool)
    available[list(excluded)]=False
    valid=available&(minority*5>=2*n)
    best=np.flatnonzero(valid)
    if best.size:
        best=best[values[best]==np.max(values[best])]
    else:
        best=np.flatnonzero(available)
    tied=best[minority[best]==np.max(minority[best])]
    return int(tied.min()),int(valid.sum()),int(best.size),int(tied.size)


def sensitivities(r,support):
    # On any first denial and later approval, compare a waiting Latch with a
    # waiting Recheck under the *same* D. Count worlds with each actual mode.
    out=np.zeros(cold.ACTIONS,dtype=np.int64)
    for rows,latch,recheck,_ in support:
        contrast=sum(r.eligible(D,False)-r.eligible(D,True) for D in (latch,recheck))
        for k in range(0,len(rows),512):
            a=r.T[rows[k:k+512]].reshape(-1,8,32)
            changes=(~a[:,:,:,None]&a[:,:,None,:]).sum(axis=0,dtype=np.int64)
            out[256:]+=(changes*contrast).ravel()
    return out


class Rebuild:
    def __init__(self,r,policy,net):
        self.r=r
        self.policy=policy
        self.net=net
        self.visits=[]

    @lru_cache(None)
    def early(self,history):
        expected,_=self.r.condition(False,history,False)
        expected=expected.copy()
        n=expected['prior_units']
        support=list(self.r.support(history))
        votes=self.r.votes(support)
        check(0<=votes.min()<=votes.max()<=expected['count'],'vote range')
        check(all(votes[c]==b*expected['count'] for c,b in history),'posterior calibration')
        changes=sensitivities(self.r,support)
        check(0<=changes.min()<=changes.max()<=expected['count'],'toggle range')
        used={c for c,b in history}
        exact=options(n,votes,used,changes)[0]
        entropy=options(n,votes,used,np.zeros(len(votes)))[0]
        if self.policy=='seek':
            terms,mode,raw,score=infer(self.net,history)
            check(terms.shape==(112,2) and raw.shape==score.shape==(8448,)
                  and all(np.isfinite(v).all() for v in (terms,raw,score)) and math.isfinite(mode),
                  'forecast shape')
            soft_check(terms,mode,raw,score)
            k,size,tied,equal=options(n,votes,used,score)
            expected.update(forecast=checksum(terms,mode,raw,score),learned_unsigned=float(raw[k]),
                            mode_logit=mode,paired=float(score[k]))
        else:
            k,size,tied,equal=options(n,votes,used,changes)
            expected.update(toggle_units=int(changes[k]))
        one=int(votes[k])
        p=one/n
        h=sum(-v*math.log2(v) for v in (p,1-p) if v)
        expected.update(action=k,one_units=one,ranked_queries=len(votes)-len(history),
                        entropy_bits=h,eligible_queries=size,fallback=size==0)
        pair=dict(early=1,eligible=int(size>0),fallback=int(size==0),
                  top_tied=int(size>0 and tied>1),code_tie=int(equal>1),
                  changes_entropy=int(k!=entropy),changes_toggle=int(k!=exact),
                  lower_change_mass=int(changes[k]<changes[exact]),
                  chosen_zero=int(changes[k]==0 and size>0),
                  chosen_direct=int(k<256))
        check(changes[k]<=changes[exact],'feasible change maximum')
        dy=(int(changes[k]),int(changes[exact]),n) if size else None
        return expected,pair,dy

    def condition(self,route,history,rank,classes=False):
        if not rank or len(history)>=14:
            return self.r.condition(route,history,rank,classes)
        if route:
            r,extra=self.r.condition(True,history,True)
            if self.policy=='toggle':
                r=dict(r,eligible_queries=0,toggle_units=0,fallback=True)
            self.visits.append((r,dict(route_bypass=1),None))
            return r,extra
        result=self.early(history)
        self.visits.append(result)
        return result[0],{}

    def case(self,data,bill,g,kind):
        self.visits=[]
        # The adaptive verification helper requests each decision through
        # self.condition and checks both fit scales and every paid answer.
        outcomes=cold.verify(self,data,bill,g,kind,'entropy')
        check(len(self.visits)==14,'early window')
        events=data['tape']['events']
        for j,event in enumerate(events[2:]):
            expected=self.visits[j][0] if j<14 else {}
            check(EXTRA&event['stats'].keys()==EXTRA&expected.keys(),'unexpected forecast fields')
        return outcomes


def load(root,weights):
    for name in POLICIES:
        base=root/'buy'/name
        key=json.loads((base/'key').read_bytes())
        if name==POLICIES[0]:
            first=key
        check(key==first,'unequal source commitments')
        check({p.name for p in base.glob('*.json')}=={f'{i}-{k}.json' for i in range(16)
                                                    for k in cold.KINDS},'device set')
    required=('receiver/inquiry.py','receiver/review/toggle.cpp','receiver/review/toggle.py',
              'lab/retry_credit.py','receiver/practice.md','receiver/train.py','receiver/review/solver.cpp',
              'receiver/review/solver.py','receiver/screen.py','receiver/host.py','receiver/plan.md')
    for path in required:
        check(hashlib.sha256(Path(path).read_bytes()).hexdigest()==key[path],'source '+path)
    net=restore(weights)
    check(net.policy=='live' and not net.training and
          checksum(*(t.detach().numpy() for t in net.parameters()))==key['learned'],'live parameters')
    return cold.digest(key),net


def run(root,weights):
    source,net=load(root,weights)
    survey=cold.Survey()
    result=dict(source=source,kinds=cold.KINDS,locks=[16,32],
                columns=['count','direct','probes','full','split','split_mass','largest'],buyers={})
    for name in POLICIES:
        policy=Rebuild(survey,name,net)
        base=root/'buy'/name
        setup=json.loads((base/'setup').read_bytes())
        check(len(setup)==2 and min(setup)>=0,'setup time')
        rows=[]
        counts=Counter()
        costs=Counter()
        chosen=[]
        exact=[]
        first=[]
        for g in range(16):
            pair=[]
            for kind in cold.KINDS:
                path=base/f'{g}-{kind}.json'
                data,bill=json.loads(path.read_bytes())
                try:
                    rows.append(policy.case(data,bill,g,kind))
                except Exception as e:
                    raise ValueError(name+'/'+path.name) from e
                tape=data['tape']
                costs.update(tape['bill'])
                for _,values,measures in policy.visits:
                    counts.update(values)
                    if measures:
                        a,b,n=measures
                        chosen.append(a/n)
                        exact.append(b/n)
                if kind in ('latch','recheck'):
                    pair.append(tape)
            split=next((j for j,(a,b) in enumerate(zip(pair[0]['y'],pair[1]['y'],strict=True),1)
                        if a!=b),None)
            check(pair[0]['x'][:split]==pair[1]['x'][:split],'same-prefix scheduling')
            first.append(split)
        costs.update(forecasts=counts['early'] if name=='seek' else 0,ranked_steps=80*30)
        result['buyers'][name]=dict(rows=rows,billing=costs,ranking=counts,first=first,
                                     mean_change=[math.fsum(v)/len(v) for v in (chosen,exact)])
    return result


if __name__=='__main__':
    root=Path(sys.argv[1] if len(sys.argv)>1 else 'receiver/.cache')
    weights=Path(sys.argv[2]) if len(sys.argv)>2 else root
    print(cold.encode(run(root,weights)).decode())
