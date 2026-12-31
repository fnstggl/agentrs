"""Conditional audit of forecast receipts, explored choices and work counters."""
from collections import Counter
from functools import lru_cache
import itertools
import math
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import pilot_source as s, pilot_orders as orders
else:
    import pilot_source as s, pilot_orders as orders

check = s.check
FAMILIES = range(4)
ORDERS = (0,1,3,3)
NATURAL = [False,[list(s.ROLES)]]
HEADS = [(100-f,m) if flip else (f,100-m)
         for f,m,flip in itertools.product(s.LEVELS,s.LEVELS,(False,True))]
# Full eight-step noisy mask distribution by Hamming distance.
FLIPS = np.array([.08**k*.92**(8-k) for k in range(9)])
CHANNEL = FLIPS[np.array([[(i^j).bit_count() for j in range(256)] for i in range(256)])]


def small(errors,tag,a,b):
    check(math.isfinite(a) and abs(a-b)<2e-10,'mismatch '+tag)
    errors[tag] = max(errors[tag],abs(a-b))


@lru_cache(8192)
def masses(c):
    a,b,d,e = c
    return [u**b*(100-u)**a*v**e*(100-v)**d for u,v in HEADS]


def counts(x,y,graph):
    z = s.signals(x,*graph)
    return tuple(Counter(zip(z,y))[p] for p in itertools.product((0,1),repeat=2))


def likelihood(c):
    return math.log(sum(masses(c)))-math.log(18*100**sum(c))


def chooser(x,y,w,errors):
    centers = w['centers']
    s.same(centers[0],NATURAL,'fixed natural center')
    ll = []
    for i,item in enumerate(centers):
        check(item[0] is (i==3) and len(item[1])==max(1,ORDERS[i]),'center structure')
        ll.append(likelihood(counts(x,y,item)))
        small(errors,'center_ll',w['best_ll'][i],ll[i])
    z = w['family_log_evidence']
    small(errors,'natural_ll',z[0],ll[0])
    check(len(z)==4 and all(z[i]<=ll[i]+1e-10 for i in FAMILIES),'estimated evidence versus peak')
    scaled = [math.exp(v-max(z))*(2 if i==0 else 1) for i,v in enumerate(z)]
    log_normalizer = max(z)+math.log(math.fsum(scaled)/5)
    small(errors,'log_evidence',w['log_evidence'],log_normalizer)
    for u,v in zip(scaled,w['family_mass'],strict=True):
        small(errors,'mixture',v,u/math.fsum(scaled))
    main = max(FAMILIES,key=scaled.__getitem__)
    s.same(w['map'],centers[main],'conditional selection')
    check(w['conditional_family']==main,'highest mass')
    den = math.log(math.factorial(24))
    point = max(FAMILIES,key=lambda i:ll[i]-den*ORDERS[i]+(math.log(2) if i==0 else 0))
    s.same(w['joint_point'],centers[point],'joint point')
    if 'project' in w:
        small(errors,'projection_ll',w['project_ll'],likelihood(counts(x,y,w['project'])))
        check(0<=w['distance']<=w['map_distance']<=1,'reported projection improves its proxy')
    return main,point


def totals(w,buy):
    n = w['queries']
    pop,rounds = (64,9) if buy else (224,18)
    check(w['initial']==[0,2*pop,2*pop,2*pop],'initial populations')
    check(w['head_evaluations']==18*w['cells'],'head work')
    check(sum(w['moves'])==sum(w['proposals']),'mutation work')
    check(w['bank']==sum(w['draws'])==(192 if buy else 384),'posterior draws')
    check(w['proposals'][0]==w['levels'][0]==w['local'][0]==0,'fixed search')
    check(len(w['draws'])==4,'draws by family')
    for i in FAMILIES:
        check(0<=w['accepted'][i]<=w['proposals'][i]==pop*rounds*w['levels'][i],'annealing count')
        check(i==0 or 2<=w['levels'][i]<=48,'temperature limits')
        allowance = max(1,ORDERS[i])*24*23
        allowed = (0,) if i==0 or buy else tuple(allowance*j for j in range(1,5))
        check(w['local'][i] in allowed,'local sweeps')
        floor = w['draws'][i]+w['proposals'][i]+w['initial'][i]+w['local'][i]+int(i==0)
        check(w['scores'][i]>=floor,'family assessments')
    scores = (1+sum(w['initial'])+sum(w['proposals'])+sum(w['local'])+
              w['bank']+w['coarse']+w['precise']+int(not buy))
    check(sum(w['scores'])==scores,'score count')
    check(w['trajectories']==n*(scores+int(w['quota_tests']!=0)),'history evaluations')
    if buy:
        quota = w['positive_quota']>=0
        choices = 1 if n==2 else 10
        check(w['menus']==(0 if n==2 else 2000) and w['finalists']==choices,'menu')
        check(w['risk_cells']==choices*8*288*192,'risk work')
        check(w['quota_tests']==(165 if quota else 0),'quota trials')
        check(w['goal_frames']==192*288+int(quota)*144*24,'proxy flows')
        if not quota:
            check(w['entropy_particles']==192*(1 if n==2 else 2000) and
                  w['entropy_bins']==(256 if n==2 else 250*510),'unconstrained entropy')
        else:
            check(80*192<=w['entropy_particles']<=192*2000 and w['entropy_particles']%192==0
              and 10*510<=w['entropy_bins']<=250*510,'constrained entropy')
    else:
        check(w['goal_frames']==24*(64*w['coarse']+320*(384+w['precise'])),'projection work')
        check(w['precise']==146 and any(w['coarse']==406+179*i+225*j
             for i in range(1,6) for j in range(2,11)),'projection candidates')


def quota(counts,rate):
    # Enumerate all mixed counts of the two kinds of future Bernoulli trials.
    base = masses(counts)
    u,v = np.array(HEADS).T/100
    w = np.array([t/sum(base) for t in base])
    def pmf(p,k):
        return np.stack([math.comb(k,i)*p**i*(1-p)**(k-i) for i in range(k+1)])
    value = []
    for k in range(9):
        p = pmf(u,8-k)[:,None,:]*pmf(v,k)[None,:,:]*w
        value.append(np.sum(((1-rate)*(p@u)**2+rate*(p@v)**2)/p.sum(axis=2)))
    return int(np.argmax(value))


def vector(w,y):
    # Paired counts are (positive readings on hits, negative readings on hits).
    count = 0
    hist = np.zeros(256)
    prediction = np.zeros(8)
    labels = sum(y)
    last = ()
    for t,f,mask,mult in w['forecasts']:
        key = (t,f,mask)
        check(all(type(i) is int for i in (*key,mult)) and key>last and 0<=t<=labels
              and 0<=f<=len(y)-labels and 0<=mask<256 and mult>0,'cell bounds and order')
        last = key
        c = (len(y)-labels-f,labels-t,f,t)
        low,high = map(float,s.posterior(c))
        hist[mask^(255 if low>high else 0)] += mult
        for step in range(8):
            prediction[step] += mult*(high if mask&(1<<step) else low)
        count += mult
    check(count==w['forecast_replays']==w['bank']==192,'multiplicities')
    p = CHANNEL@hist/count
    return prediction/count, -float(p@np.log(p))


def forecast(x,y,w,errors):
    pred,entropy = vector(w,y)
    for u,v in zip(pred,w['p'],strict=True):
        small(errors,'probability',v,u)
    small(errors,'entropy',w['joint_entropy'],entropy)
    gain,risk = w['reduction'],w['variance']
    check(0<=gain<=risk+1e-12 and risk<=.25+1e-12,'variance')
    small(errors,'objective',w['utility'],entropy+2.5*math.sqrt(gain/max(.5/288,risk)))
    fixed = counts(x,y,NATURAL)
    pattern = s.signals([w['word']],*NATURAL)
    code = sum(v<<k for k,v in enumerate(pattern))
    actual = sum(m for p,f,q,m in w['forecasts'] if (p,f,q)==(fixed[3],fixed[2],code))
    check(actual>=w['draws'][0],'natural representatives')
    if len(x)==2:
        check(w['word']==[17,0,8,0,17,0,8,0,17] and
              all(mask in (0,2,170) for _,_,mask,_ in w['forecasts']),'policy experiment')
        check(sum(m for _,_,q,m in w['forecasts'] if q==170)==w['draws'][3],'appeal multiplicity')
    use = len(x)>2 and w['family_mass'][0]>.95
    if use:
        rate = w['natural_rate']
        check(0<rate<1 and rate*144*24==round(rate*144*24),'natural proxy rate')
        check(quota(fixed,rate)==w['positive_quota']==sum(pattern),'allocation')
    else:
        check(w['positive_quota']==-1 and w['natural_rate']==0,'inactive quota')


def run(root):
    errors = Counter()
    work = {'decision':Counter(),'fit':Counter()}
    receipts = []
    for buyer in orders.BUYERS:
        tapes = s.read(root,'tapes-'+buyer)
        fits = s.read(root,'fit-'+buyer)
        for key,t in tapes.items():
            x,y = t['x'],t['y']
            jobs = [(n,fits[key]['arms'][tag]['work'],False)
                    for n,tag in ((16,'projected'),(32,'projected-cold'))]
            if buyer=='rival':
                jobs.extend((n,v['work'],True) for n,v in enumerate(t['log'],start=2))
            for n,w,buy in jobs:
                check(n==w['queries'],'exposure')
                replies = s.flatten(y[:n])
                main,point = chooser(x[:n],replies,w,errors)
                totals(w,buy)
                c = work['decision' if buy else 'fit']
                if buy:
                    s.same(w['word'],x[n],'order')
                    forecast(x[:n],replies,w,errors)
                    c['forecasts'] += 8
                    c['multiplicity'] += w['forecast_replays']
                    c['quota'] += int(w['positive_quota']>=0)
                receipts.append([buyer,key,n,buy,main,point,s.digest(w)])
                c.update(reports=1,head_cells=w['cells'],scores=sum(w['scores']),
                    proposals=sum(w['proposals']),trajectories=w['trajectories'],
                    goal_frames=w['goal_frames'],distinct_families=int(main!=point))
    return dict(max_error=errors,work=work,receipts=s.digest(receipts))


if __name__=='__main__':
    print(s.canonical(run(Path(sys.argv[1] if len(sys.argv)>1 else 'council'))).decode())
