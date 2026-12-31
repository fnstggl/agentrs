"""New buyer retaining just the first row for each group partition."""
from collections import Counter
import numpy as np
from .review import rival as r
from .review.rival_buyer import seedbank,prior,broad,digest,choose


def distinct(m):
    # Replace labels in a temporary key, never in a surviving row.
    key=m.copy()
    x=m[28:,2:]
    if len(x):
        i=np.stack([(x==a).argmax(1)for a in range(4)],axis=1)
        key[28:,2:]=np.take_along_axis(i.argsort(1).argsort(1),x,axis=1)
    keep=np.sort(np.unique(key,axis=0,return_index=True)[1])
    return m[keep]


def posterior(x,y,bill):
    m,e,w=r.fit(x,y,(2,2048,48))
    bill['fits']+=1
    bill['stops']+=int(w['stop'])
    bill['forecast_history']+=w['ticks']+w['simple_ticks']
    for a in w['search']:
        for name in r.FIELDS:
            if name!='omitted_lower':
                bill[name]+=a[name]
        bill['forecast_history']+=a['checked']
    # Challenge a concentrated fitted mode with all two-style exchanges
    # of its best retained representative. Use both transition laws.
    if len(m)>28:
        nominal=m[28+int(e[28:].argmin()//2)]
        pair=r.exchange(nominal)
        peer=pair.copy()
        peer[:,0]=5-peer[:,0]
        old=len(m)
        m=np.unique(np.vstack((m,pair,peer)),axis=0)
        bill['swap_trials']+=len(pair)+len(peer)
        bill['swap_additions']+=len(m)-old
        short=distinct(m)
        bill['replicas']+=len(m)-len(short)
        m=short
        z=r.predict(m,x)
        e=r.errors(z,np.array(y))
        bill['forecast_history']+=z.size
    return m,r.weights(m,e)


def buyer(ask):
    rng=np.random.default_rng(424701)
    direct,marker=broad(rng)
    initial=prior(rng)
    x,y,events=[],[],[]
    bill=Counter()
    for i in range(32):
        price=None
        if i<8:
            m,p=seedbank(initial,x,y,bill)
        else:
            m,p=posterior(x,y,bill)
        support=len(m)
        if i<2:
            word=r.OPEN[i][:]
            policy='opening'
        elif i<4:
            word=direct[i-2]
            policy='direct'
        elif i<11 and p[:28].sum()>.65:
            word=marker[i-4]
            policy='marker'
        elif i<8:
            word=direct[i-2]
            policy='direct'
        else:
            word,price,support=choose(m,p,rng,bill)
            policy='adaptive'
        z=r.predict(m,[word])[:,0,:]
        bill['forecast_ticks']+=z.size
        expectation=p[:,0]@z+p[:,1]@(1-z)
        events.append(dict(n=i,before=digest([x,y,word]),forecast=(.05+.9*expectation).tolist(),
                  simple=float(p[:28].sum()),policy=policy,information=price,support=support,
                  members=len(m),trials=bill['questions']))
        reply=ask(word[:])
        if type(reply)is not list or len(reply)!=6 or any(type(t)is not int or t not in (0,1)for t in reply):
            raise ValueError('response')
        x.append(word)
        y.append(reply[:])
    return dict(x=x,y=y,events=events,work=dict(bill))
