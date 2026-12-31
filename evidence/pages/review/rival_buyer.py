"""Conventional sequential experiment design over fitted hypotheses."""
from collections import Counter
import hashlib
import json

import numpy as np

if __package__:
    from . import rival as r
else:
    import rival as r


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def broad(rng):
    # The three informative incoming sites of each direct test cover
    # the first six marker candidates. Use remaining sites for coverage.
    keys=rng.permutation(np.arange(1,28))
    seq=np.r_[keys[6:],0,keys]
    direct=np.zeros((6,6),int)
    direct[:2,[1,2,4]]=keys[:6].reshape(2,3)
    direct[:2,[0,3,5]]=seq[:6].reshape(2,3)
    direct[2:]=seq[6:30].reshape(4,6)
    words=(8*direct+np.tile([0,7],3)).tolist()
    # A marker at positions 1,2 or 3 gives a three-bit change. Position
    # five can additionally query an earlier, weakly supported marker.
    markers=[]
    for i in range(7):
        sites=np.r_[0,keys[6+3*i:9+3*i],0,keys[i%6]]
        markers.append((8*sites+[7,0,0,1,7,2]).tolist())
    return words,markers


def prior(rng):
    # Uniform balanced partitions, paired across transition rules.
    base=np.zeros((384,30),'i4')
    base[:,0]=2
    for row in base:
        row[2:]=rng.permutation(28)//7
    second=base.copy()
    second[:,0]=3
    return np.vstack((r.SIMPLE,base,second))


def seedbank(bank,x,y,bill):
    if not x:
        count=np.zeros((len(bank),2))
    else:
        raw=r.predict(bank,np.array(x,'i4'))
        count=r.errors(raw,np.array(y))
        bill['forecast_history']+=raw.size
    score=np.log(np.choose(bank[:,0],(.2,.1/27,.1/384,.1/384)))[:,None]-count*r.RATIO
    p=np.exp(score-score.max())
    return bank,p/p.sum()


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
        z=r.predict(m,x)
        e=r.errors(z,np.array(y))
        bill['forecast_history']+=z.size
    return m,r.weights(m,e)


def compress(m,p,rng):
    # Focus on distinguishable alternatives even near a nominal peak.
    design=p**.4
    j=int(np.argmax(design))
    design.flat[j]=min(design.flat[j],max(design.sum()-design.flat[j],1.e-40))
    design/=design.sum()
    if len(m)<=320:
        return m,design
    q=np.cumsum(design.sum(1))
    picks=np.searchsorted(q,(np.arange(320)+rng.random())/320)
    used,counts=np.unique(picks,return_counts=True)
    cost=design[used]
    return m[used],cost*(counts/(320*cost.sum(1)))[:,None]


def gains(m,p,queries):
    a=np.ascontiguousarray(m,'i4')
    w=np.ascontiguousarray(p,'f8')
    x=np.ascontiguousarray(queries,'i4')
    if (a.shape!=(len(a),30)or not len(a) or w.shape!=(len(a),2)
            or x.shape!=(len(x),6)or x.min()<0 or x.max()>=224):
        raise ValueError('question')
    v=np.empty(len(x),'f8')
    r.native().questions(len(a),len(x),*(t.ctypes.data for t in (a,w,x,v)))
    return v


def choose(m,p,rng,bill):
    bank,prices=compress(m,p,rng)
    def best(questions):
        q=gains(bank,prices,questions)
        bill['questions']+=len(questions)
        bill['simulated_ticks']+=len(questions)*6*len(bank)
        bill['channel_pairs']+=len(questions)*6*32
        j=int(q.argmax())
        return questions[j],float(q[j])
    words=rng.integers(224,size=(160,6))
    words[:48]=8*(words[:48]//8)+[0,7,0,7,0,7]
    words[48:80]=8*(words[48:80]//8)+[7,0,0,1,7,2]
    # Header and previous-block decisions can disagree after a small
    # gap that has not yet forced the page to change.
    uv=words[80:112,:2]//8
    words[80:112]=8*uv[:,[0,1,1,1,0,0]]+[0,0,5,0,0,5]
    word,price=best(words)
    for j in rng.permutation(6):
        choices=np.tile(word,(224,1))
        choices[:,j]=np.arange(224)
        proposal,gain=best(choices)
        if gain>price+1.e-12:
            word,price=proposal,gain
    return word.tolist(),price,len(bank)


def run(ask):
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
