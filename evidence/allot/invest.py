"""Collect new feedback-directed and order-blind interventions from the public port."""
import sys
from random import Random
import numpy as np
import torch
from .ep_learn import restore
from .evidence import rules,lookup,signs,encode,code
from .sites import infer
from .collect import archive,collect
from work.route import digest,canonical,require


def late(name):
    require(name in ('late','neutral'),'design')
    rng = Random(190443)
    x = [[[],[]],[[0],[0]]]
    for j in range(2,32):
        a,b,c,d = rng.sample(range(256),4)
        pair = [[a]*6,[b,c,c,d,d,d]]
        if j>=24 and name=='late':
            pair.reverse()
        x.append(pair)
    return x


def select(x,y,model,adjust):
    n = len(y)
    rng = np.random.default_rng(59103+n)
    bank = rules()
    ids,prob,meta = encode(x,y,bank)
    z = torch.from_numpy(signs(ids))[None]
    logmass = np.array(meta['mass'])
    prior = np.exp((logmass-logmass.max()).clip(-15,0))
    prior /= prior.sum()
    samples = []
    candidates = []
    means = []
    for j in range(2):
        w,record,cov,_ = infer(model,z,torch.from_numpy(prob[j])[None],6,adjust)
        mu = np.array(record['mean'])
        means.append(mu)
        shapes = rng.standard_normal((128,16))@np.linalg.cholesky(cov).T+mu
        samples.append(shapes)
        candidates.append(dict(rule=bank[j],v=w,mass=float(prior[j]),state=record['retained']))
    means = np.array(means)
    mix = prior@means
    # Include both block orientations and search near the inferred boundary.
    anchor = rng.integers(256,size=(192,1))
    rest = rng.integers(256,size=(192,48))
    iscol = np.arange(192)%2==0
    codes = np.where(iscol[:,None],(255^rest)+(anchor<<8),(255^anchor)+(rest<<8))
    values = np.abs(signs(codes)@mix)+rng.random(codes.shape)*.1
    values[::4] = rng.random(values[::4].shape)
    short = []
    for c,order in zip(codes,np.argsort(values,axis=1,kind='stable')):
        row = list(dict.fromkeys(c[order].tolist()))[:3]
        require(len(row)==3,'menu')
        short.append(row)
    mat = signs(np.array(short)).reshape(-1,16)
    predictions,spreads = [],[]
    for j in range(2):
        draw = samples[j]
        projected = (mat@draw.T>=0).reshape(192,3,-1)
        pat = np.array([4,2,1])@projected
        prices = np.array([lookup(bank,col,(1,2,3))[j] for col in (False,True)])
        tally = prices[iscol.astype(int)[:,None],pat]
        freq = np.zeros((192,7))
        angle = np.zeros(192)
        unit = draw/np.maximum(1.e-7,np.linalg.norm(draw,axis=1,keepdims=True))
        for result in range(7):
            belongs = (tally==result).astype(float)
            freq[:,result] = belongs.mean(1)
            d = belongs@unit
            angle += np.sum(d*d,axis=1)/belongs.sum(1).clip(1)/len(draw)
        spreads.append(angle-np.square(unit.mean(0)).sum())
        predictions.append(freq)
    distributions = np.stack(predictions)
    pooled = np.einsum('s,sij->ij',prior,distributions)
    def entropy(p):
        return -(p*np.log(np.maximum(1.e-12,p))).sum(-1)
    law = entropy(pooled)-prior@entropy(distributions)
    dispersion = prior@np.stack(spreads)
    score = entropy(pooled)+1.25*law+3*dispersion
    ranking = np.argsort(-score,kind='stable')
    def item(i):
        return [[255^(q&255) for q in seq] if left else [q>>8 for q in seq]
                for seq in [np.repeat(short[i],(1,2,3)).tolist()] for left in (True,False)]
    j,h = map(int,ranking[:2])
    ask = item(j)
    events = dict(candidates=candidates,sha=digest(canonical(short)),proposals=192,draws=256,
                  comparisons=192*3*256,steps=12,obs=n,decision=j,other=item(h),
                  score=float(score[j]),second=float(score[h]),law=float(law[j]),
                  predicted=pooled[j].tolist(),alt=pooled[h].tolist(),
                  prices=meta['meter'],dispersion=float(dispersion[j]))
    return ask,events


def probe(ask):
    net = restore('trained',10000)
    x,y,events = [],[],[]
    for i in range(32):
        if i<2:
            w = [[],[]] if not i else [[0],[0]]
            evt = dict(obs=i,opening=True)
        else:
            w,evt = select(x,y,net,True)
            base,ref = select(x,y,net,False)
            evt['base'] = dict(item=base,score=ref['score'])
            if i>2:
                a,b = events[-1]['prices']
                sign = 1 if y[0]>=0 else -1
                alt = sign*(2*a+6*b)-y[-1]
                switched,cf = select(x,y[:-1]+[alt],net,True)
                evt['switch'] = dict(item=switched,value=alt,score=cf['score'])
        events.append(evt)
        y.append(ask(w))
        x.append(w)
    return dict(x=x,y=y,events=events,
                work=dict(calls=89,updates=89*12,first_choices=30,withheld=30,
                          switched=29,comparisons=89*192*3*256))


def run(name):
    if name=='invest':
        policy = probe
    else:
        def policy(ask):
            x = late(name)
            return dict(x=x,y=list(map(ask,x)),events=[],work=dict(submitted=32))
    archive('tapes',name,lambda g,k:collect(g,k,policy))


if __name__=='__main__':
    run(sys.argv[1])
