"""Bind a previously executed approval through open channels on a new receiver."""
import ctypes as ct
from functools import lru_cache
import os
from random import Random
from pathlib import Path
import resource,sys
import numpy as np
from rollup.practice import now,since
from work.route import digest,canonical,commit_once
from lab.patch_flow import build,LINEAR,check,results
from lab.receiver_probe import charges
from .host import KINDS,device,rule,trace,reference,goals,unpack,pack
from .review.fixed import fixed
from .review.solver import Posterior
from .screen import load,freeze
from .retain import matchings,offer,costs,weights
from .mass import draw,fingerprint
from .deploy import judge

WIRING = (1,0,6,7,2,3,4,5)


def encode(a):
    return bytes(j for t in a for j in t)


def bind(payload,wrong=False):
    check(type(payload) is bytes and len(payload)==12)
    triples = []
    for off in (0,4,8):
        i,b,j,c = payload[off:off+4]
        term = sorted([(WIRING[i],b^wrong),(WIRING[j],c^wrong)])
        triples.append([v for pair in term for v in pair])
    return sorted(triples)


def new_cases(g,k):
    donor,sign = reference(g,k)
    rng = Random(19296350+g)
    d,independent = rule(rng),rule(rng)
    recipient = dict(related=[k,bind(encode(donor[1])),d],unrelated=[k,independent,d])
    def remap(code):
        i,p,m,v = unpack(code)
        new = {1:2,2:1}
        return pack(new.get(i,i),new.get(p,p),m,v)
    q = [[remap(v) for v in row] for row in goals(1100000+g)]
    return recipient,1-sign,q


@lru_cache(1)
def grammar():
    return {encode(a):i for i,a in enumerate(matchings())}


@lru_cache(1)
def native():
    op = ct.CDLL(os.environ['RECEIVER_BOUND_LIB']).receiver_bound
    op.argtypes = [ct.c_int,ct.c_void_p,ct.c_void_p]
    op.restype = ct.c_int
    return op


def connect(payload,wrong,x,y,w):
    # No donor program, sign, observations, or training state in the adapter.
    p = Posterior()
    for q,v in zip(x,y,strict=True):
        p.append(q,v)
    check(not p.route and len(p.data)==6 and all(j<256 for j,v in p.data))
    models,baseline,bill = draw(3,p.data,2048,19496350)
    initial = fingerprint(models)
    accepted = False
    trials = None
    if payload:
        rule = bind(payload,wrong)
        test = build(['latch',rule,rule]).dump()
        trials = (results(test,x)^p.sign).tolist()
        accepted = trials==y
        if accepted:
            models[:,1] = grammar()[encode(rule)]
    totals = np.zeros_like(baseline)
    check(native()(len(models),models.ctypes.data,totals.ctypes.data)==0)
    if not accepted:
        check((totals==baseline).all())
    choice = offer(models,costs(totals,w))
    fallback = not accepted and all(not v for j,v in p.data)
    answer = freeze(LINEAR) if fallback else choice['graph']
    return dict(original=initial,draws=fingerprint(models),scores=fingerprint(totals),bill=bill,
                additional_forks=512*len(models),feature_bits=2048*len(models),bytes=len(payload),
                accepted=accepted,trial=trials,graph=answer,fallback=fallback)


def trial(connections,g,k,w):
    recipients,sign,q = new_cases(g,k)
    x = fixed()[:8]
    data = dict(inputs=digest(canonical(q)),x=x,payloads={n:v.hex() for n,v in connections.items()})
    bill = {}
    for case,model in recipients.items():
        buy = device(model,sign)
        y = [buy(a.copy()) for a in x]
        truth = np.array([trace(model,row)[-1]^sign for row in q])
        item = dict(charges=charges(x),y=y,truth=digest(canonical(truth.tolist())),arms={})
        data[case] = item
        clocks = {}
        bill[case] = clocks
        for n,payload in connections.items():
            for arm in ('intact','none','delete','wrong','restore'):
                message = payload if arm in ('intact','wrong','restore') else b''
                t = now()
                proposal = connect(message,arm=='wrong',x,y,w)
                run = since(t)
                t = now()
                chosen = proposal['graph']['model']
                raw = build(chosen).dump()
                score = judge(raw,x,y,q,truth,np.zeros(256,dtype=bool))
                check(score['sign']==sign and min(score['paid'])==0 and score['sha']==proposal['graph']['sha'])
                label = arm+'-'+n
                refs = dict(proposal=proposal,grade=score,correct=chosen[1]==model[1])
                if arm in ('restore','delete'):
                    check(refs==item['arms'][('intact' if arm=='restore' else 'none')+'-'+n])
                item['arms'][label] = refs
                clocks[label] = dict(select=run,grade=since(t))
    return data,bill


def run(root):
    folder = root/'pool'/'seek'
    dest = root/'carry'
    dest.mkdir(exist_ok=True)
    t = now()
    sources = load(folder/'key')
    w = weights(root)['live']
    check(sources['weights']['live']==w and all(digest(Path(p).read_bytes())==v for p,v in sources['files'].items()))
    lock = {p:digest(Path(p).read_bytes()) for p in ('receiver/carry.md','receiver/carry.py','receiver/carry.cpp',
                                                     'receiver/host.py','receiver/review/fixed.py')}
    commit_once(dest/'key',canonical(dict(donors=sources,sources=lock)))
    check(len(grammar())==26880)
    if not (dest/'setup').exists():
        commit_once(dest/'setup',canonical(since(t)))
    for g in range(16):
        for k in KINDS[3:]:
            name = f'{g}-{k}.json'
            if (dest/name).exists():
                continue
            t = now()
            src = load(folder/name)[0]['choices']
            connections = {n:encode(src['live-'+n]['graph']['model'][1]) for n in ('16','32')}
            for n in connections:
                model = src['live-'+n]['graph']
                check(freeze(model['model'])==model)
            elapsed = since(t)
            data,bill = trial(connections,g,k,w)
            bill.update(extract=elapsed,total=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(dest/name,canonical([data,bill]))
        print(g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
