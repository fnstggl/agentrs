"""Reveal binding direction in the last eight purchases, then fork the investigator."""
import gzip
import json
from random import Random
from copy import deepcopy
import sys
import torch
from . import host,pooled,compose,simple,decide
from .acquire import ROOT,CACHE,measure
from .train import writer
from lab.alias_writer import quantize
from work.route import canonical,digest,require,commit_once


def tapes(g,k):
    ask = host.port(host.source(g,k),g)
    # A clone branches immediately after 16. Copy the known public counter
    # position by generating just the fresh tail of the noise stream.
    x = host.OPEN+[simple.CHECK]*2
    masks = Random(286).sample([t for t in range(4096) if t.bit_count()==6],20)
    x += [simple.askbit(t,False) for t in masks]
    y = [ask(w) for w in x]
    sign = int(sum(a^b for a,b in zip(y[:4],[0,1,1,1]))>2)
    order = sorted(range(20),key=lambda j:-(y[4+j]^sign))
    for j in order[:8]:
        x.append(simple.askbit(masks[j],True))
        y.append(ask(x[-1]))
    neutral = [host.OPEN[0]]*16
    meter = Random(610000+g)
    for _ in range(16):
        meter.random()
    spec = host.source(g,k)
    replies = []
    for w in neutral:
        host.validate(w,5)
        replies.append(host.effects(spec,w)[1]^int(meter.random()<1/16))
    return dict(x=x,y=y,nx=neutral,ny=replies,sign=sign,prices=host.charges(x),
                extra=host.charges(neutral))


def extend(post,x,y):
    for w,z in zip(x,y,strict=True):
        post.update(pooled.form(w),z)


@torch.no_grad()
def emit(post,x,y,model):
    k = max(range(4),key=post.ordermass.__getitem__)
    votes = [sum(m for m,g in zip(post.masses,post.groups) if g[0]==k and g[1]==s) for s in (0,1)]
    sign = int(votes[1]>votes[0])
    data = compose.measurements(k,sign,list(map(pooled.form,x)),y) if k>=2 else []
    s,_ = compose.moments(data)
    w = quantize(model(s))[0].tolist()
    raw = compose.encode(k,w)
    return dict(raw=raw,hash=digest(raw.encode()),mode=pooled.MODES[k],coeff=w,
                mass=post.ordermass,sign=sign,n=post.count,prefix=digest(canonical([x,y])))


def branches(t,other,model):
    x,y = t['x'],t['y']
    base = pooled.Posterior()
    extend(base,x[:16],y[:16])
    runs = {'frozen':emit(base,x[:16],y[:16],model)}
    for name,tail,answers in (
            ('revised',x[16:],y[16:]),
            ('neutral',t['nx'],t['ny']),
            ('replay',x[:16],y[:16]),
            ('swapped',x[16:],y[16:24]+other['y'][24:]),
            ('restore',x[16:],y[16:])):
        trial = deepcopy(base)
        extend(trial,tail[:8],answers[:8])
        if name=='revised':
            runs['suppress'] = emit(trial,x[:24],y[:24],model)
        extend(trial,tail[8:],answers[8:])
        runs[name] = emit(trial,x[:16]+tail,y[:16]+answers,model)
    return runs


def cold(t,model):
    x,y = t['x'],t['y']
    start = pooled.Posterior()
    extend(start,x,y)
    fresh = emit(start,x,y,model)
    k = pooled.MODES.index(fresh['mode'])
    w = compose.scaled(compose.signal(start,k),320) if k>=2 else []
    raw = compose.encode(k,w)
    others = decide.induce(x,y)
    return dict(fresh=fresh,projection=dict(raw=raw,hash=digest(raw.encode()),coeff=w),
                ordinary=others)


def pair(g,model):
    common,price = measure(lambda:[tapes(g,k) for k in host.KINDS[3:]])
    a,b = common
    require(a['x']==b['x'] and a['y'][:24]==b['y'][:24],'early mismatch')
    rows = []
    for h,k in enumerate(host.KINDS[3:]):
        t = common[h]
        trial,bill = measure(branches,t,common[1-h],model)
        restart,cost = measure(cold,t,model)
        require(trial['revised']==trial['restore']==restart['fresh'],'lost evidence')
        rows.append(dict(g=g,k=k,tape=t,runs=trial,bill=bill,restart=restart,cost=cost))
    require(rows[0]['runs']['suppress']==rows[1]['runs']['suppress'],'timing')
    return dict(g=g,price=price,rows=rows)


if __name__=='__main__':
    if len(sys.argv)>1:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        model = writer('true',3000)
        for i in range(int(sys.argv[1]),8,2):
            p = CACHE/f'late-{i}.json'
            if not p.is_file():
                commit_once(p,canonical(pair(98200+i,model)))
            print(i,flush=True)
    else:
        rows = [json.loads((CACHE/f'late-{i}.json').read_bytes()) for i in range(8)]
        require([r['g'] for r in rows]==list(range(98200,98208)),'missing')
        commit_once(ROOT/'reopen.json.gz',gzip.compress(canonical(rows),mtime=0))
