"""After the freeze expose a forced change at purchases 25..32."""
from random import Random
import sys
import numpy as np
from lab.reservation import execute
from .records import FIRST,measure,read,archive,canonical,digest,require
from .host import device,world
from .port import OPEN,prices,history
from .propose import proposal
from .exchange import expand,plus
from .solve import emit


def delayed(i):
    r = Random(9721031+i)
    roles = range(1,25)
    x = [v.copy() for v in OPEN]
    while len(x)<24+i:
        a,b = r.sample(roles,2)
        if (b-a)%10:
            x.append([a,b]+[0]*12)
    while len(x)<32:
        a = r.randint(1,14)
        x.append([a,a,a+10]+r.sample([j for j in roles if j not in (a,a+10)],11))
    return x


def stream(g,k):
    x = delayed(g-FIRST)
    ask = device(world(g,k))
    y,log = [],[]
    for i,w in enumerate(x):
        log.append(dict(before=digest(canonical([x[:i],y,w,{}])),work={}))
        y.append(ask(w))
    history(x,y,32)
    return dict(g=g,k=k,x=x,y=y,log=log,sha=digest(canonical([x,y])),
                prices={str(n):prices(n) for n in (16,32)})


def branches(g,k):
    x = delayed(g-FIRST)
    blank = [[0]*14 for _ in range(16)]
    neutral = list(map(device(world(g,k)),blank))
    other = {'Reserve':'Fill','Fill':'Reserve'}.get(k,k)
    changed = list(map(device(world(g,other)),x[24:]))
    return dict(g=g,k=k,neutral=neutral,twin=changed,bill=dict(
        replay=prices(0),neutral=prices(16),twin=prices(8)))


def record(fn,g,k):
    value,cost = measure(fn,g,k)
    return dict(value,cost=cost)


def candidate(x,y,h):
    choice,original = proposal(x,y,h,'real')
    next_,expanded = expand(x,y,h,original,choice['chosen'],'joint')
    graph = emit(next_['kind'],next_['jobs'])
    trace = dict(prior=original['prior'],forecast=original['logits'],
                 prefix=original['prefix'],guide=original['guide'],
                 bank=digest(canonical(original['bank'])),complete=digest(canonical([original,expanded])),
                 switched=expanded.get('changed',0),main=expanded['main'],
                 original=original['best'],best=expanded['best'],law=graph['kind'],
                 candidate=digest(graph['raw'].encode()))
    require(trace['prefix']==digest(canonical([x,y])),'late inputs')
    return graph,trace


def error(v,x,y):
    return int(((execute(v['raw'],x)^y[0][0])!=np.asarray(y)).sum())


def update(previous,x,y,h):
    next_,trace = candidate(x,y,h)
    saved = error(previous,x,y)
    runner = error(next_,x,y)
    use = runner<saved
    current = next_ if use else previous
    return current,dict(trace,earlier=digest(previous['raw'].encode()),
                        choice=digest(current['raw'].encode()),incumbent=saved,
                        proposed=runner,replaced=use,loss=min(saved,runner))


def study(t,c):
    x,y = t['x'],t['y']
    h = t['g']-FIRST
    (base,log),fee = measure(candidate,x[:16],y[:16],h)
    arms = dict(frozen=dict(base,cost=fee))
    scans = {'16':log}
    decoded = (execute(base['raw'],x)^y[0][0])!=np.asarray(y)
    idx = np.flatnonzero(decoded)
    first = None if len(idx)==0 else divmod(int(idx[0]),14)
    if t['k'] in ('Reserve','Fill'):
        require(first==(24+h,1 if t['k']=='Fill' else 2),'onset')
    edits = dict(actual=(x,y),repeat=(x[:16]*2,y[:16]*2),
                 idle=(x[:16]+[[0]*14 for _ in range(16)],y[:16]+c['neutral']),
                 paired=(x,y[:24]+c['twin']))
    for tag,(u,v) in edits.items():
        history(u,v,32)
        previous = base
        cost = fee
        events = []
        for n in (24,32):
            (current,trace),extra = measure(update,previous,u[:n],v[:n],h)
            cost = plus(cost,extra)
            events.append(dict(trace,n=n,cost=extra))
            if n==24 and tag=='actual':
                arms['suppress-cold'] = dict(current,cost=cost)
            previous = current
        arms[tag+'-cold'] = dict(previous,cost=cost)
        scans[tag] = events
    (fresh,new),cost = measure(candidate,x,y,h)
    arms['rebuild-cold'] = dict(fresh,cost=cost)
    require(new['complete']==scans['actual'][-1]['complete'],'candidate replay')
    require(scans['paired'][0]['complete']==scans['actual'][0]['complete'],'common prefix')
    scans['rebuild'] = new
    if t['k'] in ('Reserve','Fill'):
        require(scans['actual'][1]['forecast']!=scans['paired'][1]['forecast'],'last block')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,trace=scans,first=first)


if __name__=='__main__':
    if sys.argv[1]=='buy':
        archive('tapes-late',lambda g,k:record(stream,g,k))
        archive('twins-late',lambda g,k:record(branches,g,k))
    else:
        a,c = read('tapes-late'),read('twins-late')
        archive('revision-late',lambda g,k:study(a[g,k],c[g,k]))
