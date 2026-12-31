"""Small training worlds. The only feedback is an actual display trace."""
from random import Random
import sys
import json
from .host import meter
from .interface import PAIRS, OPEN, history, prices
from .records import CACHE, ROOT, pack, canonical, digest, measure, commit_once, require

SMALL = tuple(e for e in PAIRS if e<4096)


def orientation(y):
    return int(sum(y[0])+8-sum(y[1])>8)


def conduct(ask, seed):
    a = Random(seed)
    x,y = [],[]
    def send(word):
        x.append(word)
        y.append(ask(word))
    for w in OPEN:
        send(list(w))
    def mask(k):
        return sum(1<<b for b in a.sample(range(12),k))
    for _ in range(14):
        tag = a.randrange(5)
        if tag<=1:
            w = [v for _ in range(4) for v in (mask(2+2*tag),0)]
        else:
            w = []
            old = 0
            for _ in range(8):
                d = mask(3 if tag==2 else a.randint(2,5))
                old = d if tag==4 else d^old
                w.append(old)
        send(w)
    order = list(SMALL)
    a.shuffle(order)
    for i in range(0,60,4):
        send([v for e in order[i:i+4] for v in (e,0)])
    flip = orientation(y)
    check = [b^flip for line in y[16:] for b in line]
    edge = next((e for j,e in enumerate(order[:60]) if all(check[2*j:2*j+2])),order[0])
    lo = edge&-edge
    send([lo,edge^lo]*4)
    history(x,y,32)
    return x,y


def example(h,i):
    seed = 4000000+10000*h+i
    r = Random(seed)
    edges = sorted(r.sample(SMALL,8))
    post = bool(r.getrandbits(1))
    env = post,edges,r.choice((2,5,10)),r.choice((2,5,10)),r.getrandbits(1)
    return conduct(meter(env,seed+400000),seed+200000)


def collect(h,stop=0):
    folder = CACHE/'practice'/str(h)
    folder.mkdir(exist_ok=True,parents=True)
    records = []
    for i in range(1064):
        p = folder/f'{i}.json'
        if not p.exists():
            (x,y),cost = measure(example,h,i)
            commit_once(p,canonical(dict(h=h,i=i,x=x,y=y,cost=cost)))
        row = json.loads(p.read_bytes())
        require(row['h']==h and row['i']==i,'practice index')
        records.append(row)
        if i+1==stop:
            return
    commit_once(folder/'complete.json',canonical(records))
    return records


def summary():
    report = []
    for h in range(8):
        rows = collect(h)
        for split,block in [('train',rows[:1000]),('validate',rows[1000:])]:
            times = [t['cost'] for t in block]
            stats = {key:sum(t[key] for t in times) for key in ('cpu','wall')}
            report.append(dict(h=h,split=split,n=len(block),times=stats,
                               kib=max(t['kib'] for t in times),prices=prices(32*len(block)),
                               digest=digest(canonical([[t['x'],t['y']] for t in block])),
                               units=[digest(canonical([t['x'],t['y']])) for t in block]))
    commit_once(ROOT/'practice.json.gz',pack(report))


if __name__=='__main__':
    if len(sys.argv)>1:
        collect(*map(int,sys.argv[1:]))
    else:
        summary()
