"""Smaller two-bank practice. Only the purchased responses cross into training."""
import json
import sys
from random import Random
from itertools import combinations,product
from .host import evaluate
from .port import OPEN,prices,history
from .records import CACHE,ROOT,require,pack,digest,canonical,commit_once,measure

CROSS = list(product(range(4),range(4,8)))
ROLES = range(1,15)
PAIRS = list(combinations(ROLES,2))


def schedule(seed):
    rng = Random(seed+1000000)
    x = [w.copy() for w in OPEN]
    for _ in range(14):
        method = rng.randrange(5)
        if method==0:
            w = [rng.choice(ROLES) for _ in range(14)]
        elif method==1:
            w = rng.sample(ROLES,14)
        elif method==2:
            w = [j for j in rng.sample(ROLES,7) for _ in (1,2)]
        elif method==3:
            a = rng.sample(ROLES,10)
            w = [j for j in a[:4] for _ in (1,2)]+a[4:]
        else:
            a = rng.sample(ROLES,7)
            w = [rng.choice(a) for _ in range(14)]
        x.append(w)
    x.extend([i,i,j,j]+[0]*10 for i,j in rng.sample(PAIRS,16))
    return x


def example(h,i):
    seed = 7200000+10000*h+i
    rng = Random(seed)
    jobs = rng.sample(CROSS,14)
    kind = rng.choice(('reserve','fill'))
    sign = rng.getrandbits(1)
    x = schedule(seed)
    y = [evaluate((kind if j<16 else 'fill',jobs,sign),w) for j,w in enumerate(x)]
    history(x,y,32)
    return [x,y]


def file(h,i):
    return CACHE/'practice'/str(h)/f'{i}.json'


def collect(h):
    out = []
    file(h,0).parent.mkdir(parents=True,exist_ok=True)
    for i in range(1064):
        p = file(h,i)
        if not p.exists():
            rec,cost = measure(example,h,i)
            commit_once(p,canonical(dict(h=h,i=i,paid=rec,cost=cost)))
        row = json.loads(p.read_bytes())
        require((row['h'],row['i'])==(h,i),'practice index')
        out.append(row)
    return out


def run(first,end):
    for h in range(first,end):
        rows = collect(h)
        out = []
        for name,part in [('train',rows[:1000]),('validate',rows[1000:])]:
            data = [t['paid'] for t in part]
            out.append(dict(h=h,part=name,prices=prices(32*len(part)),sha=digest(canonical(data)),
                            units=[digest(canonical(t)) for t in data],
                            cpu=sum(t['cost']['cpu'] for t in part),
                            wall=sum(t['cost']['wall'] for t in part),
                            kib=max(t['cost']['kib'] for t in part)))
        target = ROOT/f'practice-{h}.json.gz'
        if not target.exists():
            commit_once(target,pack(out))
        require(target.read_bytes()==pack(out),'changed practice')
        print('practice',h,flush=True)


if __name__=='__main__':
    run(*map(int,sys.argv[1:3])) if len(sys.argv)>1 else run(0,8)
