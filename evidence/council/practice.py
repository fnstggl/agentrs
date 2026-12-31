"""One-order experience only. Record the complete paid histories locally."""
import json
import sys
from random import Random
from .host import meter
from .interface import OPEN, history, prices
from .records import CACHE, ROOT, digest, pack, canonical, commit_once, measure, require


def schedule(seed):
    r = Random(seed)
    x = list(map(list,OPEN))
    for _ in range(14):
        kind = r.randrange(5)
        if kind==0:
            w = r.sample(range(1,13),3)*3
        elif kind==1:
            w = r.sample(range(1,13),9)
        elif kind==2:
            w = [r.randrange(13) for _ in range(9)]
        else:
            pool = r.sample(range(1,13),6)
            w = [r.choice(pool) for _ in range(9)]
        x.append(w)
    for _ in range(14):
        x.append(r.sample(range(1,13),2)+[r.randint(1,12) for _ in range(7)])
    for i,j in ((1,2),(2,1)):
        x.append([i,0,j,0,i,0,j,0,i])
    return x


def example(h,i):
    seed = 5100000+10000*h+i
    r = Random(seed)
    ballot = [0]+r.sample(range(1,13),12)
    env = (bool(r.getrandbits(1)),[ballot],r.choice((3,8,15)),r.choice((3,8,15)),r.getrandbits(1))
    x = schedule(seed+200000)
    y = list(map(meter(env,seed+400000),x))
    history(x,y,32)
    return [x,y]


def collect(h):
    directory = CACHE/'practice'/str(h)
    directory.mkdir(parents=True,exist_ok=True)
    rows = []
    for i in range(1064):
        p = directory/f'{i}.json'
        if not p.exists():
            rec,cost = measure(example,h,i)
            commit_once(p,canonical(dict(h=h,i=i,paid=rec,cost=cost)))
        row = json.loads(p.read_bytes())
        require(row['i']==i and row['h']==h,'practice split')
        rows.append(row)
    return rows


def run():
    out = []
    for h in range(8):
        rows = collect(h)
        for part,a in [('train',rows[:1000]),('validate',rows[1000:])]:
            data = [t['paid'] for t in a]
            out.append(dict(h=h,part=part,prices=prices(32*len(a)),
                            sha=digest(canonical(data)),units=[digest(canonical(t)) for t in data],
                            cpu=sum(t['cost']['cpu'] for t in a),
                            wall=sum(t['cost']['wall'] for t in a),kib=max(t['cost']['kib'] for t in a)))
        print(h,'practice',flush=True)
    commit_once(ROOT/'practice.json.gz',pack(out))


if __name__=='__main__':
    run()
