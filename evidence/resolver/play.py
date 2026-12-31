"""Practice source. Its only outward observations are paid flag bits."""
from random import Random
import gzip
import sys
from .collect import CACHE,ROOT,measure
from .interface import check,costs
from work.route import require,commit_once,canonical
import json


def practice(seed):
    r = Random(seed)
    k = r.randrange(5)
    bank = [set(r.sample(range(7),2)) for _ in range(2)]
    rev = k if k<2 else r.getrandbits(1)
    def ask(w):
        path = r.randrange(2)
        allowed = bank[path if k>=3 else 0]
        key = None
        b = 0
        for t in w:
            j,f = divmod(t,2)
            if k>=2 and j not in allowed:
                continue
            if key is None:
                key,b = j,f
            elif k==4 and j==key:
                b = f
        return b^rev
    return ask


def schedule():
    # The same separate public tape is used in every installation.
    r = Random(271645)
    return ([[]]+[[2*j+1] for j in r.sample(range(7),7)]+
            [[2*j,2*j+1] for j in r.sample(range(7),7)]+
            [[r.randrange(14) for _ in range(r.randint(3,8))] for _ in range(17)])


def collect(h,i):
    x = schedule()
    ask = practice(681000+1000*h+i)
    y = list(map(ask,x))
    check(x,y)
    return dict(x=x,y=y,cost=costs(x))


def run(stop=0):
    rows=[]
    for h in range(4):
        history = []
        for i in range(384):
            p = CACHE/'practice'/str(h)/f'{i}.json'
            if not p.exists():
                p.parent.mkdir(parents=True,exist_ok=True)
                trace,c = measure(collect,h,i)
                commit_once(p,canonical(dict(trace=trace,clock=c)))
            data = json.loads(p.read_bytes())
            require(data['trace']['x']==schedule(),'schedule')
            history.append(data)
            if 384*h+i+1==stop:
                return
        rows.append(history)
    commit_once(ROOT/'practice.json.gz',gzip.compress(canonical(rows),mtime=0))


if __name__=='__main__':
    run(int(sys.argv[1]) if len(sys.argv)>1 else 0)
