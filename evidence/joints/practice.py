"""A separate, smaller two-mount bench. Publish words and replies only."""
from random import Random
import json
import sys
from .interface import costs
from .records import (CACHE, canonical, commit_once, measure, pack, path, require)

MENU = [[],[0,1]]+[[i,j+2,9] for i in (0,1) for j in (0,1)]*2


def collect(h):
    parts = Random(912000+h)
    noise = Random(932000+h)
    y = []
    for _ in range(1000):
        maker = parts.randrange(5)
        if maker<=1:
            offset = parts.getrandbits(1)
            test = [int((i^j)==offset) for i in (0,1) for j in (0,1)]
        elif maker<=3:
            veto = parts.randrange(4)
            test = [int(k!=veto) for k in range(4)]
        else:
            allowed = parts.randrange(16)
            test = [(allowed>>k)&1 for k in range(4)]
        f,m = parts.choice((1,3,5)),parts.choice((1,3,5))
        flip = parts.getrandbits(1)
        row = []
        for bit in [1,0]+test*2:
            value = 20-m if bit else f
            row.append(int(noise.random()<(20-value if flip else value)/20))
        y.append(row)
    return y


def main(stop):
    rows = []
    for h in range(8):
        f = CACHE/'practice'/f'{h}.json'
        if not f.exists():
            f.parent.mkdir(exist_ok=True,parents=True)
            y,cost = measure(collect,h)
            bill = {k:len(y)*n for k,n in costs(MENU).items()}
            commit_once(f,canonical(dict(h=h,x=MENU,y=y,cost=cost,bill=bill)))
        record = json.loads(f.read_bytes())
        require(record['h']==h,'history')
        rows.append(record)
        if len(rows)==stop:
            return
    commit_once(path('practice'),pack(rows))


if __name__=='__main__':
    main(int(sys.argv[1]) if len(sys.argv)>1 else 0)
