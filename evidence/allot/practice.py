"""Purchases for unlabelled small-composition experiments. Scoring excluded."""
from random import Random
import json
import gzip
from .collect import CACHE,ROOT,measure
from . import host
from work.route import canonical,digest,commit_once,require

PATH = CACHE/'practice'
BLOCK = 100
COUNT = 10500


def port(index):
    # No site or index leaves this closure.
    r = Random(index+3820501)
    v = []
    for _ in range(2):
        w = [0]*8
        for j in r.sample(range(8),r.randint(2,6)):
            w[j] = r.choice((-1,1))*r.randint(1,64)
        v.append(w)
    s = dict(k=r.choice(('Queue','Flexible')),v=v,sign=r.choice((-1,1)),
             offset=r.uniform(6,10),scale=r.uniform(2,3))
    noise = Random(index+5320601)
    n = 0
    def ask(t):
        nonlocal n
        host.validate(t,(6,6))
        require(n<32 and (n>=2 or t==host.OPEN[n]),'budget')
        n += 1
        return host.clean(s,t)+noise.gauss(0,.18)
    return ask


def actions(mode,r):
    x = [[[],[]],[[0],[0]]]
    if mode=='cell':
        a,b = r.sample(range(256),3),r.sample(range(256),4)
        x.extend([ [i]*3,[j]*3 ] for i in a for j in b)
        for _ in range(18):
            x.append([[r.choice(row) for _ in range(r.randint(1,6))] for row in (a,b)])
    elif mode=='weights':
        for _ in range(22):
            fixed = [r.randrange(256)]*6
            others = [j for j,k in zip(r.sample(range(256),3),r.sample([1,2,3],3))
                      for _ in range(k)]
            x.append([fixed,others] if r.getrandbits(1) else [others,fixed])
        x.extend([[r.randrange(256)]*6 for _ in range(2)] for _ in range(8))
    else:
        raise ValueError(mode)
    return x


def acquire(i):
    mode = 'cell' if i%10==0 else 'weights'
    schedule = actions(mode,Random(i+6252301))
    ask = port(i)
    return [mode,schedule,list(map(ask,schedule))]


def block(start):
    data = [acquire(t) for t in range(start,start+BLOCK)]
    require(all(len(x)==len(y)==32 for m,x,y in data),'incomplete')
    return canonical(data)


def cache(stop=COUNT):
    PATH.mkdir(parents=True,exist_ok=True)
    rows = []
    for start in range(0,stop,BLOCK):
        p = PATH/f'{start}.gz'
        if not p.exists():
            data,c = measure(block,start)
            compressed = gzip.compress(data,compresslevel=1,mtime=0)
            row = dict(start=start,sha=digest(data),size=len(data),local=len(compressed),
                       cost=c,actions=sum(host.costs(x)['actions'] for _,x,_ in json.loads(data)))
            # Cost and raw bytes share a single file boundary.
            commit_once(p,canonical(row)+b'\n'+compressed)
        info,blob = p.read_bytes().split(b'\n',1)
        row = json.loads(info)
        require(row['start']==start and row['sha']==digest(gzip.decompress(blob)),'record')
        rows.append(row)
        if len(rows)%10==0:
            print('practice',start+BLOCK,flush=True)
    if stop==COUNT:
        commit_once(ROOT/'practice.json',canonical(rows)+b'\n')


def data(mode,start=0,end=10000):
    require(start%BLOCK==0 and end%BLOCK==0 and 0<=start<end<=COUNT,'split')
    for offset in range(start,end,BLOCK):
        info,blob = (PATH/f'{offset}.gz').read_bytes().split(b'\n',1)
        raw = gzip.decompress(blob)
        require(digest(raw)==json.loads(info)['sha'],'evidence')
        for m,x,y in json.loads(raw):
            if m==mode:
                yield x,y


if __name__=='__main__':
    import sys
    cache(int(sys.argv[1]) if len(sys.argv)>1 else COUNT)
