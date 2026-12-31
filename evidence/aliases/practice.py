"""Only public mask and measured sign leave each smaller practice investigation."""
import gzip
import json
from random import Random
from .host import source, port, charges, OPEN
from .acquire import ROOT, CACHE, measure
from .simple import askbit
from work.route import commit_once, canonical, digest, require

CHUNK = 100


def experience(i):
    # Separate worlds, noise and policy tapes. Foreknowledge of the ordinary
    # display in training is available to every encoder.
    g = 3100000+i
    kind,rule,_ = source(g,('Share','Subscribe')[i%2])
    ask = port((kind,rule[:1+i%3],0),g)
    proposal = Random(5700000+i)
    x = [proposal.randrange(4096) for _ in range(30)]
    words = OPEN+[askbit(v,False) for v in x]
    y = list(map(ask,words))
    return [x,y],charges(words)


def batch(offset,n):
    records = [experience(i) for i in range(offset,offset+n)]
    p = records[0][1]
    require(all(b==p for _,b in records),'cost changed')
    return [row for row,_ in records],p


def collect(label,offset,n,limit=0):
    require(n%CHUNK==0,'chunks')
    base = CACHE/'practice'/label
    base.mkdir(parents=True,exist_ok=True)
    data,bills = [],[]
    for a in range(offset,offset+n,CHUNK):
        p = base/str(a)
        if not p.exists():
            (rows,work),cost = measure(batch,a,CHUNK)
            commit_once(p,canonical([rows,work,cost]))
        rows,work,cost = json.loads(p.read_bytes())
        data.extend(rows)
        bills.append(cost)
        if len(data)==limit:
            print('checkpoint',a,digest(p.read_bytes()))
            return
    out = ROOT/f'{label}.json.gz'
    commit_once(out,gzip.compress(canonical(data),compresslevel=9,mtime=0))
    result = dict(count=n,each=work,cpu=sum(b['cpu'] for b in bills),
                  wall=sum(b['wall'] for b in bills),kib=max(b['kib'] for b in bills),
                  hash=digest(canonical(data)),size=out.stat().st_size,
                  first=digest((base/str(offset)).read_bytes()))
    commit_once(ROOT/f'{label}-bill.json',canonical(result)+b'\n')
    print(result)


if __name__=='__main__':
    import sys
    if len(sys.argv)>1:
        collect('practice',0,10000,CHUNK)
    else:
        collect('practice',0,10000)
        collect('practice-check',20000,500)
