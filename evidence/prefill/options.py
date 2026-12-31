"""One device per investigation. All local alternatives face the same future purchases."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random
import resource
import sys
from work.route import commit_once,canonical,digest
from rollup.practice import now,since,finish
from lab.prefill import OBSERVED,probe,check
from .option_port import investigate,size
from .inquiry import charges

ACTIONS = list(product(range(2),repeat=3))


def questions(i,n,rng):
    keys = range(3*n)
    pair = rng.sample(keys,2)
    x = [[1],[1,12]]
    for j in range(14):
        b = rng.choice(keys)
        if i%3==0:
            w = pair
        elif i%3==1:
            w = rng.choices(keys,k=rng.choice([1,2,2,2]))
        else:
            w = [rng.choice(pair),rng.choice(keys)]
        if j%3==0:
            v = [2,4]
        elif j%3==1:
            v = [rng.randint(1,6),rng.randint(1,6)]
        else:
            v = [rng.randrange(7),rng.randrange(7)]
        x.append(probe(list(zip(w,v)),b))
    return x


def later(x,n,rng):
    exposures = defaultdict(list)
    for word in x[2:]:
        exposures[word[-1]-154].extend((v-7)//7 for v in word[1:-2])
    q = []
    keys = range(3*n)
    for j in range(16):
        if j%4==3:
            b,u,v = [rng.choice(keys) for _ in range(3)]
        else:
            b = rng.choice(list(exposures))
            bag = list(dict.fromkeys(exposures[b]))
            u = rng.choice(bag)
            if j%4==0:
                v = u
            elif j%4==1:
                v = rng.choice(keys)
            else:
                v = rng.choice([k for k in bag if k!=u] or [u])
        a,c = [(2,2),(4,0),(2,4),(rng.randint(1,6),rng.randrange(7))][j//4]
        q.append(probe([(u,a),(v,c)],b))
    return q


def options(q,reverse):
    result = []
    for z in q:
        a,c,r = z[1]%7,z[2]%7,(z[-1]-154)%7
        forecasts = []
        for total,first,second in ACTIONS:
            value = min(6,first*a+second*c) if total else (c if second else a*first)
            observed = int(OBSERVED[r,value])
            forecasts.append(6-observed if reverse else observed)
        result.append(forecasts)
    return result


def lesson(i):
    ask = investigate(i)
    n = size(i)
    rng = Random(17196350+i)
    x = questions(i,n,rng)
    y = [ask(a) for a in x]
    q = later(x,n,rng)
    row = dict(i=i,slots=n,x=x,y=y,q=q,forecast=options(q,y[0]==5),bill=charges(x+q))
    row['before'] = digest(canonical(row))
    row['future'] = [ask(a) for a in q]
    return row


def generate(root,lo,hi):
    check(0<=lo<hi<=500)
    root.mkdir(exist_ok=True,parents=True)
    files = ('prefill/options.md','prefill/option_port.py','prefill/options.py','prefill/host.py',
             'prefill/inquiry.py','prefill/small.py','lab/prefill.py','lab/infix.py','infix/host.py',
             'rollup/practice.py','work/route.py')
    commit_once(root/'key',canonical({p:digest(Path(p).read_bytes()) for p in files}))
    for j in range(lo,hi):
        path = root/f'{j}.json'
        if not path.exists():
            t = now()
            data = [lesson(i) for i in range(j*20,(j+1)*20)]
            bill = dict(time=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(path,canonical([data,bill]))
        print(j,flush=True)


if __name__=='__main__':
    root = Path(sys.argv[1])
    if len(sys.argv)>2:
        generate(root,*map(int,sys.argv[2:]))
    else:
        finish(root)
