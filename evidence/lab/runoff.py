"""Capacity-limited storage, connections and transit via D01. No evaluation access."""
from bookflow.compile import Emitter
from .graph import check,Program
from .integer_batch import run
import numpy as np


def valid(k,c,pairs):
    check(k in ('Keep','Flip','Local','Direct','Transit'))
    if k in ('Keep','Flip','Local'):
        check(len(c)==len(pairs)==0)
        return
    check(len(c)==8 and all(type(a) is int and 2<=a<=6 for a in c))
    check(len(pairs)==4 and all(len(p)==2 for p in pairs))
    check(all(type(i) is int for p in pairs for i in p))
    check(sorted(i for p in pairs for i in p)==list(range(8)))


def build(k,c=(),pairs=()):
    valid(k,c,pairs)
    e = Emitter()
    token = e.node('input')
    total = e.cell()
    result = e.read(total)
    if k in ('Keep','Flip'):
        result = e.add(result,e.gather(token,[(i%18)//2 for i in range(144)]))
    else:
        dry = e.gather(token,[8*(t&1) for t in range(144)])
        def update(site,limit,extra=None):
            last = e.cell()
            existing = e.gather(e.add(e.read(last),dry),[max(0,(j&7)-(j>>3)) for j in range(16)])
            supply = e.gather(token,[(t%18)//2 if t//18==site else 0 for t in range(144)])
            level = e.add(existing,supply)
            if extra is not None:
                level = e.add(level,extra)
            e.write(last,e.gather(level,[min(limit,i) for i in range(23)]))
            return e.gather(level,[max(0,i-limit) for i in range(23)])
        if k=='Local':
            for j in range(8):
                result = e.add(result,update(j,4))
        else:
            for i,j in pairs:
                spill = update(i,c[i])
                if k=='Transit':
                    lag = e.cell()
                    e.write(lag,spill)
                    spill = e.read(lag)
                result = e.add(result,update(j,c[j],spill))
    e.write(total,result)
    return e.finish(result)


def feature(raw,words,scalar=False):
    vm = Program.load(raw)
    check(vm.dump()==raw)
    if not words or scalar:
        return np.array([vm.run(w)[-1] for w in words],np.int64)
    lengths = np.array([len(w) for w in words])
    data = np.zeros((len(words),lengths.max()),np.int64)
    for i,w in enumerate(words):
        data[i,:len(w)] = w
    return run(vm,data)[np.arange(len(words)),lengths-1]


def fit(z,y):
    z = np.asarray(z,np.float64)
    check(len(z)==len(y) and np.isfinite(y).all())
    return float(np.clip(z@y/(z@z),-1.15,1.15)) if z@z else 1.


def quality(pred,mean):
    d = np.abs(np.asarray(pred)-mean)
    return [int((d<=2).sum()),float(d.sum())]
