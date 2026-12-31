"""Read the saved D01 graphs. Keep calibration and reporting separate from selection."""
import sys
from math import fsum
import numpy as np
from lab.averaging import execute,refit
from .records import archive,read,canonical,digest,measure,require,eligible
from .port import prices


def code(z):
    return digest(z.astype(np.uint8).tobytes())


def scores(train,z,y,truth,ok):
    sign = refit(train,y)
    predicted = 7-z if sign else z
    good = predicted==truth
    confusion = np.bincount(8*z.ravel()+truth.ravel(),minlength=64).reshape(8,8)
    paid = 7-train if sign else train
    opposite = 7-predicted
    require(good.shape==(128,12),'goals')
    def count(u):
        return int(u.sum()) if ok else 0
    return dict(ok=ok,head=sign,hits=count(good),q=count(good)/1536,
                independent=count(good[:64]),walk=count(good[64:]),first=count(good[:,0]),
                later=count(good[:,1:]),inverse=count(opposite==truth),
                paid_wrong=int(np.count_nonzero(paid!=y)),head_floor=1536-int(confusion.max(1).sum()),
                confusion=confusion.tolist(),raw=code(z),training=code(train),prediction=code(predicted))


def grade(t,goal,stages):
    require(t['sha']==digest(canonical([t['x'],t['y']])) and
            t['prices']=={str(n):prices(n) for n in (16,32)},'bought data')
    truth = np.asarray(goal['y'])
    key = t['g'],t['k']
    require((goal['g'],goal['k'])==key,'target')
    g,k = key
    arms,cache = {},{}
    def run(raw):
        return execute(raw,t['x']),execute(raw,goal['x'])
    for stage in stages:
        require(stage['sha']==t['sha'] and key==(stage['g'],stage['k']),'case')
        for m,a in stage['arms'].items():
            require(m not in arms,'duplicate')
            lock = digest(a['raw'].encode())
            require(lock==a['sha'],'mutated program')
            first = m.endswith('-cold')
            if 'prefix' in a:
                n = 32 if first else 16
                require(a['prefix']==digest(canonical([t['x'][:n],t['y'][:n]])),'fit inputs')
            ok = eligible(a['cost']) and eligible(t['cost'],10)
            # Only immutable operator results are shared within one grade.
            # Never carry calibration or answers between arms or installations.
            if lock not in cache:
                cache[lock] = measure(run,a['raw'])
            (train,z),_ = cache[lock]
            arms[m] = {}
            for n in ([32] if first else [16,32]):
                value,fee = measure(scores,train[:n],z,t['y'][:n],truth,ok)
                arms[m][str(n)] = dict(value,cost=fee,artifact=lock)
    return dict(g=g,k=k,sha=t['sha'],arms=arms,execution={h:f for h,(_,f) in cache.items()})


if __name__=='__main__':
    buyer = sys.argv[1]
    stages = [read(s+'-'+buyer) for s in ('base','simple','deeper')]
    d,goals=read('tapes-'+buyer),read('goals')
    archive('grade-'+buyer,lambda g,k:grade(d[g,k],goals[g,k],[s[g,k] for s in stages]))
