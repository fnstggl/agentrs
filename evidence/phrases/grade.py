"""Independent D01 execution and fresh sign-only readout for every committed graph."""
import sys
import numpy as np
from lab.phrase_cost import build,execute,head
from .records import archive,read,canonical,digest,measure,require,eligible
from .port import history,prices

STAGES = ('base','library','random','single','group','deep','rival')
BUYERS = ('uniform','tour','isolate','resolve','rival')


def code(z):
    return digest(z.astype(np.int8).tobytes())


def scores(train,z,y,truth,ok):
    sign = head(train,y)
    predicted = sign*z
    good = predicted==truth
    require(good.shape==(128,44) and 1<=z.min()<=z.max()<=4 and
            np.all((1<=np.abs(truth))&(np.abs(truth)<=4)) and
            np.all(np.sign(truth)==np.sign(truth[0,0])),'goals')
    confusion = np.bincount((4*(z-1)+np.abs(truth)-1).ravel().astype(int),minlength=16).reshape(4,4)
    def count(u):
        return int(u.sum()) if ok else 0
    return dict(ok=ok,head=sign,hits=count(good),q=count(good)/5632,
                iid=count(good[:64]),subset=count(good[64:]),whole=count(good.all(1)),
                final=count(predicted.sum(1)==truth.sum(1)),inverse=count(-predicted==truth),
                paid_wrong=int(np.count_nonzero(sign*train!=y)),head_floor=5632-int(confusion.max(1).sum()),
                confusion=confusion.tolist(),raw=code(z),training=code(train),prediction=code(predicted))


def grade(t,goal,stages):
    x,y=t['x'],t['y']
    history(x,y,32)
    require(t['sha']==digest(canonical([x,y])) and
            t['prices']=={str(n):prices(n) for n in (16,32)},'bought data')
    truth = np.asarray(goal['y'])
    key = t['g'],t['k']
    require((goal['g'],goal['k'])==key,'target')
    g,k = key
    arms,cache = {},{}
    oracle = stages[0]['arms']['oracle']['spec']
    def run(raw):
        return execute(raw,x),execute(raw,goal['x'])
    for stage in stages:
        require(stage['sha']==t['sha'] and key==(stage['g'],stage['k']),'case')
        for m,a in stage['arms'].items():
            require(m not in arms,'duplicate')
            lock = digest(a['raw'].encode())
            require(lock==a['sha'] and build(**a['spec']).dump()==a['raw'],'mutated program')
            cold = m.endswith('-cold')
            if m not in ('line','oracle'):
                n = 32 if cold else 16
                require(stage['log'][str(n)]['prefix']==digest(canonical([x[:n],y[:n]])),'fit inputs')
            ok = eligible(a['cost']) and eligible(t['cost'],10)
            if lock not in cache:
                cache[lock] = measure(run,a['raw'])
            (train,z),_ = cache[lock]
            spec = a['spec']
            wrong = None
            if 'matrix' in spec and 'matrix' in oracle:
                wrong = int(np.count_nonzero(np.asarray(spec['matrix'])!=oracle['matrix']))
            arms[m] = {}
            for n in ([32] if cold else [16,32]):
                value,fee = measure(scores,train[:n],z,y[:n],truth,ok)
                arms[m][str(n)] = dict(value,cost=fee,artifact=lock,wrong=wrong,
                            policy=spec['kind']==oracle['kind'],exact=spec==oracle)
    require(len(arms)==22,'membership')
    return dict(g=g,k=k,sha=t['sha'],arms=arms,execution={h:f for h,(_,f) in cache.items()})


if __name__=='__main__':
    buyer = sys.argv[1]
    stages = [read(s+'-'+buyer) for s in STAGES]
    d,goals=read('tapes-'+buyer),read('goals')
    archive('grade-'+buyer,lambda g,k:grade(d[g,k],goals[g,k],[s[g,k] for s in stages]))
