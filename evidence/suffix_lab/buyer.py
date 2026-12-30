"""Practice only on the four old sources. No device metadata reaches the buyer."""
from lab.policy import Margins
from lab.merge_transducer import learn,predict
from .mixed import Solver
from .algebra import investigate,KEYS
from .world import KINDS,sample,oracle
from copy import deepcopy
import json
from time import process_time_ns as clock

ACTIONS=('stop','random','balance','probe')
def initial(rows):
    if len(rows)!=8:raise ValueError()
    m=Solver().advance(rows)
    p,work=learn(rows,4)
    g,c=m.select(p)
    warm,b=learn(rows[:4],4)
    forecasts=[predict(warm,w) for w,_ in rows[4:]]
    misses=sum(a!=v for f,(_,y) in zip(forecasts,rows[4:]) for a,v in zip(f,y))
    coverage=len(set(w[0] for w,y in rows))
    ones=sum(sum(y) for w,y in rows)
    raw=[('coverage',coverage),('balance',min(ones,96-ones)//8)]
    stats=[('accepted',min(2,len(m.valid))),('pending',bool(m.partial)),
           ('error',min(4,misses//5)),('memory',min(5,len(g).bit_length()))]
    return m,g,dict(raw=raw,stats=stats,prefix=forecasts,merge=[work,b])

def features(meta,action,mode='live',swap=None):
    raw=meta['raw']
    if mode=='blind':stats=[('masked',i) for i in range(4)]
    elif mode=='swapped':stats=swap['stats']
    else:stats=meta['stats']
    return [(action,*t) for t in raw+stats]+[(action,'joint',stats[0][1],stats[1][1]),(action,'bias')]

def policy(meta,fit,mode='live',swap=None):
    values={a:fit.value(features(meta,a,mode,swap)) for a in ACTIONS}
    return max(ACTIONS,key=lambda a:values[a]),values

def acquire(start,tape,action,reply):
    data=list(start)
    if action=='stop':return data,[]
    if action=='probe':return investigate(start,reply)
    if action not in ACTIONS:raise ValueError(action)
    for w in tape[8:16]:
        if action=='balance':
            counts=[sum(x[0]==k for x,_ in data) for k in KEYS]
            j=min(KEYS,key=lambda i:counts[i])
            w=(j,)+w[1:]
        data.append((w,reply(w)))
    return data,[]

def practice(seed,kind):
    tape=sample(seed)
    reply=oracle(seed,kind)
    start=[(w,reply(w)) for w in tape[:8]]
    m,g,meta=initial(start)
    goals=sample(seed,36,32,'practice')
    out={}
    for a in ACTIONS:
        d,_=acquire(start,tape,a,reply)
        q=deepcopy(m).advance(d)
        p,work=learn(d,4)
        h,_=q.select(p)
        correct=sum(tuple(predict(h,w))==reply(w) for w in goals)
        out[a]=dict(win=correct,n=len(d),pay=correct/32-.01*(len(d)-8),cost=q.bill,merge=work)
    return dict(seed=seed,kind=kind,meta=meta,results=out)

def fit(rows,mode):
    return Margins().fit([(features(r['meta'],a,mode),r['results'][a]['pay']) for r in rows for a in ACTIONS])

if __name__=='__main__':
    for seed in range(4000,4016):
        for kind in KINDS:
            t=clock()
            result=practice(seed,kind)
            print(json.dumps(dict(result,elapsed=clock()-t),separators=(',',':')),flush=True)
