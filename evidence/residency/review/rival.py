"""Public binary orders, adaptive inquiry and independent size reconstruction."""
from collections import Counter
import ctypes as ct
from functools import lru_cache
import hashlib
import json
import os

OPEN=[[0]*16,[0,1]*8]
SEPARATE=[0,1,0,2,0,3,0,4,0,5,6,7,5,8,9,7]
WORK=('histories','comparisons','ineq','visits','bounds','updates','nodes','leaves',
      'samples','completed','likelihoods','groups','proposals','accepted',
      'candidates','rollouts','forecast_trials','decisions','synthetic',
      'loss_terms','simulated')


def stamp(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
                                     allow_nan=False).encode()).hexdigest()


@lru_cache(None)
def native():
    f=ct.CDLL(os.environ.get('RESIDENCY_RIVAL_LIB','work/.cache/residency/rival.so')).resident
    p=ct.c_void_p
    f.argtypes=[ct.c_int,p,p,ct.c_int,p,p,p,p]
    f.restype=ct.c_int
    return f


def control(x,y):
    h=y[0][0]
    for j in (1,2):
        if all([h^int(i>=j and w[i]==w[i-j]) for i in range(16)]==r
               for w,r in zip(x,y,strict=True)):
            return j-1
    return None


def request(x,y,buy=False):
    n=len(x)
    raw=lambda v:(ct.c_int*(16*n))(*(k for w in v for k in w))
    detail=(ct.c_uint64*len(WORK))()
    result=(ct.c_int*42)()
    state=(ct.c_uint64*14)()
    stats=(ct.c_double*21)()
    code=native()(n,raw(x),raw(y),int(buy),result,detail,stats,state)
    if code:
        raise ValueError(('inference',code,n))
    info={'counters':dict(zip(WORK,detail)),
          'status':{str(i+2):dict(exhausted=bool(state[4*i]),enumerated=state[4*i+1],
                      sampled=state[4*i+2]) for i in range(2)},
          'complete':bool(state[0] and state[4]),'truncated_fallback':bool(state[8]),
          'empty_default':bool(state[13]),'collected':state[9],'retained':state[10],'mass':stats[18],
          'importance_ess':stats[19],'recent_share':stats[20]}
    if buy:
        predictions=[min(1.,abs(y[0][0]-v)) for v in stats[:16]]
        info.update(predictions=predictions,gain=stats[16])
        return result[:16],info
    info.update(projected_cost=stats[16],peak_cost=stats[17],
                peak=[result[21],result[22:]],peak_multiplicity=state[11],
                issued_multiplicity=state[12])
    return [result[0],result[1:21]],info


def solve(x,y):
    if len(x) not in (16,32) or len(x)!=len(y) or x[:2]!=OPEN:
        raise ValueError('prefix')
    if any(len(w)!=16 or any(type(i) is not int or not 0<=i<20 for i in w) for w in x):
        raise ValueError('orders')
    if any(len(w)!=16 or any(type(i) is not int or i not in (0,1) for i in w) for w in y):
        raise ValueError('replies')
    c=control(x,y)
    if c is not None:
        return [c,[]],dict(control=c,control_tests=c+1)
    spec,work=request(x,y)
    work['control_tests']=2
    return spec,work


def active(ask):
    x,y,events=[],[],[]
    work=Counter()
    def purchase(word,event):
        event['before']=stamp([x,y,word])
        events.append(event)
        r=ask(word.copy())
        if len(r)!=16 or any(type(v) is not int or v not in (0,1) for v in r):
            raise ValueError('response')
        x.append(word)
        y.append(r.copy())
        work.update(orders=1,moves=18,replies=16)
    for w in OPEN:
        purchase(w.copy(),dict(reason='control'))
    purchase(SEPARATE.copy(),dict(reason='timing'))
    mode=control(x,y)
    work['control_tests']=2 if mode is None else mode+1
    while len(x)<32:
        n=len(x)
        if mode is None:
            word,detail=request(x,y,True)
            work.update(detail['counters'])
            detail['reason']='information'
        else:
            word=[(i+(n%4)*(i//4)+n)%20 for i in range(16)]
            lag=mode+1
            detail=dict(reason='known',predictions=[y[0][0]^int(i>=lag and word[i]==word[i-lag])
                                                  for i in range(16)])
        purchase(word,detail)
    return dict(x=x,y=y,work=dict(work),events=events)
