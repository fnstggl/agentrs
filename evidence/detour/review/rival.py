"""Adaptive directional tests followed by exact conditional backup search."""
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
import json
import os
import random

I = list(range(4))*6
OPEN = [[[k]+I,[k]+I] for k in range(2)]
SCREEN = [[2]+[2,0,3,1]*3+[2,2,3,1]*2+[2,2,3,0],[0]+I]
SHORT = [[0]+I,[0]+[0,0,0,0, 0,2,0,0, 0,3,0,0, 1,0,0,0, 1,1,0,0, 1,2,0,0]]
SHORTS = [[],*[ [i] for i in range(6)]]
P,F=6**9,5**9
B,L=ct.c_uint8,ct.c_uint64
COUNTERS=('primary','stored','directional_orders','expanded','tested','menu_orders',
          'menu_evaluations','reserved_key_bytes')


def _validate(seq,n):
    if (type(seq) is not list or len(seq)!=n or
        any(type(a) is not int or a not in range(4) for a in seq)):
        raise ValueError('expected public digits')


def _lawful(page):
    if page[1:]==I:
        return True
    arcs={(r,page[j+r]) for j in range(1,25,4) for r in range(4)}
    return all((v,u) not in arcs for u,v in arcs)


def _canon(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':')).encode()


def _without(d,reply):
    _validate(reply,2)
    return [(u-d)%4 for u in reply]


def _program(mode,word,pair):
    result=[]
    a,b=pair
    for start in range(2):
        if len(word)<2:
            r=(b[0]+start)%4
            if word:
                r=b[1+word[0]*4+r]
        else:
            r=(a[0]+start)%4
            for page in (a,b):
                old=r
                for i in word:
                    u,v=divmod(i,5)
                    x=page[1+4*u+r]
                    if x==(old if mode else r):
                        x=page[1+4*(v+(v>=u))+r]
                    old,r=r,x
        result.append(r)
    return result


def _short(d):
    return [w for w in SHORTS if w or d<2]


def _filter(letters,pair,obs):
    return [w for w in letters if _program(0,w,pair)==obs]


@contextmanager
def _pool():
    lib=ct.CDLL(os.environ.get('DETOUR_RIVAL_LIB','work/.cache/detour/rival.so'))
    h,b,l=ct.c_void_p,ct.POINTER(B),ct.POINTER(L)
    lib.begin_search.argtypes=[]
    lib.begin_search.restype=h
    lib.release_search.argtypes=[h]
    lib.release_search.restype=None
    lib.feed_order.argtypes=[h,b,ct.c_int,l]
    lib.feed_order.restype=ct.c_int
    lib.order_at.argtypes=[h,b,l]
    lib.order_at.restype=None
    lib.survivors.argtypes=[h,b,ct.c_int]
    lib.survivors.restype=ct.c_int
    obj=lib.begin_search()
    if not obj:
        raise MemoryError('primary bank')
    try:
        yield lib,obj
    finally:
        lib.release_search(obj)


def _observe(state,order,obs,primary):
    if primary and not all(_lawful(p) for p in order):
        raise ValueError('requires the directional opening')
    lib,obj=state
    log=(L*8)()
    ret=lib.feed_order(obj,(B*50)(*order[0],*order[1]),4*obs[0]+obs[1],log)
    if ret:
        raise ValueError('empty support or insufficient storage')
    work=dict(zip(COUNTERS,log))
    work.update(count=log[1]*(2*F if log[0] else 1),primary_generated=P,complete=True)
    return work


def _propose(state):
    lib,obj=state
    order=(B*50)()
    log=(L*21)()
    lib.order_at(obj,order,log)
    return [order[:25],order[25:]],dict(phase='directional' if log[19] else 'joint',
            forecast=log[:16],selected=log[16],offers=log[17],sample=log[18],stored=log[20])


def _manual(seed):
    rng=random.Random(seed)
    return [[rng.randrange(4) for _ in range(25)] for _ in range(2)]


def buyer(ask):
    """Buy all thirty-two measurements. Forecast bins are raw, before the offset."""
    x,y,events=[],[],[]

    def buy(pair,trace):
        event=dict(trace,n=len(x),before=sha256(_canon([x,y,pair])).hexdigest())
        events.append(event)
        reply=ask([row[:] for row in pair])
        _validate(reply,2)
        x.append([row[:] for row in pair])
        y.append(reply[:])
        return _without(y[0][0],reply)
    for k,pair in enumerate(OPEN):
        if buy(pair,dict(phase='opening'))!=[k,k+1]:
            raise ValueError('invalid opening')
    obs=buy(SCREEN,dict(phase='separate'))
    if obs==[0,1]:
        letters=_short(y[0][0])
        tested=0
        for i in range(3,32):
            pair=SHORT if i==3 else _manual(829318+i)
            forecast=[0]*16
            for w in letters:
                u,v=_program(0,w,pair)
                forecast[4*u+v]+=1
            tested+=len(letters)
            letters=_filter(letters,pair,buy(pair,dict(phase='short',forecast=forecast)))
            if len(letters)!=1:
                raise ValueError('short model')
        work=dict(short=True,complete=True,count=1,short_evaluations=2*tested)
    else:
        with _pool() as state:
            work=_observe(state,SCREEN,obs,True)
            while len(x)<32:
                pair,trace=_propose(state)
                work=_observe(state,pair,buy(pair,trace),work['primary'])
            work['short']=False
    work.update(orders=len(x),moves=len(x)*53)
    return dict(x=x,y=y,events=events,work=work)


def _fresh_choice(bank):
    if len(bank)<3:
        return 0,dict(draws=0,method='first')
    # Estimate expected equality under the public fresh four-page mixture.
    rng=random.Random(7320486)
    draws=min(2048,65536//len(bank))//2*2
    weights=[0]*len(bank)
    for j in range(draws):
        if j%2:
            pages=[[rng.randrange(4) for _ in range(24)] for _ in range(4)]
        else:
            pages=[sum([rng.sample(range(4),4) for _ in range(6)],[]) for _ in range(4)]
        root=rng.randrange(4)
        pred=[]
        votes=[0]*4
        for mode,word in bank:
            r=root
            for page in pages:
                old=r
                for i in word:
                    u,v=divmod(i,5)
                    x=page[4*u+r]
                    if x==(old if mode else r):
                        x=page[4*(v+(v>=u))+r]
                    old,r=r,x
            pred.append(r)
            votes[r]+=1
        for k,v in enumerate(pred):
            weights[k]+=votes[v]
    return weights.index(max(weights)),dict(draws=draws,method='agreement',votes=weights)


def solve(x,y):
    if len(x) not in (16,20,24,32) or len(x)!=len(y):
        raise ValueError('prefix')
    for order,reply in zip(x,y,strict=True):
        if len(order)!=2:
            raise ValueError('two pages')
        for p in order:
            _validate(p,25)
        _validate(reply,2)
    d=y[0][0]
    v=[_without(d,a) for a in y]
    if x[:3]!=OPEN+[SCREEN] or v[:2]!=[[0,1],[1,2]]:
        raise ValueError('unrecognized opening')
    if v[2]==[0,1]:
        words=_short(d)
        tests=0
        for pair,z in zip(x[3:],v[3:],strict=True):
            tests+=len(words)
            words=_filter(words,pair,z)
        if not words:
            raise ValueError('short model')
        answer=[0,words[0]]
        work=dict(short=True,count=len(words),complete=True,short_evaluations=tests)
    else:
        with _pool() as state:
            work={'primary':True}
            for pair,z in zip(x[2:],v[2:],strict=True):
                work=_observe(state,pair,z,work['primary'])
            cap=256
            raw=(B*(cap*10))()
            n=state[0].survivors(state[1],raw,cap)
            bank=[[raw[10*j],raw[10*j+1:10*j+10]] for j in range(n)]
        selected,detail=_fresh_choice(bank)
        answer=bank[selected]
        work.update(short=False,offered=bank,full_bank=n==work['count'],selected=selected,
                    choice=detail,decision_evaluations=n*detail['draws'])
    if any(_program(*answer,p)!=obs for p,obs in zip(x,v,strict=True)):
        raise ValueError('inconsistent selected word')
    work.update(offset=d,verified=len(x))
    return answer,work
