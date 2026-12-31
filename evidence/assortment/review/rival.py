"""Conditional ranker search and entropy-directed public offers."""
from contextlib import contextmanager
from collections import Counter
import ctypes as ct
from hashlib import sha256
import json
import os
import random

B,U,D=ct.c_uint8,ct.c_uint64,ct.c_double
F=40320
OPS=('rank_trials','surviving_ranks','classes','nodes','mask_work','leaves','exhausted')
OPEN=[[1,1,1],[2,2,2]]
TOP=[255,255,255]


def _key(v):
    return sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _validate(y):
    if type(y) is not list or len(y)!=8 or sum(y)!=6 or any(
            type(i) is not int or not 0<=i<=6 for i in y):
        raise ValueError('invalid aggregate')


def _clear(y,d):
    return y[d:]+y[:d]


def _hist(item):
    return [6*int(i==item) for i in range(8)]


def _test(top):
    u,v=sorted(range(8),key=lambda i:(-top[i],i))[:2]
    if top[v]:
        b=255^(1<<u)
    else:
        v,b=u,255
    a=b^(1<<v)
    return [a,a,b],v


def _law(x,z):
    if (x[:2]!=OPEN or z[:2]!=[_hist(0),_hist(1)]):
        raise ValueError('calibration')
    if x[2]==TOP:
        q,v=_test(z[2])
        if x[3]==q:
            return int(z[3][v]==0)
    if x[2:4]==[[1,1,255],[2,2,255]]:
        return int(z[2]!=z[3])
    if x[2]==[1,255,255]:
        if z[2]!=_hist(0):
            return 0
        if x[3]==[2,255,255]:
            return int(z[3]==_hist(1))
    raise ValueError('requires a registered law probe')


def _predict(mode,ranks,order):
    v=[0]*8
    for row in ranks:
        item=None
        for mask in order:
            if mode and item is not None and mask>>item&1:
                continue
            item=next(t for t in row if mask>>t&1)
        v[item]+=1
    return v


@contextmanager
def _table():
    lib=ct.CDLL(os.environ.get('ASSORTMENT_RIVAL_LIB','work/.cache/assortment/rival.so'))
    ptr=ct.c_void_p
    pb,pu,pd=ct.POINTER(B),ct.POINTER(U),ct.POINTER(D)
    lib.start_rival.argtypes=[]
    lib.start_rival.restype=ptr
    lib.end_rival.argtypes=[ptr]
    lib.end_rival.restype=None
    for function in (lib.next_rival,lib.fit_rival):
        function.argtypes=[ptr,ct.c_int,ct.c_int,pb,pb,pb,pu,pd]
        function.restype=ct.c_int
    p=lib.start_rival()
    if not p:
        raise MemoryError('rank table')
    try:
        yield lib,p
    finally:
        lib.end_rival(p)


def _rows(x,y):
    return (B*(3*len(x)))(*sum(x,[])),(B*(8*len(y)))(*sum(y,[]))


def _choice(table,m,x,z):
    lib,p=table
    q=(B*3)()
    stats=(U*256)()
    h=D()
    res=lib.next_rival(p,m,len(x),*_rows(x,z),q,stats,ct.byref(h))
    work=dict(zip(OPS,stats))
    if res==-1:
        # The work bound could expire before the first witness.
        fallback=random.Random(754137+len(x))
        return [fallback.randrange(1,256) for _ in range(3)],dict(phase='bound',work=work)
    if res:
        raise RuntimeError('offer search')
    work.update(menu=stats[7],history_rejections=stats[8],samples=stats[9],
                offer_evaluations=(stats[7]-stats[8])*stats[9],chosen=stats[10])
    work.update(risk_trials=stats[240],risk_pairs=stats[241],shortlisted=stats[242])
    counts=Counter(stats[12:12+stats[11]])
    return q[:],dict(phase='entropy',mode=m,entropy=h.value,reduction=stats[243]/1e9,forecast=sorted(
        [k,n] for k,n in counts.items()),work=work)


def buyer(ask):
    x,y,z,events=[],[],[],[]
    def buy(q,detail):
        events.append(dict(detail,n=len(x),before=_key([x,y,q])))
        a=ask(q[:])
        _validate(a)
        x.append(q[:])
        y.append(a[:])
        z.append(_clear(a,y[0].index(6)))
    for k in range(2):
        buy(OPEN[k],dict(phase='offset',forecast=_hist(k)))
        if z[k]!=_hist(k):
            raise ValueError('identity order')
    buy(TOP,dict(phase='leaders',forecast='six choices among eight'))
    test,index=_test(z[2])
    buy(test,dict(phase='law',item=index,forecast=dict(static_at_least=z[2][index],sticky=0)))
    m=_law(x,z)
    # Unanimity witnesses one ordered prefix common to all positions.
    if not m and 6 in z[2]:
        found=[z[2].index(6)]
        while len(found)<7:
            remaining=255-sum(1<<i for i in found)
            buy([remaining]*3,dict(phase='common',remaining=remaining,forecast='unanimous or split'))
            if 6 not in z[-1]:
                break
            found.append(z[-1].index(6))
        if len(found)==7:
            found.append(28-sum(found))
            while len(x)<32:
                g=random.Random(234724176+len(x))
                q=[g.randrange(1,256) for _ in range(3)]
                buy(q,dict(phase='known',forecast=_predict(0,[found]*6,q)))
    totals=Counter(orders=32,actions=160,settings=768,readings=256,mode=m)
    if len(x)<32:
        with _table() as table:
            totals['table_entries']=255*F
            while len(x)<32:
                q,e=_choice(table,m,x,z)
                buy(q,e)
                totals.update({k:v for k,v in e['work'].items() if k!='chosen'})
                totals['bound_calls']+=1-int(e['work']['exhausted'])
    return dict(x=x,y=y,events=events,work=dict(totals))


def solve(x,y):
    if len(x) not in (16,32) or len(x)!=len(y):
        raise ValueError('expected 16 or 32 orders')
    for q,v in zip(x,y,strict=True):
        _validate(v)
        if len(q)!=3 or any(type(j) is not int or j not in range(1,256) for j in q):
            raise ValueError('offer shape')
    d=y[0].index(6)
    z=[_clear(v,d) for v in y]
    m=_law(x,z)
    work=dict(mode=m,offset=d)
    literal=[0,[list(range(8)) for _ in range(6)]]
    work['constant_checks']=len(x) if not m and d<2 else 0
    if work['constant_checks'] and [_predict(*literal,q) for q in x]==z:
        # The matching deterministic control has more mass than all other
        # compatible laws together under the balanced five-law prior.
        work.update(literal=True,medoid=literal,medoid_error=0,error=0,
                    table_entries=0,constant_checks=len(x))
        return literal,work
    with _table() as (lib,p):
        raw=(B*96)()
        log=(U*32)()
        score=(D*3)()
        ret=lib.fit_rival(p,m,len(x),*_rows(x,z),raw,log,score)
        if ret:
            raise RuntimeError('cover search failed without compatible rankings')
    medoid,spec=([m,[raw[k:k+8] for k in range(base,base+48,8)]] for base in (0,48))
    def paid(a):
        return sum(sum(abs(i-j) for i,j in zip(_predict(*a,q),cost))
                   for q,cost in zip(x,z))
    work.update(dict(zip(OPS+('scored','scenarios','edits','moves','restarts','rank_forecasts','draws',
             'chain','chain_exact','chain_loss','repair_evaluations','pair_candidates',
             'pair_updates','pair_intersections','pair_changes'),log)))
    work.update(literal=False,medoid=medoid,table_entries=255*F,medoid_error=paid(medoid),
                error=paid(spec),medoid_estimate=min(1.,score[0]),estimate=min(1.,score[1]),mass=score[2])
    work.update(mask_limit=320000000,leaf_limit=120000,record_limit=350000,
                repair_limit=6000000,paid_checks=2*len(x))
    if work['medoid_error'] and (not work['chain'] or work['chain_exact']):
        raise ValueError('inconsistent exact cover')
    return spec,work
