"""Deterministic column inference from four-site occupancy readings."""
from collections import Counter
import ctypes as ct
from hashlib import sha256
import json
import os

OLD=[0,[[1,-1,1,-1,1,-1,0] for _ in range(6)]]
OPEN=[[0,0,0,0,0,0],[0,0,0,0,0,9]]
B,U=ct.c_uint8,ct.c_uint64
COLUMNS=('unary_tests','pair_tests','elimination_entries','hypothetical_paths','menu_words',
         'menu_positions','repeated_positions','states','conditional_entries','importance_trials',
         'successful_trials','bounded_dfs','synthetic_paths','edits','edge_storage_entries')


def _seal(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _native():
    lib=ct.CDLL(os.environ.get('CAROUSEL_RIVAL_LIB','work/.cache/carousel/rival.so'))
    a,u,d=ct.POINTER(B),ct.POINTER(U),ct.POINTER(ct.c_double)
    lib.suggest.argtypes=[ct.c_int,a,a,a,u,d]
    lib.infer.argtypes=[ct.c_int,a,a,ct.c_int,ct.POINTER(ct.c_int),u,d]
    return lib


def _validate(x,y):
    if len(x)!=len(y) or x[:2]!=OPEN:
        raise ValueError('opening')
    for w,obs in zip(x,y,strict=True):
        if (len(w)!=6 or any(type(j) is not int for j in w) or w[5] not in range(13)
            or any(j not in range(8) for j in w[:5]) or type(obs) is not int or obs not in range(7)):
            raise ValueError('order shape')
    d=(y[0]-2)%7
    if y[1]!=(d+1)%7:
        raise ValueError('second opening')
    return d


def _raw(spec,w):
    mode,cols=spec
    current=list(range(0,12,2))
    wait=[False]*6
    for c in w[:5]:
        q=[(p+(cols[i][c-1] if c and not wait[i] else 0))%13 for i,p in enumerate(current)]
        clash=[q.count(p)>1 for p in q]
        if mode==1:
            q=[p if blocked else a for p,blocked,a in zip(current,clash,q)]
        if mode==2:
            wait=[b and not h for b,h in zip(clash,wait)]
        current=q
    return sum((p-w[5])%13<4 for p in current)


def _data(x,y,d):
    return len(x),(B*(6*len(x)))(*sum(x,[])),(B*len(y))(*[(v-d)%7 for v in y])


def buyer(ask):
    api=_native()
    x,y,events=[],[],[]
    totals=Counter()
    while len(x)<32:
        n=len(x)
        if n<2:
            q=OPEN[n][:]
            record=dict(opening=True)
        else:
            shift=_validate(x,y)
            word=(B*6)()
            bill=(U*32)()
            masses=(ct.c_double*3)()
            status=api.suggest(*_data(x,y,shift),word,bill,masses)
            if status:
                raise RuntimeError('adaptive posterior')
            q=word[:]
            cost=dict(zip(COLUMNS,bill))
            totals.update(cost)
            record=dict(opening=False,work=cost,masses=masses[:],
                        forecast=bill[16:23],offset=shift)
        events.append(dict(record,n=n,before=_seal([x,y,q])))
        response=ask(q[:])
        x.append(q)
        y.append(response)
    _validate(x,y)
    totals.update(orders=32,moves=256)
    return dict(x=x,y=y,events=events,work=dict(totals))


def _calibration(model,x,y):
    hits=[0]*7
    for q,ans in zip(x,y,strict=True):
        hits[(ans-_raw(model,q))%7]+=1
    return hits.index(max(hits)),max(hits)


def _unpack(fields):
    return [fields[0],[fields[i::6] for i in range(1,7)]]


def solve(x,y):
    if len(x) not in (16,32):
        raise ValueError('deadline')
    d=_validate(x,y)
    receipt=dict(offset=d,orders=len(x))
    if d in (0,1):
        h,c=_calibration(OLD,x,y)
        receipt['literal_checks']=len(x)
        if h==d and c==len(x):
            spec=[0,[a[:] for a in OLD[1]]]
            receipt.update(literal=True,medoid=spec,hits=c,medoid_hits=c,shift=d)
            return spec,receipt
    if any(len(set(q[:5])-{0})>2 for q in x):
        receipt.update(fallback='more than two nonzero commands in an order')
        return None,receipt
    raw=(ct.c_int*86)()
    counts=(U*32)()
    mass=(ct.c_double*3)()
    ret=_native().infer(*_data(x,y,d),d,raw,counts,mass)
    receipt.update(dict(zip(COLUMNS,counts)))
    receipt.update(literal=False,masses=mass[:],eliminated=counts[16:19])
    if ret==2:
        receipt['fallback']='no compatible sampled assignment'
        return None,receipt
    if ret:
        raise RuntimeError('conditioned search')
    baseline,chosen=_unpack(raw[:43]),_unpack(raw[43:])
    a,b=_calibration(baseline,x,y)
    c,e=_calibration(chosen,x,y)
    if a!=d or c!=d or b!=len(x):
        raise ValueError('inconsistent solver result')
    receipt.update(medoid=baseline,hits=e,medoid_hits=b,shift=c,calibration_checks=2*len(x),
                   internal_head_fits=(counts[13]+6 if counts[19]<768*1024 else 0),
                   medoid_score=counts[19],projected_score=counts[20],
                   check_medoid=counts[21],check_edit=counts[22])
    return chosen,receipt
