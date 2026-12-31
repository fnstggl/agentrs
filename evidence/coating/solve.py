"""Infer a common stamp using only public integer observations."""
from collections import Counter
import ctypes as ct
from itertools import product
from pathlib import Path
from random import Random
import numpy as np
from lab.graph import check
from work.route import digest,canonical

BASE = ('Keep',[])
SKIP = ('Offset',[])
FIXED = list(range(17))
DIRECTIONS = [v for v in range(1,64) if v<=8*((-(v//8))%8)+(-v)%8]


def library(path):
    f = ct.CDLL(str(Path(path).resolve())).moves
    p = np.ctypeslib.ndpointer(np.int32,flags=('C_CONTIGUOUS','ALIGNED'))
    i = ct.c_int32
    f.argtypes = [i,p,p,i,i,i,ct.c_uint32,p]
    f.restype = i
    return f


def compiled(words):
    x = np.zeros((len(words),7),np.int32)
    for i,w in enumerate(words):
        check(1<=len(w)<=6 and all(type(t) is int and 0<=t<64 for t in w))
        x[i,:len(w)+1] = [len(w)]+w
    return x


def sizes(words,k):
    if k=='Keep':
        return [17*len(w) for w in words]
    check(k=='Offset')
    return [17*(1+sum(v!=u for v,u in zip(w,w[1:]))) for w in words]


def profiles(x,y):
    check(x[:3]==[[0],[0,0],[0,0,0]] and len(x)==len(y))
    sign = 1 if y[0]>0 else -1
    check(all(sign*v>0 for v in y))
    h = [abs(v) for v in y]
    out = []
    plain = {k:sizes(x,k) for k in ('Keep','Offset')}
    for a in range(9,24):
        b = h[0]-(17*a+4)//8
        if not 1<=b<=12:
            continue
        # For given gains the rounded measurement is strictly increasing.
        inv = {b+(a*m+4)//8:m for m in range(17,103)}
        if any(v not in inv for v in h):
            continue
        target = [inv[v] for v in h]
        for k in plain:
            if target==plain[k]:
                out.append((k,a,b,target))
        if target[:3] not in ([17,17,17],[17,34,34]):
            continue
        k,level = ('Single',1) if target[1]==17 else ('Double',2)
        valid = True
        for w,m in zip(x,target):
            t = sum(min(level,n) for n in Counter(w).values())
            if not 17*min(level,len(w))<=m<=min(64*level,17*t):
                valid = False
                break
        if valid:
            out.append((k,a,b,target))
    check(len(out)>0)
    return out


def translated(tile):
    mask = 0
    for p in tile:
        mask |= 1<<p
    field = []
    for dr in range(8):
        for dc in range(8):
            new = 0
            for r in range(8):
                line = (mask>>(8*r))&255
                new |= (((line<<dc)|(line>>(8-dc)))&255)<<(8*((r+dr)%8))
            field.append(new)
    return field


def execute(model,x):
    k,tile = model
    if not tile:
        return sizes(x,k)
    bank = translated(tile)
    totals = []
    for w in x:
        first = second = 0
        for a in w:
            v = bank[a]
            second |= first&v
            first |= v
        totals.append(first.bit_count()+(second.bit_count() if k=='Double' else 0))
    return totals


def search(fn,x,y,seed,buy=False):
    rows = compiled(x)
    options = profiles(x,y)
    runs,steps = (8,512) if buy else (64,2048)
    logs = []
    pool = []
    for k,a,b,target in options:
        if k in ('Keep','Offset'):
            pool.append([0,'cheap',(k,[]),a,b])
            continue
        for name,r,s in [('swap',runs,steps)]+([] if buy else [('draw',128,1)]):
            results = np.empty((r,18),np.int32)
            accepted = fn(len(x),rows,np.asarray(target,np.int32),int(k=='Double'),r,s,
                          seed+int(name=='draw')*181,results)
            check(0<=accepted<=r*(s-1))
            logs.append([k,a,b,name,r*s,accepted])
            for loss,*tile in results.tolist():
                pool.append([loss,name,(k,tile),a,b])
        if not buy:
            err = sum((v-u)**2 for v,u in zip(execute((k,FIXED),x),target))
            pool.append([err,'fixed',(k,FIXED),a,b])
    order = sorted(pool,key=lambda z:(z[0],z[1]!='cheap'))
    record = dict(logs=logs,profiles=[[k,a,b] for k,a,b,_ in options],min=order[0][0],
                  matched=sum(p[0]==0 for p in pool),commit=digest(canonical(pool)))
    if buy:
        short = order[:min(12,max(2,sum(t[0]<=order[0][0]+8 for t in order)))]
        record.update(short=short)
        return short,record
    def best(kind):
        return next((q for q in order if q[1]==kind),order[0])
    chosen = dict(base=BASE,skip=SKIP,library=best('fixed')[2],
                  single=next((q[2] for q in pool if q[1]=='draw'),order[0][2]),
                  random=best('draw')[2],anneal=best('swap')[2],pooled=order[0][2])
    record['winner'] = order[0]
    for loss,method,m,a,b in order[:6]:
        t = next(t for k,i,j,t in options if i==a and j==b and k==m[0])
        check(loss==sum((i-j)**2 for i,j in zip(t,execute(m,x))))
    return chosen,record


def line(r):
    return [0]+[r.randrange(64) for _ in range(r.randint(2,5))]


def acquire(fn,ask,policy,key):
    check(type(key) is int and policy in ("active","uniform","pair"))
    r = Random(183000+key)
    x = [[0],[0,0],[0,0,0]]
    y = [ask(w) for w in x]
    logs = []
    while len(x)<32:
        if policy=='pair':
            t = DIRECTIONS[len(x)-3]
            batch = [[0,t] if y[1]==y[0] else [0,t,t]]
        elif policy=='active' and len(x)>=8:
            short,log = search(fn,x,y,241000+key*37+len(x),True)
            options = [line(r) for _ in range(128)]
            pred = np.array([[b+(a*m+4)//8 for m in execute(model,options)]
                             for _,_,model,a,b in short],int)*int(np.sign(y[0]))
            dispersion = len(short)*(pred**2).sum(axis=0)-pred.sum(axis=0)**2
            sel = np.argsort(-dispersion,kind='stable')[:4]
            batch = [options[i] for i in sel]
            log.update(menu=digest(canonical(options)),selection=sel.tolist(),
                       forecast=digest(canonical(pred.tolist())),values=pred[:,sel].tolist())
            logs.append(log)
        else:
            check(policy in ('active','uniform'))
            batch = [line(r)]
        x += batch
        y.extend(ask(w) for w in batch)
    return x,y,logs
