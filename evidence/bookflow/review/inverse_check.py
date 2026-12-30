"""Reconstruct the development inverse independently of the host and buyer."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
from math import perm
from random import Random
import json
import numpy as np


SLOTS = {'status': (4,3),'balance': (5,4)}
BUYERS = ('passive','fixed','feedback')
TOTAL = 8+sum(perm(8,p)*perm(7,q) for p,q in SLOTS.values())


def check(ok,why):
    if not ok:
        raise ValueError(why)


def sha(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def allocations(h):
    rnd = Random(9855930+h)
    key = rnd.sample(range(8),5)
    bits = rnd.sample(range(1,8),4)
    for tag,(nk,nf) in SLOTS.items():
        for side in (0,1):
            order = key[:nk]
            if side:
                order[1],order[3] = order[3],order[1]
            yield side,(tag,*order,*bits[:nf])
    for rule in [('keep',),('invert',),('wire',bits[2])]:
        yield 0,rule


def tapes(h,phase,n,t=12,j=0):
    rng = Random(f'ledger-dev-v1/{h}/{phase}/{j}')
    group = []
    for i in range(n):
        rows = []
        for z in range(t):
            v = [rng.randrange(maximum) for maximum in [4]*8+[2]*8]
            if phase=='commission':
                v[:8] = v[:1]*8
                if i==0 and z<2:
                    v[8:] = [z]*8
            elif phase=='spread':
                if not z%4:
                    block = list(zip(*(rng.sample(range(4),4) for _ in range(8))))
                v[:8] = block[z%4]
            rows.append(v)
        group.append(rows)
    return group


def public(h):
    return dict(commission=tapes(h,'commission',8),spread=tapes(h,'spread',8),
                offered=[tapes(h,'offer',16,j=j) for j in range(8)],late=tapes(h,'late',16))


def scan(rule,tape):
    """Literal history lookup. No active map, persistent accumulator or SQL."""
    tag = rule[0]
    if tag=='wire':
        return [x[8+rule[1]] for x in tape]
    if tag in ('keep','invert'):
        return [x[8]^int(tag=='invert') for x in tape]
    nk,nf = SLOTS[tag]
    q,p,a,b,*c = rule[1:1+nk]
    f,g,w,*u = [8+k for k in rule[-nf:]]
    out = []
    for j,now in enumerate(tape):
        target = now[q]
        for old in reversed(tape[:j]):
            if old[f] and old[p]==target:
                target = old[a]
                break
        amount = 0
        for old in reversed(tape[:j]):
            if tag=='status':
                if old[g] and old[b]==target:
                    amount = old[w]
                    break
            else:
                if old[b]==target:
                    amount += old[w]-old[u[0]]
                if old[g] and old[c[0]]==target:
                    break
        out.append(now[8]^int(amount>0))
    return out


def previous(x):
    return np.concatenate((np.zeros_like(x[...,:1]),x[...,:-1]),axis=-1)


def lookup(x,roles):
    q,p,a,f = roles.T
    source = x[q]
    targets = np.empty_like(source)
    num = np.arange(1,x.shape[-1]+1)
    for k in range(4):
        writes = (x[p]==k)&(x[8+f]==1)
        last = previous(np.maximum.accumulate(writes*num,axis=-1))
        alias = np.take_along_axis(x[a],last-1,axis=2)
        np.copyto(targets,np.where(last,alias,k),where=source==k,casting='unsafe')
    return targets


def history(x,roles):
    """Per-key results from shifted timestamps and differences of prefix sums."""
    n = x.shape[-1]
    num = np.arange(1,n+1)
    out = []
    if roles.shape[1]==3:
        b,g,w = roles.T
        for k in range(4):
            writes = (x[b]==k)&(x[8+g]==1)
            last = previous(np.maximum.accumulate(writes*num,axis=-1))
            report = np.take_along_axis(x[8+w],last-1,axis=2)
            out.append((last>0)&(report==1))
    else:
        b,c,g,w,u = roles.T
        for k in range(4):
            writes = (x[c]==k)&(x[8+g]==1)
            last = previous(np.maximum.accumulate(writes*num,axis=-1))
            delta = (x[b]==k)*(x[8+w]-x[8+u])
            before = previous(np.cumsum(delta,axis=-1))
            removed = np.take_along_axis(before,np.maximum(last-1,0),axis=2)
            out.append(before>removed)
    return np.stack(out,axis=1)


def partition(roles):
    keys,index = np.unique(roles,axis=0,return_inverse=True)
    return keys,index.reshape(-1)


def forecast(rules,ts,flip):
    if len(rules)<16:
        return np.array([[scan(rule,t) for t in ts] for rule in rules],dtype='<i2')^flip
    x = np.asarray(ts,dtype=np.int16).transpose(2,0,1)
    t,z = x.shape[1:]
    data = np.empty((len(rules),t,z),dtype='<i2')
    for tag in ('keep','wire',*SLOTS):
        ids = [i for i,rule in enumerate(rules) if rule[0]==tag]
        if not ids:
            continue
        if tag=='keep':
            data[ids] = x[8]
        elif tag=='wire':
            data[ids] = x[[8+rules[i][1] for i in ids]]
        else:
            params = np.asarray([rules[i][1:] for i in ids],np.int16)
            key = SLOTS[tag][0]
            links,lp = partition(params[:,[0,1,2,key]])
            effects,ep = partition(np.concatenate((params[:,3:key],params[:,key+1:]),axis=1))
            address,values = lookup(x,links),history(x,effects)
            forecast_bits = values[ep[:,None,None],address[lp],np.arange(t)[:,None],np.arange(z)]
            data[ids] = x[8]^forecast_bits
    return data^flip


@lru_cache(None)
def templates():
    base = [('keep',)]+[('wire',i) for i in range(1,8)]
    for tag,(nk,nf) in SLOTS.items():
        base.extend((tag,*range(nk),*f) for f in permutations(range(1,8),nf))
    return base


def initialize(paid):
    records = paid[:8]
    ts,ys = zip(*records)
    check(len(ts)==8 and all(len(set(row[:8]))==1 for t in ts for row in t),'initial keys')
    check(ts[0][0][8:]==[0]*8 and ts[0][1][8:]==[1]*8 and ys[0][0]!=ys[0][1],'orientation')
    flip = ys[0][0]
    # Every structural law is zero initially. On the shared-key tapes
    # a link always writes its own address, so only flag bindings matter.
    active = [rule for rule,pred in zip(templates(),forecast(templates(),ts,flip))
              if np.array_equal(pred,ys)]
    expanded = []
    for rule in active:
        if rule[0] in SLOTS:
            nk,nf = SLOTS[rule[0]]
            expanded.extend((rule[0],*q,*rule[-nf:]) for q in permutations(range(8),nk))
        else:
            expanded.append(rule)
    costs = Counter(initial=len(templates()),survived=len(active),opened=len(expanded),
                    represented=TOTAL,rows=len(templates())*8*12)
    check(expanded,'commission support')
    return expanded,flip,costs


def keep(rules,forecasted,answer):
    indices = np.flatnonzero((forecasted==answer).all(1))
    check(len(indices)>0,'empty support')
    return [rules[j] for j in indices]


def buy(rules,flip,paid,menu,work):
    n = len(rules)
    choices = menu if n>1 else menu[:1]
    outputs = forecast(rules,choices,flip)
    work['rows'] += n*12*len(choices)
    scores = []
    if n>1:
        for column in outputs.transpose(1,0,2):
            counts = Counter(map(bytes,np.packbits(column,axis=1)))
            scores.append(n*n-sum(m*m for m in counts.values()))
    work['choices'] += len(scores)
    j = scores.index(max(scores)) if scores else 0
    y = outputs[:,j]
    event = dict(n=n,index=j,scores=scores,prefix=sha(paid),tape=sha(choices[j]),first=y[0].tolist(),
                 predictions=sha256(y.astype('<i2').tobytes()).hexdigest())
    event['commitment'] = sha(event)
    return event,y


def choose(rules,flip,design,work):
    index = 0
    if len(rules)>1:
        votes = forecast(rules,design,flip)[:,:,-1]
        work['rows'] += len(rules)*32*24
        # Minimize distance to all support members on the public design.
        majority = votes.sum(0)
        errors = ((1-votes)*majority+votes*(len(rules)-majority)).sum(1)
        index = int(errors.argmin())
    counts = Counter(q[0] for q in rules)
    return dict(selected=index,best=list(rules[index]),first=list(rules[0]),count=len(rules),
                slates={k:counts[k] for k in ('keep','wire',*SLOTS)},space=sha(rules),work=dict(work))


def trim(record,clock='cpu'):
    check(0<=record[clock]<1e9,'timing')
    return {k:v for k,v in record.items() if k!=clock}


def inverse(log,inputs,design,buyer):
    rows = log['paid']
    check(len(rows)==32 and len({sha(t) for t,y in rows})==32,'paid count')
    check([t for t,y in rows[:8]]==inputs['commission'] and
          [t for t,y in rows[16:]]==inputs['late'],'fixed requests')
    bank,flip,cost = initialize(rows)
    initial = bank
    cold = cost.copy()
    counts = [len(bank)]
    check(len(log['events'])==8,'acquisitions')
    for j in range(8):
        offers = inputs['offered'][j]
        options = {'feedback':offers,'passive':offers[:1],'fixed':[inputs['spread'][j]]}[buyer]
        event,yp = buy(bank,flip,rows[:8+j],options,cost)
        check(event==log['events'][j],'choice or forecast')
        t,y = rows[j+8]
        check(t==options[event['index']],'paid question')
        cost['rows'] += 12*len(bank)
        bank = keep(bank,yp,y)
        counts.append(len(bank))
    check(counts==log['counts'],'elimination')
    selections = {}
    for cap in (16,32):
        if cap==32:
            for t,y in rows[16:]:
                cost['rows'] += len(bank)*12
                bank = keep(bank,forecast(bank,[t],flip)[:,0],y)
        key = str(cap)
        detail = choose(bank,flip,design,cost)
        check(detail==trim(log['selection'][key]),'selection')
        fresh = initial
        work = cold.copy()
        for t,y in rows[8:cap]:
            work['rows'] += len(fresh)*12
            fresh = keep(fresh,forecast(fresh,[t],flip)[:,0],y)
        check(fresh==bank,'restart')
        replay = choose(fresh,flip,design,work)
        logged = trim(log['cold'+key])
        check({k:v for k,v in logged.items() if k!='covers'}==replay,'cold selection')
        selections[key] = bank
    return selections
