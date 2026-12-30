"""Development D09 path. Accept only public words, replies, a goal and an immutable prior.
There is no import of a source, task identifier, rubric or teacher here.
"""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from random import Random
import json

import numpy as np
from .scoped import (OPS, check, compile_vm, context, enumerate_syntax, join, make_word,
                     mask, size)

SLOTS = 8
PRICE = .0002 * 12
GOAL = (1.,)*64
BITS = np.asarray([[x >> j & 1 for j in range(6)] for x in range(64)], dtype=np.float32)


def classes(stream):
    return list(dict.fromkeys(stream))


@lru_cache(None)
class grammar:
    """A shared syntax index, not fitted weights. Enumerate binary operations
    and both subtrees. Semantic equality uses all 64 reachable valuations.
    The all-zero valuation anchors global polarity.
    """
    def __init__(self):
        lookup = dict(enumerate_syntax(1))
        levels = [None, list(lookup)]
        self.proposed = self.duplicate = 0
        for degree in range(2,5):
            fresh = []
            for k in range(1,degree//2+1):
                for x in levels[k]:
                    for y in levels[degree-k]:
                        if 2*k == degree and x >= y:
                            continue
                        for op in OPS:
                            self.proposed += 1
                            m = join(op,x,y)
                            if not m or m in lookup:
                                self.duplicate += 1
                                continue
                            lookup[m] = (op,lookup[x],lookup[y])
                            fresh.append(m)
            levels.append(fresh)
        self.trees = lookup
        self.masks = np.array(list(lookup), dtype=np.uint64)
        self.indices = {m:i for i,m in enumerate(lookup)}
        self.pred = ((self.masks[:,None] >> np.arange(64,dtype=np.uint64)) & 1).astype(np.uint8)
        self.cost = np.array([size(t) for t in lookup.values()], dtype=np.int8)
        self.ro = np.array([m in enumerate_syntax() for m in lookup])
        for array in (self.masks,self.pred,self.cost,self.ro):
            array.flags.writeable = False

    def tree(self,i):
        return self.trees[int(self.masks[i])]


def constraints(rows):
    known = ones = 0
    flip = rows[0][1]
    for x,y in rows:
        check(type(x) is int and 0 <= x < 64 and y in (0,1))
        known |= 1 << x
        ones |= (y ^ flip) << x
    return known, ones


def pooled(rows, mode='full'):
    g = grammar()
    known, ones = constraints(rows)
    delta = (g.masks & np.uint64(known)) ^ np.uint64(ones)
    allowed = g.ro if mode == 'once' else (g.cost <= 2 if mode == 'library' else True)
    support = np.flatnonzero((delta == 0) & allowed)
    if len(support):
        return support, 0
    errors = np.bitwise_count(delta)
    low = int(np.min(errors,where=allowed,initial=65))
    return np.flatnonzero((errors == low) & allowed), low


@dataclass
class State:
    history: list
    active: np.ndarray
    reserve: list
    work: dict
    flip: int
    goal: tuple
    price: float


def start(examples, goal=GOAL, price=PRICE):
    check(len(examples)==8 and len(goal)==64 and all(w>=0 for w in goal) and sum(goal)>0)
    rows = [(context(w),y) for w,y in examples]
    check(rows[0][0]==0 and len({x for x,_ in rows})==8)
    pool, e = pooled(rows)
    return State(rows,pool,[],dict(tested=len(grammar().trees),rejected=len(grammar().trees)-len(pool),
                 forecast=0, reopen=0, violations=e),rows[0][1],goal,price)


def advance(state, x, y, slots, permanent=False):
    g = grammar()
    check(x not in {a for a,_ in state.history} and y in (0,1))
    state.history.append((x,int(y)))
    pool = np.asarray(slots,dtype=int) if permanent else state.active
    updated = pool[g.pred[pool,x] == (y^state.flip)]
    state.work['tested'] += len(pool)
    state.work['rejected'] += len(pool)-len(updated)
    state.reserve = [int(i) for i in slots if g.pred[i,x]==(y^state.flip)]
    if not len(updated):
        if permanent:
            updated = pool
            state.work['violations'] += 1
        else:
            updated, errors = pooled(state.history)
            state.work['tested'] += len(g.trees)
            state.work['rejected'] += len(g.trees)-len(updated)
            state.work['violations'] += errors
    if not state.reserve:
        state.work['reopen'] += 1
    state.active = updated


def candidates(s):
    # Keep previous survivors as challengers alongside synthesis from scratch.
    p = s.active
    spread = p[np.linspace(0,len(p)-1,12,dtype=int)].tolist()
    return classes(p[:4].tolist()+s.reserve+spread)


def describe(s, pool=None):
    """Features before purchase. Vote, plausible future risk and legal prices."""
    g = grammar()
    pool = candidates(s) if pool is None else pool
    prob = g.pred[s.active].mean(0)
    weight = np.asarray(s.goal)/sum(s.goal)
    means = g.pred[pool].astype(float)
    risks = (means*(1-prob)+(1-means)*prob) @ weight
    top = means[0]
    div = means.mean(0)
    # Estimated pointwise risk after learning one bit. Block sizes bounded
    # by the grammar, without looking at any future response.
    all_pred = g.pred[s.active].astype(np.float32)
    both = (all_pred.T @ all_pred)/len(all_pred)
    after = np.minimum(both,prob[:,None]-both) + np.minimum(prob[None,:]-both,
                         1-prob[:,None]-prob[None,:]+both)
    gain = np.minimum(prob,1-prob) @ weight - after @ weight
    n = len(s.history)
    available = np.ones(64,dtype=bool)
    available[[x for x,_ in s.history]] = False
    xs = np.asarray([x for x,_ in s.history])
    ys = np.asarray([y^s.flip for _,y in s.history])
    seq = np.column_stack((BITS[xs],ys, np.arange(n)/32, np.full(n,s.price*10)))
    features = np.column_stack((BITS, prob, np.minimum(prob,1-prob), top, div,
                    np.minimum(div,1-div), gain*10, weight*64, np.full(64,s.price*10)))
    stats = np.column_stack((means, g.cost[pool]/4, risks, means@weight,
                             np.arange(len(pool))/len(pool)))
    return pool,available,seq.astype('f'),features.astype('f'),stats.astype('f')


def rank(s, policy, net):
    ids, allowed, seq, features, stats = describe(s)
    prob = features[:,6]
    gain = features[:,11]
    surprise = features[:,7]
    n = len(s.history)
    if policy == 'information':
        logits = surprise
    elif policy == 'planner':
        logits = gain/10-s.price
    elif policy == 'disagreement':
        logits = features[:,10]
    elif policy == 'coverage':
        logits = np.min(np.sum(abs(BITS[:,None]-BITS[[x for x,_ in s.history]]),axis=2),axis=1)
    elif policy == 'random':
        logits = np.random.default_rng(23000+n).random(64)
    elif policy == 'blind':
        logits = net.blind[min(23,n-8)].numpy()
    elif policy in ('live','one','cut','flat'):
        if policy == 'cut':
            features[:,6:12] = .5
        logits, scores = net.infer(seq,features,stats,policy)
        ids = [ids[i] for i in np.argsort(-scores,kind='stable')]
    else:
        raise ValueError('buyer')
    check(np.isfinite(logits).all())
    logits = np.where(allowed,logits,-1000.)
    return ids,logits,prob


def plan(s, policy, net):
    ids, logits, prob = rank(s,policy,net)
    x = int(logits.argmax())
    g = grammar()
    keep = ids[:SLOTS]
    votes = (g.pred[keep,x] ^ s.flip).tolist()
    return dict(n=len(s.history),x=x,slots=keep,voices=votes,classes=len(s.active),
                forecast=float(1-prob[x] if s.flip else prob[x]),
                logits=logits.tolist(),rejected=len(ids)-len(keep))


def snapshot(s, policy, net):
    ids, _, _ = rank(s,policy,net)
    g = grammar()
    t = g.tree(ids[0])
    raw = compile_vm(t)
    return dict(tree=t,sha=sha256(raw.encode()).hexdigest(), slots=ids[:SLOTS],
                count=len(s.active),history=[list(z) for z in s.history], work=s.work.copy(),
                active=sha256(s.active.astype('<i4').tobytes()).hexdigest(),reserve=s.reserve[:])


def run(examples, ask, emit, policy='information', net=None, swap=0, goal=GOAL, price=PRICE,
        feedback='live', permanent=False, allow_stop=False):
    """All policies commit before receiving a response. The fitter always
    receives the original paid rows, even during belief interventions.
    """
    check(feedback in ('live','withhold','invert'))
    s = start(examples,goal,price)
    data = list(examples)
    checkpoints = {}
    while True:
        n = len(data)
        if n in (8,9,10,12,16,24,32):
            checkpoints[n] = snapshot(s,policy,net)
        if n == 32:
            break
        event = plan(s,policy,net)
        x = event['x']
        if allow_stop and event['logits'][x] <= 0:
            break
        word = make_word(x,swap)
        check(context(word)==x)
        emit(json.loads(json.dumps(event)))
        reply = ask(word)
        check(type(reply) is int and reply in (0,1))
        data.append((word,reply))
        s.work['forecast'] += 64*(len(s.active)+len(event['slots']))
        if feedback == 'withhold':
            s.history.append((x,s.flip))
        else:
            advance(s,x,reply ^ int(feedback=='invert'),event['slots'],permanent)
    freeze = checkpoints[16]['tree'] if 16 in checkpoints else snapshot(s,policy,net)['tree']
    return dict(data=data, snapshots=checkpoints, freeze=freeze, units=12*len(data))
