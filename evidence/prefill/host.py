"""Submission log with shared default values. The meter reveals only a final score."""
from random import Random
from infix.host import binary,word,OPENINGS,require

KINDS = ('keep','invert','route','last','total')
NEUTRAL = (6,0,0,6,0,0,0)


def draw(rng):
    while True:
        writes = [rng.randrange(7) for _ in range(21)]
        if len(set(writes))==7:
            break
    reads = rng.sample(list(range(7))*3,21)
    return writes,reads,bool(rng.randrange(2)),rng.randrange(1,7)


def reference(g,k):
    require(type(g) is int and g>=0 and k in KINDS)
    w,r,flag,shift = draw(Random(16396350+g))
    if k in KINDS[:3]:
        return ['flat',shift if k=='route' else 0,[],[]],flag if k=='route' else k=='invert'
    return [k,0,w,r],flag


def output(spec,tokens):
    mode,shift,writes,reads = spec
    require(type(tokens) is list and 1<=len(tokens)<=13 and 0<=tokens[0]<7)
    require(all(type(t) is int and 0<=t<175 for t in tokens))
    submissions = [[] for _ in range(7)]
    score = tokens[0]
    for t in tokens[1:]:
        if t<7:
            score = t
            continue
        if t<154:
            k,value = divmod(t-7,7)
            if mode!='flat':
                submissions[writes[k]].append(value)
        else:
            k = t-154
            history = [] if mode=='flat' else submissions[reads[k]]
            value = 0 if not history else (history[-1] if mode=='last' else min(6,sum(history)))
        score = binary((k+shift)%7,score,value)
    return score


def device(model,reverse):
    count = 0
    def ask(tokens):
        nonlocal count
        require(type(tokens) is list and 1<=len(tokens)<=6 and count<32)
        require(count>=2 or tokens==OPENINGS[count])
        v = output(model,tokens)
        count += 1
        return 6-v if reverse else v
    return ask


def port(g,k):
    return device(*reference(g,k))


def answers(g,k,x):
    model,flag = reference(g,k)
    values = [output(model,w) for w in x]
    return [6-v for v in values] if flag else values


def goals(g):
    r = Random(16496350+g)
    data = []
    for n in (5,7,9,10):
        for _ in range(32):
            w = word(r.randrange(7),*((r.randrange(21),r.randrange(7)) for _ in range(n)))
            key = r.randrange(21)
            data.append(w+[NEUTRAL[key%7],154+key])
    return data
