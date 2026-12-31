"""Independent form arithmetic, D01 replay and physical purchase counts."""
from collections import Counter
from functools import lru_cache
import hashlib
import json
from random import Random

import numpy as np

NAMES = ('keep', 'invert', 'route', 'last', 'total')
START = [[1], [1,12]]
INSTALLED = ['flat',0,[],[]]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def wire(v):
    return json.dumps(v, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()


def sha(v):
    return hashlib.sha256(v if type(v) is bytes else wire(v)).hexdigest()


def source(g):
    r = Random(16396350+g)
    write = []
    while set(write) != set(range(7)):
        write = [r.randrange(7) for _ in range(21)]
    read = r.sample([i%7 for i in range(21)],21)
    sign = r.randrange(2) == 1
    shift = r.randrange(1,7)
    return {'keep': (INSTALLED,False), 'invert': (INSTALLED,True),
            'route': (['flat',shift,[],[]],sign),
            'last': (['last',0,write,read],sign), 'total': (['total',0,write,read],sign)}


def diagnostic(key):
    return 6 if key%7 in (0,3) else 0


def fresh(g):
    r, words = Random(16496350+g), []
    for i in range(128):
        w = [r.randrange(7)]
        for _ in range((5,7,9,10)[i//32]):
            w.append(7+r.randrange(21)*7+r.randrange(7))
        key = r.randrange(21)
        words.append(w + [diagnostic(key),154+key])
    return words


def legal(w, limit=13):
    check(type(w) is list and 1 <= len(w) <= limit
          and all(type(t) is int and 0 <= t < 175 for t in w) and w[0] <= 6, 'tokens')


def billing(xs):
    for x in xs:
        legal(x)
    tokens = sum(map(len,xs))
    changes = sum(t<7 for w in xs for t in w[1:])
    defaults = sum(t>=154 for w in xs for t in w)
    explicit = sum(7<=t<154 for w in xs for t in w)
    check(tokens==len(xs)+changes+defaults+explicit, 'token accounting')
    return Counter(resets=len(xs), replies=len(xs), tokens=tokens,
                   ratings=len(xs)+changes+explicit, key_choices=defaults+explicit,
                   line_breaks=changes, explicit=explicit, defaults=defaults,
                   legacy_buttons=tokens-len(xs))


def tape(xs,ys):
    check(2<=len(xs)==len(ys)<=32 and xs[:2]==START, 'purchase framing')
    check(all(type(v) is int and 0<=v<=6 for v in ys), 'reply')
    for w in xs:
        legal(w,6)
    cost = billing(xs)
    keys = [sha([xs[:i],ys[:i],w]) for i,w in enumerate(xs)]
    return dict(x=xs,y=ys,keys=keys,buttons=cost['legacy_buttons'],
                resets=len(xs),replies=len(xs),tokens=cost['tokens'])


def arithmetic(f, a, b):
    return (min(a,b), max(a,b), min(a+b,6), max(0,a-b), abs(a-b),
            (a+b)//2, 6-abs(a-b))[f]


def layout(spec):
    mode,s,w,r = spec
    check(type(s) is int and 0<=s<=6, 'shift')
    if mode=='flat':
        check(w==r==[], 'flat lists')
        return [()] * 21
    check(mode in ('last','total') and s==0 and len(w)==len(r)==21
          and all(type(t) is int for t in w+r)
          and set(w)==set(range(7)) and Counter(r)==Counter(list(range(7))*3), 'layout')
    # Store the observable incidence relation only. Slot names are discarded.
    return [tuple(j for j,z in enumerate(r) if z==v) for v in w]


def simulate(spec, words):
    mode,shift,_,_ = spec
    target = layout(spec)
    traces = []
    for word in words:
        legal(word)
        defaults = [0]*21
        trace = []
        for t in word:
            if t<7:
                trace.append(t)
                continue
            if t>=154:
                key = t-154
                arg = defaults[key]
            else:
                key,arg = divmod(t-7,7)
                for j in target[key]:
                    defaults[j] = arg if mode=='last' else min(6,defaults[j]+arg)
            trace.append(arithmetic((key+shift)%7,trace[-1],arg))
        traces.append(trace)
    return traces


def final(traces, reverse=False):
    return [6-t[-1] if reverse else t[-1] for t in traces]


def orient(values, actual):
    check(len(values)==len(actual), 'reply lengths')
    costs = [sum(abs(a-b) for a,b in zip(values,actual)),
             sum(abs(6-a-b) for a,b in zip(values,actual))]
    return costs[1]<costs[0],costs


def i32(v):
    return type(v) is int and -(1<<31)<=v<1<<31


def valid_index(i, n):
    return i32(i) and 0<=i<n


def program(raw):
    """Check the emitted D01 subset, including argument types and table costs."""
    code = json.loads(raw)
    check(wire(code)==raw and len(raw)<=1_000_000
          and set(code)=={'initial','nodes','out'}, 'framing')
    cells,nodes = code['initial'],code['nodes']
    check(0<len(nodes)<=256 and len(cells)<=32 and all(map(i32,cells)), 'program size')
    kinds, stores, weight = [],set(),len(nodes)
    schema = {'input':'','read':'c','write':'ci','constant':'n','select':'bii',
              'combine':'ii','compare':'ii','gather':'it','affine':'inn'}
    for op,*args in nodes:
        check(op in schema and len(schema[op])==len(args), 'node')
        for t,j in zip(schema[op],args):
            if t in 'ib':
                check(valid_index(j,len(kinds)) and kinds[j]==t, 'reference')
            elif t=='c':
                check(valid_index(j,len(cells)), 'state')
            elif t=='n':
                check(i32(j), 'literal')
            else:
                check(type(j) is list and 1<=len(j)<=16384 and all(map(i32,j)), 'table')
                weight += len(j)
        if op=='write':
            check(args[0] not in stores, 'duplicate write')
            stores.add(args[0])
        kinds.append({'compare':'b','write':None}.get(op,'i'))
    check(weight<=65536 and valid_index(code['out'],len(nodes))
          and kinds[code['out']]=='i', 'output or charge')
    return code,weight


@lru_cache(256)
def compiled(serial):
    # Only the compiler is shared. Execution below interprets the serialized graph.
    from lab.prefill import build
    raw = build(json.loads(serial)).dump().encode()
    code, weight = program(raw)
    info = dict(graph=sha(raw),size=len(raw),nodes=len(code['nodes']),cells=len(code['initial']))
    return code,info,weight


def execute(code, words):
    """Vectorized over independent forms with simultaneous writes at each token."""
    n = len(words)
    check(n>0, 'batch size')
    width = max(map(len,words))
    check(width<=13, 'length')
    batch = np.zeros((width,n),dtype='i8')
    for i,w in enumerate(words):
        legal(w)
        batch[:len(w),i] = w
    # Padding uses only line breaks. Any padded suffix outputs are discarded.
    state = [np.full(n,c,dtype='i8') for c in code['initial']]
    tables = {i:np.asarray(node[2],dtype='i8') for i,node in enumerate(code['nodes'])
              if node[0]=='gather'}
    values = []
    for x in batch:
        v, after = [],state.copy()
        for i,(op,*args) in enumerate(code['nodes']):
            if op=='input':
                t = x
            elif op=='constant':
                t = np.int64(args[0])
            elif op=='write':
                after[args[0]] = v[args[1]]
                t = None
            elif op=='read':
                t = state[args[0]]
            elif op=='compare':
                t = v[args[0]]==v[args[1]]
            elif op=='select':
                t = np.where(v[args[0]],v[args[1]],v[args[2]])
            elif op=='gather':
                j = v[args[0]]
                check(np.min(j)>=0 and np.max(j)<len(tables[i]), 'address')
                t = tables[i][j]
            elif op in ('combine','affine'):
                t = (v[args[0]]+v[args[1]] if op=='combine' else v[args[0]]*args[1]+args[2])
                check(np.min(t)>=-(1<<31) and np.max(t)<1<<31, 'overflow')
            else:
                raise ValueError('unsupported operation')
            v.append(t)
        values.append(np.broadcast_to(v[code['out']],(n,)))
        state = after
    return [row[:len(w)].tolist() for row,w in zip(np.stack(values,axis=1),words)]


def replay(spec,words):
    traces = simulate(spec,words)
    code,info,weight = compiled(wire(spec))
    check(execute(code,words)==traces,'D01 trace mismatch')
    return traces,info,weight
