"""Independent history, transport and D01 checks for the document mark screen."""
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
import hashlib
import json

import numpy as np
from lab.causal_mark import build,infer
from replica import fixture

RULES = ('arrival','set','clear')
FILES = ('replica/falsifier.md','replica/fixture.py','replica/screen.py','lab/causal_mark.py',
         'lab/integer_batch.py','lab/graph.py','bookflow/compile.py')


def expect(ok,what):
    if not ok:
        raise ValueError(what)


def sha(x):
    if type(x) is not bytes:
        x = json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(x).hexdigest()


def token(setbit,site,v):
    expect(setbit in (0,1) and site in range(3) and len(v)==3
           and all(c in range(4) for c in v) and v[site]>0,'clock range')
    return ((3*setbit+site)<<6)|(v[0]<<4)|(v[1]<<2)|v[2]


def closure(events):
    """Require a complete creation history, as distinct from a partial delivery."""
    identity = {(u,v[u]):i for i,(op,u,v) in enumerate(events)}
    expect(len(identity)==len(events),'reused tick')
    past = []
    for op,u,v in events:
        token(op,u,v)
        expect(all((j,n) in identity for j in range(3) for n in range(1,v[j]+1)),'missing tick')
        past.append({identity[j,n] for j in range(3) for n in range(1,v[j]+1)})
    for i,reachable in enumerate(past):
        expect(all(past[j]<reachable for j in reachable if j!=i),'noncausal')
    return past


def outputs(events,past,order):
    delivered,rows = set(),[]
    for i in order:
        delivered.add(i)
        # Set wins iff some maximal delivered event is a Set.
        maximal = delivered-set().union(*(past[j]-{j} for j in delivered))
        clears = {j for j in delivered if not events[j][0]}
        hits = delivered-clears
        rows.append((events[i][0],int(bool(maximal&hits)),int(any(clears<=past[j] for j in hits))))
    return rows


def orders():
    for masks in product(*(tuple(s for s in range(8) if s>>j&1) for j in range(3))):
        v = tuple(tuple(m>>j&1 for j in range(3)) for m in masks)
        try:
            closure([(0,j,v[j]) for j in range(3)])
        except ValueError:
            continue
        yield v


def simple(n):
    cases,by_word = Counter(),{}
    for clocks in orders():
        for ops in product(range(2),repeat=3):
            events = [(ops[j],j,clocks[j]) for j in range(3)]
            past = closure(events)
            keys = [token(*e) for e in events]
            for picks in product(range(3),repeat=n):
                word = tuple(keys[j] for j in picks)
                rows = outputs(events,past,picks)
                expect(by_word.setdefault(word,rows)==rows,'omitted event dependence')
                cases[word] += 1
    # Preserve the recorded order for the digests, after checking the full multiset.
    inputs = list(fixture.simple(n))
    expect(Counter(inputs)==cases,'small histories')
    return inputs,np.array([by_word[w] for w in inputs],dtype='u1')


def stress():
    rng = Random(18096350)
    inputs,traces = [],[]
    for _ in range(256):
        sources = rng.sample(range(9),9)
        current = [[0,0,0] for _ in range(3)]
        events = []
        for k in sources:
            u = k%3
            v = current[u].copy()
            for _,_,other in events:
                if rng.randrange(3)==0:
                    v = list(map(max,v,other))
            v[u] += 1
            current[u] = v
            events.append((rng.randrange(2),u,tuple(v)))
        past = closure(events)
        picks = rng.choices(range(9),k=16)
        inputs.append([token(*events[j]) for j in picks])
        traces.append(outputs(events,past,picks))
    expect(list(fixture.stress())==inputs,'multi-tick histories')
    return inputs,np.array(traces,dtype='u1')


def execute(code,words):
    """Evaluate the emitted D01 sublanguage by following output and store dependencies."""
    state = list(code['initial'])
    nodes = code['nodes']
    writes = {a[1]:a[2] for a in nodes if a[0]=='write'}
    tables = {i:np.array(v[2],dtype='i8') for i,v in enumerate(nodes) if v[0]=='gather'}
    out = []
    for tokens in np.asarray(words,dtype='i8').T:
        memo = {}
        def get(i):
            if i not in memo:
                op,*args = nodes[i]
                if op=='input':
                    value = tokens
                elif op=='read':
                    value = state[args[0]]
                elif op=='gather':
                    k = get(args[0])
                    expect(np.min(k)>=0 and np.max(k)<len(tables[i]),'lookup')
                    value = tables[i][k]
                elif op=='affine':
                    value = get(args[0])*args[1]+args[2]
                elif op=='combine':
                    value = get(args[0])+get(args[1])
                else:
                    raise ValueError('unexpected node')
                expect(np.min(value)>=-(1<<31) and np.max(value)<1<<31,'integer overflow')
                memo[i] = value
            return memo[i]
        out.append(get(code['out']))
        state = [get(writes[k]) if k in writes else v for k,v in enumerate(state)]
    return np.stack(out,1)


def false_join(graphs):
    events = [(0,0,(1,0,0)),(0,1,(0,1,0)),(1,0,(2,0,0)),(1,1,(0,2,0))]
    past = closure(events)
    word = [token(*e) for e in events]
    actual = outputs(events,past,range(4))
    pooled = int({0,1}<=past[2]|past[3])
    expect(pooled==1 and actual[-1]==(1,1,0),'false join')
    for p,rule in enumerate(RULES):
        expect(execute(graphs[rule],[word])[0].tolist()==[r[p] for r in actual],'split clears')
    return dict(word=word,trace=actual,pooled_sets=pooled)


def run(root):
    records,_ = json.loads((root/'replica/screen.json').read_bytes())
    src = {file:sha((root/file).read_bytes()) for file in FILES}
    graphs,locks,tests,counts,limits = {},{},{},{},{}
    queries = [[208],[208,68],[68,208]]
    expect(fixture.calibration()==queries,'calibration')
    distinct = set()
    for rule,code in zip(RULES,((1,0,1),(1,1,1),(1,0,0))):
        raw = build(rule).dump()
        graph = graphs[rule] = json.loads(raw)
        cells,nodes = len(graph['initial']),len(graph['nodes'])
        charge = nodes + sum(len(a[2]) for a in graph['nodes'] if a[0]=='gather')
        expect(cells<=32 and nodes<=256 and charge<=65536,'static charge')
        limits[rule] = dict(cells=cells,nodes=nodes,charge=charge,bytes=len(raw))
        expect([int(execute(graph,[q])[0,-1]) for q in queries]==list(code),'graph probe')
        for sign in (0,1):
            replies = [v^sign for v in code]
            expect(infer(replies)==(rule,sign),'inference')
            distinct.add(tuple(replies))
            locks[f'{rule}-{sign}'] = dict(x=queries,y=replies,mode=rule,sign=sign,
                    sha=sha(raw.encode()),cells=cells,nodes=nodes)
    expect(len(distinct)==6,'distinct signatures')
    expected = set(orders())
    actual = [tuple(map(tuple,v)) for v in fixture.orders()]
    expect(len(expected)==len(actual)==19 and set(actual)==expected,'orders')
    for n in (1,2,3,4,16):
        words,truth = stress() if n==16 else simple(n)
        for i,mode in enumerate(RULES):
            z = execute(graphs[mode],words)
            expect(np.array_equal(z,truth[:,:,i]),'graph traces')
            tests[f'{n}-{mode}'] = dict(traces=len(words),prefixes=z.size,hits=int(z[:,-1].sum()),
                    inputs=sha(np.array(words,dtype='<u2').tobytes()),predictions=sha(z.astype('u1').tobytes()))
        last = truth[:,-1,:]
        counts[n] = dict(words=len(words),unique=len(set(map(tuple,words))),prefixes=truth.shape[0]*n,
                         repeats=sum(len(set(w))<n for w in words),
                         omissions=sum(len(set(w))<(9 if n==16 else 3) for w in words),
                         outcomes=Counter(''.join(map(str,row)) for row in last.tolist()))
    examples = {}
    for name,words,want in (('set',[[84,208],[129,208]],[[0,0],[0,1]]),
                             ('clear',[[68,325],[16,325]],[[0,1],[0,0]])):
        first = execute(graphs['arrival'],words).tolist()
        changed = execute(graphs[name],words).tolist()
        expect(first==[[0,1],[0,1]] and changed==want,'continuation')
        examples[name] = dict(words=words,initial=first,target=changed)
    expect(sha(dict(source=src,locks=locks,tests=tests,witnesses=examples))==sha(records),'screen')
    return dict(digest=sha(records),orders=len(expected),counts=counts,programs=limits,
                scenarios=sum(c['words'] for c in counts.values()),
                prefix_outputs=3*sum(c['prefixes'] for c in counts.values()),
                calibration=dict(signatures=6,resets=3,replies=3,origins=5,commands=5,clock_values=15),
                false_join=false_join(graphs))


if __name__=='__main__':
    print(json.dumps(run(Path.cwd()),indent=2,sort_keys=True))
