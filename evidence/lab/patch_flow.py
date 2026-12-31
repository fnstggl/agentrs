"""Compile local conflict guards, consumed identities and deferred updates in D01."""
from bookflow.compile import Emitter
from collections import defaultdict
import numpy as np
from .graph import Program,check
from .integer_batch import run

LINEAR = ['linear',[],[]]
ROUTE = ['route',[],[]]


def validate(model):
    check(type(model) is list and len(model)==3)
    mode,a,d = model
    check(mode in ('linear','route','latch','recheck'))
    for guard in (a,d):
        if mode in ('linear','route'):
            check(guard==[])
        else:
            check(type(guard) is list and len(guard)==3 and sorted(guard)==guard)
            seen = set()
            for term in guard:
                check(type(term) is list and len(term)==4 and all(type(x) is int for x in term))
                i,b,j,c = term
                check(0<=i<j<8 and b in (0,1) and c in (0,1))
                seen.update((i,j))
            check(len(seen)==6)


def build(model):
    validate(model)
    mode,a,d = model
    e = Emitter()
    token = e.node('input')
    def column(fn):
        return e.gather(token,[fn(t) for t in range(3136)])
    op = column(lambda t:t//448)
    parent = column(lambda t:t//64%7)
    new = column(lambda t:(t%64)//2)
    value = column(lambda t:(t&1)^int(mode=='route' and not (t&4)))
    last = e.cell()
    displayed = e.cell()
    metadata = e.cell()
    # 0 new, 1 pending, 2 committed, 3 permanently rejected
    bank = e.bank([2,0,0,0,0,0,0])
    status = e.load(bank,op)
    ready = e.eq(e.load(bank,parent),e.literal(2))
    direct = e.eq(parent,e.read(last))
    yes,no = e.literal(2),e.literal(3)
    pending = one = e.literal(1)
    stale = no
    if mode in ('latch','recheck'):
        pair = e.add(e.node('affine',e.read(metadata),32,0),new)
        # These tables only extract single public metadata bits or equalities.
        inputs = []
        for j in range(8):
            if j<2:
                data = [int(((p^q)&(16>>j))==0) for p in range(32) for q in range(32)]
            else:
                data = [((p if j%2==0 else q)>>(3-j//2))&1 for p in range(32) for q in range(32)]
            inputs.append(e.gather(pair,data))
        def circuit(guard):
            terms = []
            def signed(idx,b):
                return inputs[idx] if b else e.gather(inputs[idx],[1,0])
            for i,b,j,c in guard:
                terms.append(e.gather(e.add(signed(i,b),signed(j,c)),[0,0,1]))
            count = e.add(terms[0],e.add(terms[1],terms[2]))
            return e.eq(e.gather(count,[0,1,1,1]),one)
        accept,eligible = circuit(a),circuit(d)
        fresh = e.choose(accept,yes,e.choose(eligible,pending,no))
        retry = e.choose(accept,yes,pending)
        if mode=='recheck':
            retry = e.choose(eligible,retry,no)
        stale = e.choose(e.eq(status,pending),retry,fresh)
    decision = e.choose(ready,e.choose(direct,yes,stale),status)
    open_id = e.eq(e.gather(status,[1,1,0,0]),one)
    update = e.choose(open_id,decision,e.literal(0))
    e.store(bank,op,e.choose(open_id,decision,status))
    commit = e.eq(update,yes)
    out = e.choose(commit,value,e.read(displayed))
    e.write(last,e.choose(commit,op,e.read(last)))
    e.write(metadata,e.choose(commit,new,e.read(metadata)))
    e.write(displayed,out)
    return e.finish(out)


def results(raw,words):
    vm = Program.load(raw)
    groups = defaultdict(list)
    for i,w in enumerate(words):
        check(type(w) is list and 1<=len(w)<=10)
        seen = {}
        for t in w:
            check(type(t) is int and 0<=t<3136)
            j,p = divmod(t//64,7)
            check(p<j and seen.setdefault(j,t)==t)
        groups[len(w)].append(i)
    out = np.empty(len(words),dtype=np.int64)
    for ix in groups.values():
        out[ix] = run(vm,[words[i] for i in ix])[:,-1]
    return out


def fit(raw,x,y):
    check(len(x)==len(y) and all(v in (0,1) for v in y))
    z = results(raw,x)
    costs = [int((z!=y).sum()),int((1-z!=y).sum())]
    return int(costs[1]<costs[0]),costs


def evaluate(raw,flag,words):
    return results(raw,words)^flag
