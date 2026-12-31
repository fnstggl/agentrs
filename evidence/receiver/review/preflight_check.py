"""Independent receiver reconstruction and exhaustive fork diagnostic."""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
from random import Random
import json
import numpy as np
from lab.patch_flow import build
from prefill.review.fields import check,program,sha,wire
from receiver import host
if __package__:
    from . import aliases
else:
    import aliases

FILES = ('receiver/plan.md','receiver/preflight.md','receiver/preflight.py','receiver/host.py',
         'lab/patch_flow.py','lab/receiver_probe.py','lab/graph.py','lab/integer_batch.py','bookflow/compile.py')
SCHEDULES = (('12342','0013'),('123242','0013'),('41232434','0012'),('1234253642','000143'))
LINEAR = ['linear',[],[]]
A = [[0,1,1,1],[2,1,3,1],[4,1,6,1]]
D = [[0,1,1,1],[2,1,3,0],[4,1,6,1]]


def source(g):
    rng = Random(18196350+g)
    def guard():
        indices = rng.sample(range(8),6)
        terms = list(zip(indices,[rng.randrange(2) for _ in range(6)]))
        return sorted([*min(a,b),*max(a,b)] for a,b in zip(terms[::2],terms[1::2]))
    a,d,sign = guard(),guard(),rng.randrange(2)
    return dict(keep=(LINEAR,0),invert=(LINEAR,1),route=(['route',[],[]],sign),
                latch=(['latch',a,d],sign),recheck=(['recheck',a,d],sign))


def token(i,parent,meta,v):
    check(all(type(a) is int for a in (i,parent,meta,v)) and
          0<=parent<i<=6 and 0<=meta<32 and 0<=v<=1,'patch fields')
    return ((7*i+parent)<<6)|(meta<<1)|v


def validate(w,limit):
    check(type(w) is list and 1<=len(w)<=limit,'word length')
    by_id = {}
    for cmd in w:
        check(type(cmd) is int,'token type')
        i,p = divmod(cmd>>6,7)
        check(token(i,p,cmd>>1&31,cmd&1)==cmd and by_id.setdefault(i,cmd)==cmd,'immutable event')
    return len(w)-len(by_id)


def charges(words):
    retries = sum(validate(w,4) for w in words)
    count = sum(map(len,words))
    return dict(resets=len(words),replies=len(words),ids=count,parents=count,
                metadata_bits=5*count,values=count,deliveries=count,retries=retries)


def fresh(g):
    rng = Random(18296350+g)
    q = []
    for order,parents in SCHEDULES:
        for _ in range(64):
            events = {j:token(j,int(v),rng.randrange(32),rng.randrange(2))
                      for j,v in enumerate(parents,1)}
            q.append([events[int(i)] for i in order])
    return q


def bits(p,q):
    return (int(p//16==q//16),int(p//8%2==q//8%2),p//4%2,q//4%2,p//2%2,q//2%2,p%2,q%2)


def table(rule):
    def fires(values):
        return any((values[i],values[j])==(b,c) for i,b,j,c in rule)
    return np.array([[fires(bits(p,q)) for q in range(32)] for p in range(32)])


def probes(model):
    opening = [[453],[449]]
    def direct(p,q):
        return [token(1,0,p,0),token(2,0,q,1)]
    def fork(p,q,s):
        a,b = direct(p,q)
        return [a,b,token(3,1,s,0),b]
    if not model[1]:
        return opening+[direct(0,0),direct(31,0),fork(0,0,0)],False
    a,d = map(table,model[1:])
    q = min(j for j in range(32) if len(set(a[:,j]))==2)
    pair = [direct(a[:,q].tolist().index(ok),q) for ok in (True,False)]
    incoming,blocked = (~a&d).T,(a&~d).T
    eligible = np.flatnonzero(incoming.any(1)&blocked.any(1))
    if eligible.size==0:
        return opening+pair+[fork(0,0,0)],False
    j = int(eligible[0])
    return opening+pair+[fork(incoming[j].tolist().index(True),j,blocked[j].tolist().index(True))],True


@lru_cache(64)
def machine(key):
    mode,a,d = model = json.loads(key)
    data = build(model).dump().encode()
    code,cost = program(data)
    check(code['initial']==[0,0,0,2,0,0,0,0,0,0],'reset')
    # Check the contents of every large table, including unreachable input positions.
    permitted = {tuple(func(t) for t in range(3136)) for func in
                 (lambda t:t//448,lambda t:t//64%7,lambda t:t//2%32,
                  lambda t:t%2 ^ int(mode=='route' and t//4%2==0))}
    if a:
        permitted.update(tuple(bits(p,q)[j] for p,q in product(range(32),repeat=2)) for j in range(8))
    lookups = {i:np.array(node[2],dtype='i8') for i,node in enumerate(code['nodes']) if node[0]=='gather'}
    check({tuple(t) for t in lookups.values() if len(t)>4}==permitted, 'public tables')
    info = dict(sha=sha(data),size=len(data),nodes=len(code['nodes']),cells=len(code['initial']))
    return code,lookups,info,cost,table(a),table(d)


def compare_states(model,batch):
    """Interpret graph dependencies and compare all cells after each event."""
    code,tables,_,_,allow,defer = machine(wire(model))
    mode = model[0]
    graph = code['nodes']
    writes = {n[1]:n[2] for n in graph if n[0]=='write'}
    real = np.tile(np.array(code['initial'])[:,None],len(batch))
    committed = np.ones(len(batch),dtype='i8')
    pending = np.zeros_like(committed)
    rejected = np.zeros_like(committed)
    current,display,meta = (np.zeros_like(committed) for _ in range(3))
    traces = []
    for x in batch.T:
        cache = {}
        def get(i):
            if i not in cache:
                op,*args = graph[i]
                if op=='input':
                    z = x
                elif op=='constant':
                    z = np.int64(args[0])
                elif op=='read':
                    z = real[args[0]]
                elif op=='gather':
                    j = get(args[0])
                    check(np.min(j)>=0 and np.max(j)<len(tables[i]),'lookup')
                    z = tables[i][j]
                elif op=='select':
                    z = np.where(*map(get,args))
                elif op=='compare':
                    z = get(args[0])==get(args[1])
                elif op=='affine':
                    z = get(args[0])*args[1]+args[2]
                elif op=='combine':
                    z = get(args[0])+get(args[1])
                else:
                    raise ValueError('unexpected graph operation')
                cache[i] = z
            return cache[i]
        ref = get(code['out'])
        real = np.stack([get(writes[j]) for j in range(10)])
        ident,parent = np.divmod(x>>6,7)
        mask,patch = 1<<ident,x>>1&31
        process = (((committed|rejected)&mask)==0)&((committed&(1<<parent))!=0)
        stale = current!=parent
        old = (pending&mask)!=0
        approved = allow[meta,patch]
        eligible = defer[meta,patch]
        commit = process & (~stale | (approved & (~old | eligible | (mode=='latch'))))
        waiting = process & ~commit & (eligible | (old & (mode=='latch')))
        denied = process & ~commit & ~waiting
        committed |= mask*commit
        rejected |= mask*denied
        pending = (pending & ~(mask*process)) | (mask*waiting)
        current = np.where(commit,ident,current)
        display = np.where(commit,(x&1)^((mode=='route') & ((patch&2)==0)),display)
        meta = np.where(commit,patch,meta)
        check(np.array_equal(ref,display) and np.array_equal(real[:3],[current,display,meta]),
              'display and committed revision')
        for j,bitmap in enumerate((pending,committed,rejected),1):
            expect = (bitmap>>np.arange(7)[:,None])&1
            check(np.array_equal(real[3:]==j,expect),'status bank')
        traces.append(display)
    return np.stack(traces,axis=1)


def predict(model,words):
    for w in words:
        validate(w,10)
    out = [None]*len(words)
    for size in sorted(set(map(len,words))):
        indices = [i for i,w in enumerate(words) if len(w)==size]
        trace = compare_states(model,np.array([words[i] for i in indices],dtype='i8'))
        for i,row in zip(indices,trace.tolist()):
            check(host.trace(model,words[i])==row,'physical trace')
            out[i] = row[-1]
    return out


def forks(model):
    p,q,s = np.indices((32,32,32)).reshape(3,-1)
    z = np.column_stack([448+2*p,897+2*q,1408+2*s,897+2*q])
    trace = compare_states(model,z)
    a,d = machine(wire(model))[4:]
    expected = np.where(a[p,q],~a[q,s],d[p,q]&a[s,q]&((model[0]=='latch')|d[s,q]))
    check(np.array_equal(trace[:,1],a[p,q]) and np.array_equal(trace[:,3],expected),'fork formula')
    return expected


def alias():
    l,r = ['latch',A,D],['recheck',A,D]
    pair = forks(l),forks(r)
    check(np.array_equal(*pair),'paid alias')
    words = [[token(i,p,a,b) for i,p,a,b in
              ((1,0,20,0),(2,0,0,1),(3,1,16,0),(2,0,0,1),(4,3,0,0),(2,0,0,1))]]
    answers = [predict(m,words)[0] for m in (l,r)]
    check(answers==[1,0],'second retry')
    return dict(a=A,d=D,forks=len(pair[0]),accepts=int(pair[0].sum()),tokens=words[0],answers=answers)


def run(root):
    data,_ = json.loads((root/'receiver/preflight.json').read_bytes())
    check(data['files']=={p:sha((root/p).read_bytes()) for p in FILES} and len(data['rows'])==16,'source')
    original,_ = json.loads((root/'receiver/initial.json').read_bytes())
    check(wire(original['rows'])==wire(data['rows']),'superseded results')
    budget,totals,limits = Counter(),Counter(),Counter()
    groups = []
    for g,record in enumerate(data['rows']):
        tests = fresh(g)
        check(host.goals(g)==tests,'goals')
        pair = []
        expected = {}
        for k,(model,flag) in source(g).items():
            check(host.reference(g,k)==(model,flag),'model')
            if model[1]:
                pair.append(forks(model))
            x,split = probes(model)
            budget.update(charges(x))
            allwords = x+tests
            reference = predict(model,allwords)
            installed = predict(LINEAR,allwords)
            actual = [v^flag for v in reference]
            y,truth = actual[:5],actual[5:]
            port = host.port(g,k)
            check([port(w) for w in x]==y,'terminal purchases')
            case = dict(x=x,y=y,bill=charges(x),split=split,truth=sha(truth))
            for label,m,answers in (('reference',model,reference),('installed',LINEAR,installed)):
                info,cost = machine(wire(m))[2:4]
                limits['charge'] = max(limits['charge'],cost)
                for key in ('size','nodes','cells'):
                    limits[key] = max(limits[key],info[key])
                mismatch = sum(u!=v for u,v in zip(y,answers[:5]))
                head = int(mismatch>len(y)//2)
                rated = [v^head for v in answers]
                hits = sum(z==v for z,v in zip(rated[5:],truth))
                case[label] = dict(**info,flag=head,loss=[mismatch,len(y)-mismatch],
                                   paid=rated[:5],hits=hits,wrong=len(truth)-hits,answers=sha(rated[5:]))
            if model[1]:
                check(x[2][1]==x[3][1] and installed[2]==installed[3] and y[2]!=y[3], 'collision')
            expected[k] = case
            totals[k] += case['installed']['hits']
        check(wire(record)==wire(expected),'trial '+str(g))
        differences = int(np.count_nonzero(pair[0]^pair[1]))
        check(bool(differences)==record['latch']['split']==record['recheck']['split'],'paired split')
        groups.append(differences)
    return dict(digest=sha(data),cases=80,goals=80*256,budget=budget,installed_hits=totals,
                primary_fork_checks=16*2*32**3,identical_initial_rows=True,
                limits=limits,disagreeing_forks=groups,synthetic=alias(),all_guards=aliases.census())


if __name__=='__main__':
    print(json.dumps(run(Path.cwd()),indent=2,sort_keys=True))
