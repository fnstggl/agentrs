"""Independent structural witnesses, executable checks and exact head replay."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
from math import lcm
from random import Random
import json
import numpy as np

from aggregate import plant
from lab import indicator as api
from lab.integer_batch import run


OPENING = ((0,)*4,(4095,)*4)
ALL = tuple(permutations(range(12),3))
INSTALL = tuple((j,(j+1)%12,(j+2)%12) for j in range(8))
RAW = tuple(('plain',j,(j+1)%12,(j+2)%12) for j in range(12))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(o):
    return sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def public_words(i):
    """A separate fixed uniform diagnostic. Words are defined before any replies."""
    r = Random(f'indicator review/{i}')
    return list(OPENING) + [tuple(r.randrange(4096) for _ in range(4)) for _ in range(30)]


def source(i):
    r = Random(807121+i)
    wires = tuple(r.sample(ALL,8))
    flip = r.randrange(2)
    q = Random(817121+i)
    goals = [tuple(q.randrange(4096) for _ in range(8)) for _ in range(256)]
    systems = {law:(law,wires,flip) for law in ('plain','select','store')}
    systems.update(keep=('plain',INSTALL,0),invert=('plain',INSTALL,1))
    return systems, goals


def flags(m, order):
    return sum(((m>>i)&1)<<j for j,i in enumerate(order))


@lru_cache(32)
def columns(triples):
    return tuple(tuple(flags(x, column) for x in range(4096)) for column in zip(*triples))


def trace(law, triples, word):
    a,b,c = columns(triples)
    memory = 0
    out = []
    for x in word:
        if law=='plain':
            packed = a[x]
        elif law=='select':
            packed = (a[x]&b[x]) | (c[x]&~b[x])
        else:
            require(law=='store','unknown law')
            memory = (memory & ~b[x]) | (a[x]&b[x])
            packed = memory & c[x]
        out.append(packed)
    return out


def count(plant_spec, word):
    law, wiring, flip = plant_spec
    n = trace(law,wiring,word)[-1].bit_count()
    return 8-n if flip else n


def current_limits(wiring, steps=8):
    """Exact best count prediction from only the last mask for a store panel."""
    a,b,c = columns(wiring)
    updates = defaultdict(Counter)
    for src,en in zip(a,b):
        updates[en][src&en] += 1
    prior = {0:1}
    for i in range(steps-1):
        nxt = Counter()
        for write, states in updates.items():
            retained = Counter()
            for value, how_many in prior.items():
                retained[value & ~write] += how_many
            for old, multiplicity in retained.items():
                for new, weight in states.items():
                    nxt[old | new] += multiplicity*weight
        require(sum(nxt.values())==4096**(i+1), 'lost history mass')
        prior = nxt
    # The final contribution of written sites is fixed. The remainder
    # depends only on the number of previously set bits under this mask.
    final = Counter((v & ~e) for v,e in zip(c,b))
    correct = 0
    hist = {}
    for keep, many in final.items():
        votes = Counter()
        for state, multiplicity in prior.items():
            votes[(state & keep).bit_count()] += multiplicity
        correct += many*max(votes.values())
        hist[keep] = votes
    denom = 4096**steps
    if len(wiring)!=8:
        return (Fraction(correct,denom),)
    def distribution(mask):
        visible = c[mask]
        write = b[mask]
        fixed = (a[mask] & visible & write).bit_count()
        h = hist[visible & ~write]
        return tuple(h[i-fixed] for i in range(9))
    constrained = 0
    count_mass = 0
    pairs = [(i,j) for i in range(9) for j in range(9) if i+j in (8,9)]
    for mask in range(2048):
        left, right = distribution(mask), distribution(mask^4095)
        constrained += max(left[i]+right[j] for i,j in pairs)
        count_mass += sum(k*(left[k]+right[k]) for k in range(9))
    require(constrained<=correct,'complement bound')
    require(Fraction(count_mass,denom)==2*(1-Fraction(1,2**steps)), 'expected store rate')
    return Fraction(correct,denom), Fraction(constrained,denom)


def select_certificate(wiring):
    a,b,c = columns(wiring)
    y = [((x & choose) | (z & ~choose)).bit_count() for x,choose,z in zip(a,b,c)]
    values = [(x, y[x], y[x^4095]) for x in range(2048)]
    bad = sum(u+v not in (8,9) for _,u,v in values)
    deficits = sum(max(8-u-v, u+v-9, 0) for _,u,v in values)
    index, left, right = min(values,key=lambda row:sum(row[1:]))
    # A free affine intercept makes the unrounded complementary sum an
    # unknown real C. Each observed pair admits an interval of C values.
    possible = Counter()
    for _,u,v in values:
        lo = u+v-1 if min(u,v)>0 else -2
        hi = u+v+1 if max(u,v)<8 else 19
        possible.update(range(lo,hi))
    unrestricted = 2048-max(possible.values())
    return dict(sum8_errors=bad,free_errors=unrestricted,mae_mass=deficits,
                witness=[index,left,4095-index,right])


def store_certificate(wiring):
    _,b,c = columns(wiring)
    x = max(range(4096),key=lambda m:(c[m]&~b[m]).bit_count())
    clear = count(('store',wiring,0), (0,0,0,x))
    loaded = count(('store',wiring,0), (4095,0,0,x))
    risk, linear = current_limits(wiring)
    return dict(ceiling=[risk.numerator,risk.denominator],sum8=[linear.numerator,linear.denominator],
                witness=[x,clear,loaded])


def held_witnesses(words,normalized):
    """Disjoint certificates on the actual finite word set, no fitting."""
    masks = [w[-1] for w in words]
    seen = set()
    duplicate = []
    for i,x in enumerate(masks):
        for j in range(i):
            if j not in seen and masks[j]==x and normalized[i]!=normalized[j]:
                seen.update((i,j))
                duplicate.append([j,i])
                break
    # Pair sums of twelve-bit vectors are identified by common ones
    # and the union. Nonoverlapping output intervals refute an affine map.
    bins = defaultdict(list)
    for i,x in enumerate(masks):
        if i in seen:
            continue
        for j in range(i):
            if j in seen:
                continue
            y = masks[j]
            u,v = normalized[i],normalized[j]
            lo = u+v-1 if min(u,v)>0 else -100
            hi = u+v+1 if max(u,v)<8 else 100
            bins[x&y,x|y].append((lo,hi,j,i))
    choices = []
    for group in bins.values():
        for lo,_,i,j in group:
            for _,hi,k,l in group:
                if lo>=hi and len({i,j,k,l})==4:
                    choices.append((hi-lo,i,j,k,l))
    rectangles = []
    strict = 0
    for gap,i,j,k,l in sorted(choices):
        if not seen.intersection((i,j,k,l)):
            seen.update((i,j,k,l))
            rectangles.append([i,j,k,l])
            strict += int(gap < 0)
    return dict(collision=len(duplicate),rectangle=len(rectangles),strict=strict,
                first=(duplicate+rectangles)[:1],commitment=digest([duplicate,rectangles]))


def exact_ridge(x, y):
    """Eliminate the last weight, then solve by integer elimination."""
    k = len(x[0])
    if k == 1:
        return [Fraction(8)]
    reduced = [[v-row[-1] for v in row[:-1]] for row in x]
    target = [count-8*row[-1] for row,count in zip(x, y, strict=True)]
    cols = list(zip(*reduced))
    def dot(a,b):
        return sum(i*j for i,j in zip(a,b,strict=True))
    matrix = [[dot(c,d)+1+int(i==j) for j,d in enumerate(cols)] + [dot(c,target)+8]
              for i,c in enumerate(cols)]
    divisor = 1
    for i,row in enumerate(matrix):
        pivot = row[i]
        require(pivot>0,'singular normal equations')
        for other in matrix[i+1:]:
            for j in range(i+1,k):
                h = other[j]*pivot - row[j]*other[i]
                other[j],rem = divmod(h,divisor)
                require(rem==0,'inexact division')
        divisor = pivot
    weights = [Fraction(0)]*(k-1)
    for i in reversed(range(k-1)):
        row = matrix[i]
        weights[i] = (row[-1]-dot(row[i+1:-1],weights[i+1:]))/Fraction(row[i])
    return [*weights,8-sum(weights)]


def infer_exact(x,weights,flip):
    unit = lcm(*(v.denominator for v in weights))
    whole = [int(w*unit) for w in weights]
    values = []
    for bits in x:
        numerator = sum(q*b for q,b in zip(whole,bits,strict=True))
        y = min(8,max(0,(2*numerator+unit)//(2*unit)))
        values.append(8-y if flip else y)
    return values


def bits(code,width):
    return [(int(code)>>i)&1 for i in range(width)]


def body(terms):
    """Independent serialization of the finite sum-of-bits circuit."""
    nodes, ids = [], {}
    cells = []
    def node(op,*args):
        key = (op,*args)
        if key not in ids:
            ids[key] = len(nodes)
            nodes.append(key)
        return ids[key]
    def sensor(i):
        return node('gather',x,tuple((v>>i)&1 for v in range(4096)))
    def flag(i):
        return node('compare',sensor(i),one)
    x = node('input')
    out = zero = node('constant',0)
    one = node('constant',1)
    for j,(kind,a,b,c) in enumerate(terms):
        current = sensor(a)
        if kind=='select':
            current = node('select',flag(b),current,sensor(c))
        elif kind=='store':
            k = len(cells)
            cells.append(0)
            candidate = node('select',flag(b),current,node('read',k))
            node('write',k,candidate)
            current = node('select',flag(c),candidate,zero)
        out = node('combine',out,node('affine',current,1<<j,0))
    return json.dumps(dict(initial=cells,nodes=nodes,out=out),separators=(',',':'),sort_keys=True)


@lru_cache(maxsize=64)
def executable(law,wiring):
    terms = tuple((law,*abc) for abc in wiring)
    vm = api.assemble(terms)
    raw = vm.dump()
    require(raw==body(terms),'independent graph bytes')
    require(sum(1+(len(args[1]) if op=='gather' else 0) for op,*args in vm.ops)<=65536,
            'graph budget')
    require(len(raw)<=1000000 and len(vm.ops)<=256 and len(vm.initial)<=32,'D01 limits')
    # All possible final masks, preceded by fully cleared or fully set registers.
    # Each store term in the checked circuit reads only its own register.
    for prev in ([0,4095] if law=='store' else [0]):
        tape = np.column_stack((np.full(4096,prev),np.arange(4096)))
        packed = run(vm,tape)
        expected = [trace(law,wiring,(prev,x)) for x in range(4096)]
        require(np.array_equal(packed,expected),'all final masks')
    return vm,raw


def replay(law,wiring,rows,goals):
    vm,raw = executable(law,wiring)
    k = len(wiring)
    def features(words):
        observed = run(vm,np.asarray(words))
        ideal = [trace(law,wiring,w) for w in words]
        require(np.array_equal(observed,ideal),'packed trace or order')
        require(vm.run(words[0])==ideal[0], 'scalar interpreter')
        return [bits(w[-1],k) for w in ideal]
    train = features([w for w,_ in rows])
    test = features(goals)
    flip = int(rows[0][1]==8)
    target = [8-y if flip else y for w,y in rows]
    outputs, heads = [],[]
    for cap in (16,32):
        w = exact_ridge(train[:cap],target[:cap])
        params = api.refit(raw,k,rows[:cap])
        require(params[1]==flip and np.max(np.abs(params[0]-np.array(list(map(float,w)))))<1e-10,
                'constrained weights')
        pred = infer_exact(test,w,flip)
        require(api.infer(raw,params,goals).tolist()==pred,'integer tie or clipping')
        outputs.append(pred)
        heads.append(list(map(str,w)))
    return outputs, heads, sha256(raw.encode()).hexdigest()


def refit_example():
    # Public installation sensed only through the two lowest flags.
    words = list(OPENING)+[(0,)*4]*14+[(0,0,0,1)]*16
    queries = [(0,)*7+(m,) for m in (257,29)]
    spec = ('plain',INSTALL,0)
    rows = [(q,count(spec,q)) for q in words]
    results, weights, code = replay('plain',INSTALL[:2],rows,queries)
    require(results==[[4,4],[1,1]] and [count(spec,w) for w in queries]==[1,4], 'late refit')
    return dict(outputs=results,weights=weights,sha=code)


def screen():
    require(api.raw_flags()==RAW and plant.OPEN==OPENING, 'public flags and opening')
    groups = []
    totals = defaultdict(Counter)
    commitments = []
    physical = observations = 0
    for i in range(16):
        systems,goals = source(i)
        require(systems==plant.systems(i) and goals==plant.goals(i),'group generation')
        links = systems['store'][1]
        select,store = select_certificate(links),store_certificate(links)
        require(select['free_errors']>0 and sum(select['witness'][1::2])<8, 'select obstruction')
        require(store['witness'][1] != store['witness'][2], 'store obstruction')
        held = {}
        words = public_words(i)
        for key,spec in systems.items():
            law, wiring, inverse = spec
            ask,log = plant.environment(spec)
            rows = [(w,ask(w)) for w in words]
            observations += len(rows)
            require(rows==log and rows==[(w,count(spec,w)) for w in words], 'port reset')
            truth = [count(spec,w) for w in goals]
            require(truth==[plant.answers(spec,w) for w in goals], 'goal truth')
            if key in ('select','store'):
                normalized = [8-y if inverse else y for y in truth]
                held[key] = held_witnesses(goals,normalized)
                require(held[key]['strict']>0, 'held rectangle')
                if key=='store':
                    require(held[key]['collision']>0,'held temporal collision')
            exact, heads, sha = replay(law,wiring,rows,goals)
            require(exact==[truth,truth] and heads==[['1']*8]*2,'exact panel')
            physical += len(truth)
            commitments.append([i,key,sha,digest(rows),digest(truth)])
            for name,triples in (('flags',tuple(z[1:] for z in RAW)), ('fixed',INSTALL)):
                (a,b), h, stamp = replay('plain',triples,rows,goals)
                gained = sum(p!=y==z for p,y,z in zip(a,truth,b))
                lost = sum(p==y!=z for p,y,z in zip(a,truth,b))
                totals[key+'/'+name].update(
                    at16=sum(p==y for p,y in zip(a,truth)), at32=sum(p==y for p,y in zip(b,truth)),
                    abs16=sum(abs(p-y) for p,y in zip(a,truth)), abs32=sum(abs(p-y) for p,y in zip(b,truth)),
                    gained=gained,lost=lost,improved=int(gained>lost),declined=int(gained<lost))
                commitments.append([i,key,name,stamp,digest(h),digest([a,b])])
        groups.append(dict(group=i,select=select,store=store,held=held))
    bounds = dict(select_sum8=1-sum(d['select']['sum8_errors'] for d in groups)/65536,
                  select_free=1-sum(d['select']['free_errors'] for d in groups)/65536,
                  select_min_mae=sum(d['select']['mae_mass'] for d in groups)/65536,
                  store_sum8=float(sum(Fraction(*d['store']['sum8']) for d in groups)/16),
                  store_min_mae=257/128,
                  store_current=float(sum(Fraction(*d['store']['ceiling']) for d in groups)/16))
    packed = {}
    for name in ('select','store'):
        packed[name] = {k:sum(v['held'][name][k] for v in groups)
                        for k in ('collision','rectangle','strict')}
    return dict(bounds=bounds,paid=observations,reference=physical,held_proofs=packed,examples=groups,
                fits=totals,commitment=digest(commitments),refit_example=refit_example())


if __name__ == '__main__':
    print(json.dumps(screen(),sort_keys=True,separators=(',',':')))
