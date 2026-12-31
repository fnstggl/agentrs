"""Replay all visibility logs and an additional assessment-only counterexample."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys

from lab.rollup import build
from rollup.source import port

KINDS = ('keep', 'invert', 'reroute', 'branch', 'path')


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(obj):
    return sha256(obj if isinstance(obj, bytes) else canonical(obj)).hexdigest()


def require(ok, where):
    if not ok:
        raise ValueError(where)


def system_draws(g):
    """Represent the original expression by preorder intervals for node selection."""
    r = Random(8261710+g)
    values = [*range(6), r.randrange(6)]
    r.shuffle(values)
    for size in range(7, 1, -1):
        left = r.randrange(size-1)
        op = ('add','sub','min','max')[r.randrange(4)]
        values.insert(left, (op, values.pop(left), values.pop(left)))
    base = values[0]
    ends = []

    def number(tree):
        i = len(ends)
        ends.append(None)
        if isinstance(tree, tuple):
            number(tree[1])
            number(tree[2])
        ends[i] = len(ends)
    number(base)
    pairs = [(i,j) for i in range(13) for j in range(i+1,13)]
    branch = r.choice([(i,j) for i,j in pairs if j>=ends[i]])
    path = r.choice([(i,j) for i,j in pairs if j<ends[i]])
    windows = [('lag','delta','sum3','min3','max3')[r.randrange(5)] for _ in range(2)]

    def wrap(tree, ix, chosen):
        if isinstance(tree, tuple):
            item = [tree[0],wrap(tree[1],ix+1,chosen),wrap(tree[2],ends[ix+1],chosen)]
        else:
            item = tree
        return [windows[chosen.index(ix)],item] if ix in chosen else item

    sign = (1,-1)[r.randrange(2)]
    return dict(keep=(0,1), invert=(0,-1), reroute=(1+r.randrange(5),sign),
                branch=(wrap(base,0,branch),sign), path=(wrap(base,0,path),sign))


def responses(tree, rows):
    """Scalar recursive definition at a specified tick, with no rolling storage."""
    def at(node,t):
        if type(node) is int:
            return rows[t][node]
        name = node[0]
        a = at(node[1], t)
        if len(node)==3:
            b = at(node[2], t)
            return {'add':a+b, 'sub':a-b, 'min':min(a,b), 'max':max(a,b)}[name]
        if name in ('lag','delta'):
            prev = at(node[1], t-1) if t else 0
            return prev if name=='lag' else a-prev
        f = {'sum3':sum,'min3':min,'max3':max}[name]
        return f(at(node[1],j) for j in range(max(0,t-2), t+1))
    return [at(tree,t) for t in range(len(rows))]


def execute(obj, rows):
    """Independent little-endian packing and interpretation of emitted operations."""
    state = obj['initial'][:]
    observed = []
    for row in rows:
        for base in (0,3):
            token = sum((row[base+k]+3)*7**k for k in range(3))
            values = []
            pending = {}
            for op,*args in obj['nodes']:
                if op=='read':
                    v = state[args[0]]
                elif op=='write':
                    pending[args[0]] = values[args[1]]
                    v = None
                elif op=='constant':
                    v = args[0]
                elif op=='input':
                    v = token
                elif op=='select':
                    v = values[args[1 if values[args[0]] else 2]]
                elif op=='affine':
                    v = values[args[0]]*args[1]+args[2]
                elif op=='compare':
                    v = values[args[0]] == values[args[1]]
                elif op=='combine':
                    v = values[args[0]]+values[args[1]]
                elif op=='gather':
                    idx = values[args[0]]
                    require(0<=idx<len(args[1]), 'table bounds')
                    v = args[1][idx]
                else:
                    raise ValueError(op)
                require(v is None or -(1<<31)<=v<(1<<31), 'arithmetic bound')
                values.append(v)
            for cell,v in pending.items():
                state[cell] = v
        observed.append(values[obj['out']])
    return observed


def bill(clones):
    require(all(2<=n<=32 for n in clones), 'per-clone cap')
    n = sum(clones)
    return dict(clones=len(clones), resets=n, commissioning=2*len(clones),
                replies=8*n, settings=48*n, tokens=16*n)


def opening():
    return [[[int(t==0)*level]*6 for t in range(8)] for level in (0,3)]


def random_lot(r):
    return [[r.randrange(7)-3 for _ in range(6)] for _ in range(8)]


def assess(system, lots, vm):
    tree,sign = system
    out = []
    for rows in lots:
        values = responses(tree, rows)
        require(values==execute(vm,rows), 'VM mismatch')
        out.append([sign*v for v in values])
    return out


def group(g):
    challenge = Random(8761710+g)
    pairs = []
    for _ in range(16):
        a,b = random_lot(challenge),random_lot(challenge)
        b[7] = a[7][:]
        pairs.extend([a,b])
    general = Random(8461710+g)
    dense = opening()+[random_lot(general) for _ in range(30)]
    cases,twin = {},{}
    clones = []
    systems = system_draws(g)
    for key in KINDS:
        raw = build(systems[key][0]).dump().encode()
        vm = json.loads(raw)
        actual = []
        for sub in (pairs[:16],pairs[16:]):
            lots = opening()+sub
            clones.append(len(lots))
            actual.extend(assess(systems[key],lots,vm)[2:])
        memory = [j for j in range(16) if actual[2*j][7]!=actual[2*j+1][7]]
        witness = None
        if memory:
            ix = 2*memory[0]
            witness = [pairs[ix:ix+2],actual[ix:ix+2]]
        cases[key] = dict(replies=actual,memory=memory,witness=witness,vm=digest(raw),
                          size=len(raw),cells=len(vm['initial']),nodes=len(vm['nodes']))
        if key in ('branch','path'):
            clones.append(len(dense))
            twin[key] = assess(systems[key],dense,vm)
    first = next((i for i in range(1,33) if twin['branch'][i-1]!=twin['path'][i-1]),None)
    return dict(inputs=digest(pairs),cases=cases,twin=twin,first=first,clone_lots=sum(clones)),clones


def additional():
    # Constructed after examining the group-13 expressions. Kept outside the
    # original randomized records. Both queries share the complete last row.
    a = [[0]*6 for _ in range(8)]
    a[7][4] = -2
    b = [v[:] for v in a]
    b[6][:2] = [-1,-1]
    lots = opening()+[a,b]
    checked = {}
    for kind,end in (('branch',-1),('path',-2)):
        system = system_draws(13)[kind]
        inspect = port(system)
        replies = [inspect(z) for z in lots]
        vm = json.loads(build(system[0]).dump())
        require(replies==assess(system,lots,vm),'additional measurement')
        require(replies[-2:]==[[0]*8,[0]*7+[end]],'group 13 separation')
        checked[kind] = replies
    return dict(group=13,inputs=lots,answers=checked,cost=bill([4,4]))


def verify(path):
    records = json.loads(path.read_bytes())
    require(len(records)==16, 'group count')
    counts = Counter()
    per_case = {}
    clones = []
    for g,original in enumerate(records):
        replay,usage = group(g)
        require(canonical(original)==canonical(replay), f'visibility record {g}')
        clones.extend(usage)
        per_case[str(g)] = [replay['first']]
        for key in KINDS:
            record = replay['cases'][key]
            n = len(record['memory'])
            if key in ('branch','path'):
                per_case[str(g)].append(n)
            elif n:
                raise ValueError('memoryless control')
            counts[key+'_hits'] += n
            counts[key+'_nonempty'] += int(n>0)
    return dict(records=digest(records),groups=len(records),graphs=len(records)*len(KINDS),
                stored_reply_cells=len(records)*(5*32+2*32)*8,counts=dict(counts),
                original=bill(clones),first_dense_branch_hits_path_hits=per_case,
                posthoc=additional())


if __name__=='__main__':
    src = Path(sys.argv[1]) if len(sys.argv)>1 else Path('rollup/visibility.json')
    print(canonical(verify(src)).decode())
