"""Synthetic marked documents. No compiler imports. Integer object handles stay private."""
from random import Random

KINDS = ('Keep','Flip','Clear','Subscribe','Share')
OPEN = [[[0]],[[1,1],[1]]]


def source(group,kind):
    if kind not in KINDS:
        raise ValueError('law')
    r = Random(group)
    flags = list(range(12))
    r.shuffle(flags)
    rule = [flags[j:j+3] for j in range(0,12,3)]
    sign = r.getrandbits(1)
    return kind,rule,{'Keep':0,'Flip':1}.get(kind,sign)


def validate(w,limit=12):
    if type(w) is not list or not 1<=len(w)<=limit+1:
        raise ValueError('length')
    for i,row in enumerate(w):
        if (type(row) is not list or len(row) not in (1,2,3)
                or any(type(v) is not int for v in row) or not 0<=row[0]<4
                or (len(row)==1)!=(i==len(w)-1)):
            raise ValueError('frame')
        if len(row)==2 and row[1] not in (0,1):
            raise ValueError('value')
        if len(row)==3 and (not 0<=row[1]<4 or row[1]==row[0] or not 0<=row[2]<4096):
            raise ValueError('copy')


def trigger(rule,x):
    return any(x>>a&1 and x>>b&1 and not x>>c&1 for a,b,c in rule)


def effects(spec,w):
    validate(w)
    kind,rule,negative = spec
    objects = [[0] for _ in range(4)]
    origin = [None]*4
    path = []
    for op in w[:-1]:
        i = op[0]
        if len(op)==2:
            objects[i][0] = op[1]
            if kind=='Subscribe':
                for client in range(4):
                    if origin[client]==i:
                        objects[client][0] = op[1]
                origin[i] = None
        elif kind!='Clear':
            _,j,x = op
            attach = trigger(rule,x)
            objects[i] = objects[j] if kind=='Share' and attach else objects[j].copy()
            origin[i] = j if kind=='Subscribe' and attach else None
        path.append([o[0] for o in objects])
    return path,objects[w[-1][0]][0]^negative


def charges(words):
    sizes = [len(op) for w in words for op in w]
    return dict(readings=len(words),resets=len(words),edits=len(sizes)-len(words),
                settings=sum([0,1,2,14][i] for i in sizes),tokens=sum([0,1,1,3][i] for i in sizes))


def port(spec,group):
    meter = Random(610000+group)
    n = 0
    def query(w):
        nonlocal n
        if n>=32:
            raise ValueError('out of budget')
        validate(w,5)
        result = effects(spec,w)[1]
        n += 1
        return result ^ int(meter.random()<1/16)
    return query


def goals(g):
    r = Random(790000+g)
    def clone():
        return r.sample(range(4),2)+[r.randrange(4096)]
    def step():
        if r.getrandbits(1):
            return clone()
        return [r.randrange(4),r.getrandbits(1)]
    lines = []
    for h in range(128):
        w = [step() for _ in range(r.randint(6,10))]
        if h<42:
            w.extend([step(),step(),[r.randrange(4)]])
        else:
            link = clone()
            field = h%2
            w.extend([link,[link[field],r.getrandbits(1)],[link[1-field]]])
        lines.append(w)
    return lines
