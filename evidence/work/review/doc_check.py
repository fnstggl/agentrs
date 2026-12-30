"""Independent reconstruction of the scoped D09 development diagnostics.
Run from evidence/. No imports of the study, learner, host, or scoring code.
"""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from random import Random


def check(test, cause):
    if not test:
        raise ValueError(cause)


MASK = (1 << 64)-1
ATOMS = [sum(1 << x for x in range(64) if (1 << j) & x) for j in range(6)]
OPS = {'&': int.__and__, '|': int.__or__, '-': lambda a,b: a ^ (a & b),
       '>': lambda a,b: b ^ (a & b), '^': int.__xor__}


def rule(case):
    a,b,c,d,e,f = ATOMS
    if case < 2:
        return a if case == 0 else MASK ^ a
    if case % 2:
        a,b,c,d,e,f = d,e,f,a,b,c
    return [b,c,a & ~e,a & e,(a | f) & ~b,(a & ~f) ^ (b | d), f ^ (a & (b ^ f))][case//2-1]


def readback(tree):
    if type(tree) is int:
        check(0 <= tree < 6, 'read index')
        return ATOMS[tree]
    op,a,b = tree
    return OPS[op](readback(a), readback(b))


@lru_cache(None)
def library(repeat):
    """Enumerate by minimum size, disjoint supports in the original grammar.
    Include the tie order so different minimum-error graphs are distinguishable.
    """
    layers = [[],ATOMS]
    used = dict(zip(ATOMS,[1<<i for i in range(6)]))
    for degree in (2,3,4):
        layer = []
        for left in range(1, degree//2+1):
            for a in layers[left]:
                for b in layers[degree-left]:
                    if not repeat and used[a] & used[b]:
                        continue
                    if degree==2*left and (a>=b if repeat else used[a]>=used[b]):
                        continue
                    for op in OPS.values():
                        h = op(a,b)
                        if h and h not in used:
                            used[h] = used[a]|used[b]
                            layer.append(h)
        layers.append(layer)
    return tuple(used)


def empirical(space, target, known):
    winners = []
    best = 65
    for candidate in space:
        errors = ((candidate ^ target) & known).bit_count()
        if errors < best:
            winners = []
            best = errors
        if errors == best:
            winners.append(candidate)
    return winners,best


def head(features, truth, seen):
    counts = [[(y & z & seen).bit_count() for y in (~truth,truth)] for z in (~features,features)]
    return counts,[int(b > a) for a,b in counts]


def grade(features, truth, seen):
    _, labels = head(features, truth, seen)
    output = (MASK ^ features if labels[0] else 0) | (features if labels[1] else 0)
    return 64-(output^truth).bit_count()


def commissioning(case):
    truth = rule(case)
    return [[x,truth>>x&1] for x in range(0,64,9)]


def pilot_row(record):
    space = library(False)
    case,mode = record['case'], record['mode']
    truth = rule(case)
    norm = truth ^ (MASK if truth & 1 else 0)
    check(record['first']==commissioning(case), 'commissioning')
    known = sum(1<<x for x,_ in commissioning(case))
    check(len(record['probes'])==24, 'pilot size')
    pool = space
    loss = 0
    check(set(record['caps'])=={'16','32'},'pilot caps')
    for n in range(8,33):
        pool, loss = empirical(space,norm,known)
        if n in (16,32):
            if n==16:
                frozen = pool[0]
            out = record['caps'][str(n)]
            check(readback(out['locked_tree'])==frozen and readback(out['new_tree'])==pool[0], 'pilot tree')
            reference = empirical(space[:81],norm,known)[0][0]
            for k,m in {'frozen':reference, 'locked':frozen, 'pooled':pool[0], 'oracle':norm}.items():
                check(out[k]==grade(m,truth,known), 'pilot score '+k)
            check((out['compatible'],out['mistakes'])==(len(pool) if not loss else 0,loss), 'pilot solutions')
            check((out['words'],out['resets'],out['tokens'],out['replies'],out['units'])==
                  (n,n,n*10,n,12*n),'pilot costs')
        if n==32:
            break
        x, pre, y = record['probes'][n-8]
        free = [j for j in range(64) if not ((known >> j) & 1)]
        def balance(j):
            ones = sum((m >> j) & 1 for m in pool)
            return abs(len(pool)-2*ones)
        expected = min(free,key=balance) if mode=='information' else Random(23000+n).choice(free)
        check(x==expected and y==((truth>>x)&1), 'pilot transcript')
        check(pre==dict(classes=len(pool),errors=loss,first=pool[0],
                        forecasts=[sum((m >> x)&1 for m in pool),len(pool)]), 'pilot forecast')
        known |= 1 << x


def pilot():
    rows = json.loads(Path('work/screen.json').read_bytes())['rows']
    keys = [(i,mode) for i in range(16) for mode in ('blind','information')]
    check([(r['case'], r['mode']) for r in rows]==keys, 'pilot membership')
    for r in rows:
        pilot_row(r)
    result = {}
    for mode in ('blind','information'):
        group = [r['caps'] for r in rows if r['mode']==mode and r['case']>=2]
        result[mode] = {n: {s:sum(r[n][s] for r in group) for s in ['locked','pooled','frozen','oracle']}
                        for n in ['16','32']}
    result.update(queries=24*len(rows),paid=32*12*len(rows),classes=[len(library(v)) for v in [False,True]])
    return result


def encode(value):
    return json.dumps(value,separators=(',',':'),sort_keys=True).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source():
    inputs = ['work/'+s+'.py' for s in ('trial','document','teach','refit_child')]
    inputs += ['lab/'+s+'.py' for s in ('g2_live','graph','scoped','scoped_net')]
    return sha(encode({s:sha(Path(s).read_bytes()) for s in inputs}))


def layout(tree, kind):
    """Rebuild canonical D01 bytes from the selected topology. Allocate the
    duplicate read up front in the two edge interventions. No source imports.
    """
    redirect = kind in ('cut','sham')
    code = [['read',int(kind=='cut')]] if redirect else []
    def instr(*args):
        code.append(list(args))
        return len(code)-1

    inp,off,on = instr('input'),instr('constant',0),instr('constant',1)
    guards = {}
    links = {}
    def key(token):
        if token not in guards:
            guards[token] = instr('compare',inp,instr('constant',token))
        return guards[token]

    def load(index):
        if index not in links:
            base = 3*len(links)
            now,outer,older = [instr('read',base+i) for i in range(3)]
            links[index] = now
            activate,cancel = key(3+2*index),key(4+2*index)
            erased = instr('select',cancel,off,now)
            edit = instr('select',activate,on,erased)
            instr('write',base,instr('select',key(2),outer,edit))
            push = key(1)
            pop = instr('select',key(2),older,outer)
            instr('write',base+1,instr('select',push,now,pop))
            instr('write',base+2,instr('select',push,outer,older))
        return links[index]

    def node(t):
        if type(t) is int:
            first = not links
            sel = key(15)
            a,b = load(t),load((t+3)%6)
            return instr('select',sel,0 if first and redirect else a,b)
        op,left,right = t
        x,y = node(left),node(right)
        # compare left to right, then choose one of two sources
        a,b,c,d = {'^':(x,y,off,on),'|':(x,on,on,y),'&':(x,on,y,off),
                   '-':(y,off,x,off),'>':(x,off,y,off)}[op]
        return instr('select',instr('compare',a,b),c,d)

    out = node(tree)
    obj = dict(nodes=code,initial=[0]*(3*len(links)),out=out)
    check(len(code)<=256 and len(obj['initial'])<=32,'program size')
    return obj


def execute(vm,word):
    registers = vm['initial'].copy()
    for token in word:
        values = []
        previous = registers[:]
        for row in vm['nodes']:
            op = row[0]
            if op=='select':
                out = values[row[2] if values[row[1]] else row[3]]
            elif op=='compare':
                out = values[row[1]]==values[row[2]]
            elif op=='constant':
                out = row[1]
            elif op=='read':
                out = previous[row[1]]
            elif op=='write':
                registers[row[1]] = values[row[2]]
                out = None
            else:
                check(op=='input','opcode')
                out = token
            values.append(out)
    return values[vm['out']]


def fresh_word(x,other):
    rng = Random(410003*7913+x)
    marks = [3+2*((k+3*other)%6) for k in range(6) if x>>k&1]
    rng.shuffle(marks)
    return [1,3,4,*marks,1,*rng.choices(range(3,15),k=5),2,15+other]


def word(x,other):
    marks = [3+2*((k+3*other)%6) for k in range(6) if x>>k&1]
    return marks+[0]*(9-len(marks))+[15+other]


def outputs(vm,paid,test,truth,records):
    values = [execute(vm,w) for w,y in paid]
    fresh = [execute(vm,w) for w in test]
    total = sum(map(len,test))
    check(set(records)=={'16','32'}, 'caps')
    scores = []
    for cap in (16,32):
        item = records[str(cap)]
        check(item['graph']==sha(encode(vm)),'program hash')
        counts = [[0,0],[0,0]]
        for z,(_,y) in zip(values[:cap],paid[:cap]):
            counts[z][y] += 1
        labels = [int(y > x) for x,y in counts]
        check(item['count']==counts and item['head']==labels,'refit')
        bits = sum(labels[z]<<j for j,z in enumerate(fresh))
        check(item['bits']==bits,'runtime output')
        check(item['steps']==len(vm['nodes'])*(cap*10+total), 'runtime steps')
        scores.append(64-(bits^truth).bit_count())
    return scores


ARMS = ('information planner coverage random disagreement permanent live0 live100 live1000 '
        'live10000 flat narrow iterate scrambled one cut withhold invert blind').split()
INTERVENE = {'information','live1000','live10000'}


@lru_cache(None)
def spaces():
    full = library(True)
    mono = set(library(False))
    return {'full':full,'once':[m for m in full if m in mono],'library':full[:81]}


def as_float(x):
    import struct
    return struct.unpack('f',struct.pack('f',x))[0]


def beliefs(record,commissioning_rows):
    """Check forecasts, class work, membership and specific deterministic buyers
    without the trained investigator. Use documented order for ties.
    """
    arm = record['arm']
    flip = commissioning_rows[0][1]
    normalized = sum((y^flip)<<x for x,y in commissioning_rows)
    known = sum(1<<x for x,y in commissioning_rows)
    full = library(True)
    active = [i for i,h in enumerate(full) if h & known == normalized]
    work = dict(tested=len(full),rejected=len(full)-len(active),violations=0,forecast=0,reopen=0)
    reserve = []
    fixed = arm in ARMS[:6] or arm=='blind'
    forecasts = record['forecast']
    check(len(forecasts)==24,'forecast count')
    for n in range(8,33):
        if fixed:
            # reproduce the documented floor of 12 evenly spaced positions
            step = (len(active)-1)/11
            positions = [active[int(i*step)] for i in range(11)]+[active[-1]]
            available = list(dict.fromkeys(active[:4]+reserve+positions))
            kept = available[:8]
        if str(n) in record['snapshots']:
            selected = readback(record['snapshots'][str(n)])
            check(selected in {full[i] for i in active}, 'inconsistent selection')
            if fixed:
                check(selected==full[active[0]],'fixed selector')
            if n==16:
                check(len(active)==record['provenance']['consistent'],'support')
                slots = record['slots16']
                check(0<len(slots)<=8 and len(slots)==len(set(slots)) and set(slots)<=set(active)
                      and full[slots[0]]==selected,'slots')
                if fixed:
                    check(kept==slots, 'fixed slots')
        if n==32:
            break
        x,y = record['tape'][n-8]
        check(not known>>x&1,'repeat')
        free = [i for i in range(64) if not known>>i&1]
        def share(j, subset=active):
            return sum(full[i]>>j&1 for i in subset)/len(subset)
        if arm in ('information','permanent','disagreement'):
            def uncertainty(j):
                p = share(j,available if arm=='disagreement' else active)
                return as_float(min(p,1-p))
            check(x==max(free,key=uncertainty),'fixed purchase')
        elif arm=='coverage':
            check(x==max(free,key=lambda j:min((j^a).bit_count() for a in range(64)
                                            if known>>a&1)),'coverage purchase')
        elif arm=='random':
            import numpy as np
            draws = np.random.default_rng(23000+n).random(64)
            check(x==max(free,key=draws.__getitem__),'random purchase')
        p = as_float(share(x))
        expected = 0.5 if arm=='cut' else 1-p if flip else p
        check(abs(forecasts[n-8]-expected)<1e-7,'forecast')
        known |= 1<<x
        signal = y ^ flip ^ int(arm=='invert')
        normalized |= signal<<x
        if fixed:
            work['forecast'] += 64*(len(active)+len(kept))
        if arm=='withhold':
            continue
        pool = kept if arm=='permanent' else active
        survivors = [i for i in pool if (full[i]>>x&1)==signal]
        work['tested'] += len(pool)
        work['rejected'] += len(pool)-len(survivors)
        if fixed:
            reserve = [i for i in kept if (full[i]>>x&1)==signal]
            work['reopen'] += int(not reserve)
        if survivors:
            active = survivors
        elif arm=='permanent':
            work['violations'] += 1
            active = pool
        else:
            winners,error = empirical(full,normalized,known)
            work['violations'] += error
            work['tested'] += len(full)
            work['rejected'] += len(full)-len(winners)
            keep = set(winners)
            active = [i for i,h in enumerate(full) if h in keep]
    for k,v in work.items():
        if fixed or k not in ('forecast','reopen'):
            check(record['work'][k]==v, 'class work '+k)


def validate(record):
    arm,case = record['arm'],record['case']
    check(arm in ARMS and type(case) is int and 0<=case<16,'case')
    truth = rule(case)
    norm = truth ^ (MASK if case==1 else 0)
    check(record['code']==source(),'manifest')
    check(record['live_sha']==record['replay_sha'] and len(record['live_sha'])==64,'replay')
    initial = commissioning(case)
    tape = record['tape']
    check(len(tape)==24 and record['units']==12*(8+len(tape)), 'charges')
    for purchase in tape:
        check(type(purchase) is list and len(purchase)==2 and all(type(z) is int for z in purchase),
              'public event')
        x,y = purchase
        check(0<=x<64 and y==truth>>x&1,'reply')
    events = initial + tape
    check(len(set(x for x,y in events))==32,'repeat')
    paid = [(word(x,int(i>=8)),y) for i,(x,y) in enumerate(events)]
    other = set(Random(1099).sample(range(64),32))
    test = [fresh_word(x,int(x in other)) for x in range(64)]
    check(record['freeze']==record['snapshots']['16'],'freeze')
    check(set(record['snapshots'])=={'8','9','10','12','16','24','32'},'caps')
    beliefs(record,initial)
    seen = {n:sum(1 << x for x,y in events[:n]) for n in [8,9,10,12,16,24,32]}
    check(record['curve']=={str(n):grade(readback(record['snapshots'][str(n)]),truth,a)
                            for n,a in seen.items()},'curve')
    check(set(record['interventions'])==({'cut','sham','restore'} if arm in INTERVENE else set()),'missing control')
    programs = dict(live=record['deployment'],**record['interventions'])
    result = {}
    for key,logs in programs.items():
        vm = layout(record['freeze'],key)
        if key=='live':
            check(len(encode(vm))==record['bytes'],'bytes')
        result[key] = outputs(vm,paid,test,truth,logs)
    if arm in INTERVENE:
        check(programs['live']==programs['restore'] and result['live']==result['sham'],'restoration')
    def frozen(m):
        return [grade(m,truth,seen[n]) for n in (16,32)]
    result.update(base=frozen(ATOMS[0]),replay=frozen(readback(record['freeze'])))
    check(result['live']==result['replay'],'deployment mismatch')
    for name,space in spaces().items():
        options = empirical(space,norm,seen[16])[0]
        late = empirical(space,norm,seen[32])[0]
        result[name] = frozen(options[0])
        result[name+'32'] = [result[name][0],frozen(late[0])[1]]
        if name=='full':
            result['random'] = frozen(Random(401).choice(options))
            result['reverse'] = frozen(options[-1])
            check((norm in options)==record['provenance']['available'],'availability')
    full = library(True)
    slots = record['slots16']
    check((norm in {full[j] for j in slots})==record['provenance']['retained'],'retention')
    check((norm==readback(record['freeze']))==record['provenance']['chosen'],'selection')
    result['shared_first'] = frozen(full[min(slots)])
    result['reopen'] = [result['live'][0],record['curve']['32']]
    check(result==record['scores'],'scores')
    return result


def membership(rows):
    check([(r['arm'],r['case']) for r in rows]==[(arm,i) for arm in ARMS for i in range(16)],
          'membership')
    check(len({r['prior'] for r in rows if r['arm'] in ('live1000','one','cut','withhold','invert','blind')})==1,
          'paired prior')
    for arm in ARMS:
        group = [r for r in rows if r['arm']==arm]
        check(len({r['prior'] for r in group})==1,'prior')
        for i in range(2,16,2):
            a,b = group[i:i+2]
            check(a['snapshots']['8']==b['snapshots']['8'] and a['tape'][0][0]==b['tape'][0][0],
                  'twin opening')


def panel(rows):
    membership(rows)
    out = {}
    for r in rows:
        scores = validate(r)
        if r['case']>=2:
            group = out.setdefault(r['arm'],{key:[0,0] for key in scores})
            for key,s in scores.items():
                for j in range(2):
                    group[key][j] += s[j]
    return dict(results=out, units=len(rows), prices=sum(r['units'] for r in rows),
                programs=sum(1+len(r['interventions']) for r in rows), manifest=source())


def split():
    held = {rule(i) ^ (MASK if i==1 else 0) for i in range(16)}
    def draw(i):
        rng = Random(18236+i)
        for _ in range(10000):
            a,b,c = rng.sample(ATOMS,3)
            m = [a,a&b,a|b,a^b,(a^b)&c,(a|b)^c,(a&b)^c,(a&~b)|c][rng.randrange(8)]
            if m not in held and m & 0x8040201008040201 and (m%13<2)==(i>=1000000):
                return m
        raise ValueError('practice')
    train = [draw(i) for i in range(10000)]
    val = {draw(i+1000000) for i in range(96)}
    check(not (held & set(train) or held & val or set(train) & val),'split')
    return dict(practice=[len(set(train[:n])) for n in (100,1000,10000)],
                validation=len(val),development=len(held))


if __name__=='__main__':
    records = list(map(json.loads,Path('work/panel.jsonl').read_bytes().splitlines()))
    print(json.dumps(dict(pilot=pilot(),panel=panel(records),split=split()),sort_keys=True,indent=1))
