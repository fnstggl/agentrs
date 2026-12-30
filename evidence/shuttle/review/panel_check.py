"""Independent host, bank, selection, byte and grade audit for the routing pilot."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import argparse
import json
import numpy as np
from lab.graph import Program


CATEGORIES = ('keep','recode','plain','memory','load')
BUYERS = ('uniform','dispute','fixed','adaptive')
OPEN = ((0,(0,1,2,0)), (255,(0,1,2,0)))
BASE = tuple(tuple((s+i)%8 for i in range(8)) for s in (1,3,5))
KEYS = tuple(product(range(3),repeat=2))


def require(ok, purpose):
    if not ok:
        raise ValueError(purpose)


def rawhash(value):
    return sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, separators=(',',':'), sort_keys=True, allow_nan=False)


def digest(value):
    return rawhash(canonical(value).encode())


def same(a,b,purpose):
    require(canonical(a) == canonical(b), purpose)


def unpack(v):
    kind, maps, s, t, polarity = v
    require(len(maps)==3 and all(sorted(p)==list(range(8)) for p in maps), 'permutations')
    require(all(type(i) is int for p in maps for i in p), 'source types')
    require(all(type(i) is int for i in (s,t,polarity)) and polarity in (0,1), 'integer parameters')
    require((kind=='plain' and s==t==-1) or (kind=='memory' and s!=t and s in range(3)
            and t in range(3)) or (kind=='load' and s in range(3) and t in range(8)), 'mode')
    return (kind,tuple(map(tuple,maps)),s,t,polarity)


def device(group, category):
    rng = Random(194320+group)
    p = tuple(tuple(rng.sample(list(range(8)),8)) for _ in range(3))
    s,t = rng.sample([0,1,2],2)
    q, f = rng.randrange(8),rng.randrange(2)
    if category in ('keep','recode'):
        return 'plain',BASE,-1,-1,int(category=='recode')
    if category == 'plain':
        return 'plain',p,-1,-1,f
    return category,p,s,(t if category=='memory' else q),f


def stream(seed,n,width):
    r = Random(seed)
    return [(r.randrange(256),
             tuple(r.choice((0,1,2)) for _ in range(width))) for _ in range(n)]


def raw_reply(spec,u,w):
    kind, maps, special, t, f = spec
    bits = [u>>j&1 for j in range(8)]
    latch = 0
    out = []
    for key in w:
        row = maps[key]
        if key == special and (latch if kind == 'memory' else bits[t]):
            dst = [0]*8
            for i,j in enumerate(row):
                dst[j] = bits[i]
            bits = dst
        else:
            bits = [bits[j] for j in row]
        latch ^= int(kind == 'memory' and key == t)
        out.append(bits[0]^f)
    return tuple(out)


@lru_cache(8192)
def forward(order):
    state = np.arange(256,dtype=np.uint16)
    p = sum(((state >> j)&1) << i for i,j in enumerate(order))
    backward = np.empty_like(p)
    backward[p] = state
    return p,backward


@lru_cache(512)
def transition(spec):
    mode, orders, s,t,_ = spec
    states = np.arange(256*(1+(mode=='memory')),dtype=np.uint16)
    old = states % 256
    dest = []
    for b,p in enumerate(orders):
        f,r = forward(p)
        nxt = f[old]
        if b == s:
            use = ((states >> (8 if mode=='memory' else t)) & 1).astype(bool)
            nxt[use] = r[old[use]]
        if mode == 'memory':
            nxt += (states & 256) ^ (256*int(b==t))
        dest.append(nxt)
    return np.column_stack(dest)


def batch(data):
    return (np.array([m for m,w in data],dtype=np.intp),
            np.array([w for m,w in data],dtype=np.intp).T.copy())


def walk(trans, questions):
    state, controls = questions
    result = []
    for press in controls:
        state = trans[state,press]
        result.append(state&1)
    return np.array(result,dtype=np.uint8).T.copy()


PROXY = batch(stream(494320,1024,12))


def select(rows, models, stats):
    base = ('plain',BASE,-1,-1,rows[0][2][0])
    measured = all(raw_reply(base,u,w)==y for u,w,y in rows)
    require(measured == stats['base'], 'installation compatibility')
    require(not measured or base in models, 'missing compatible installation')
    result = dict(installation=base,first=base,uniform=base,weighted=base,plain=base)
    plain = next((m for m in models if m[0]=='plain'),None)
    require(stats['plain_found']==(plain is not None), 'plain availability')
    require(stats['proxy_events']==len(models)*1024*12, 'proxy cost')
    if not models:
        require(stats['fallback'], 'missing fallback')
        return result
    bits = np.stack([walk(transition(m),PROXY)[:,-1]^m[-1] for m in models])
    require(stats['proxy']==rawhash(bits.tobytes()), 'proxy digest')
    vectors = [int.from_bytes(b,'little') for b in np.packbits(bits,axis=1)]
    weights = [{'plain':24,'memory':4,'load':1}[m[0]] for m in models]
    def medoid(mass):
        def loss(v):
            return sum(k*(u^v).bit_count() for k,u in zip(mass,vectors,strict=True))
        val = {v:loss(v) for v in set(vectors)}
        return models[min(range(len(models)),key=lambda i:val[vectors[i]])]
    plain_choice = plain if plain else base
    horizontal, weighted = medoid([1]*len(models)), medoid(weights)
    if not measured:
        result.update(first=models[0],plain=plain_choice,uniform=horizontal,weighted=weighted)
    return result


def compile_bytes(m):
    """Rebuild the node list with interning and simultaneous delayed writes."""
    mode, p, s, t, _ = m
    nodes, ids = [], {}
    def add(op,*args):
        key = (op,*args)
        if op=='write' or key not in ids:
            ids[key] = len(nodes)
            nodes.append(key)
        return ids[key]
    def mux(test,a,b):
        return add('select',test,a,b)
    x = add('input')
    zero,one = add('constant',0),add('constant',1)
    down = [add('compare',x,add('constant',b)) for b in range(3)]
    load = add('compare',add('gather',x,(0,0,0,1,1)),one)
    incoming = add('gather',x,(0,0,0,0,1))
    old = [add('read',i) for i in range(8)]
    if mode=='memory':
        memory = add('read',8)
        gate = add('compare',memory,one)
        add('write',8,mux(down[t],mux(gate,zero,one),memory))
    elif mode=='load':
        gate = add('compare',old[t],one)
    for i in range(8):
        a = [old[order[i]] for order in p]
        if s >= 0:
            a[s] = mux(gate,old[p[s].index(i)],a[s])
        motion = mux(down[0],a[0],mux(down[1],a[1],a[2]))
        result = mux(load,incoming if i==7 else old[i+1],motion)
        add('write',i,result)
        if i==0:
            output = result
    return canonical(dict(nodes=nodes,initial=[0]*(8+(mode=='memory')),out=output))


@lru_cache(512)
def execute(raw):
    """Evaluate every binary state and every input symbol in one vector batch."""
    vm = Program.load(raw)
    require(vm.dump()==raw and not any(vm.initial) and len(vm.initial) in (8,9), 'graph framing')
    state = np.repeat(np.arange(1<<len(vm.initial),dtype=np.int64),5)
    event = np.arange(len(state)) % 5
    v = []
    dest = np.zeros_like(state)
    for op,*a in vm.ops:
        if op=='input':
            y = event
        elif op=='read':
            y = (state>>a[0])&1
        elif op=='constant':
            y = a[0]
        elif op=='compare':
            y = v[a[0]] == v[a[1]]
        elif op=='gather':
            y = np.asarray(a[1])[v[a[0]]]
        elif op=='select':
            y = np.where(v[a[0]],v[a[1]],v[a[2]])
        elif op=='write':
            dest += v[a[1]]<<a[0]
            y = None
        else:
            raise ValueError('unexpected graph opcode')
        v.append(y)
    require(np.array_equal(dest & 1, v[vm.out]), 'output index')
    has_load = (event>=3)
    shifted = (state&256) + ((state&255)>>1) + (event==4)*128
    require(np.array_equal(dest[has_load],shifted[has_load]), 'serial loading transition')
    table = dest.reshape((-1,5))[:,:3]
    # Compare to one full execution of the ordinary graph interpreter as well.
    frame = tuple(3+((137>>j)&1) for j in range(8)) + (0,2,1,0)
    q = 137
    expected = []
    for b in frame[8:]:
        q = table[q,b]
        expected.append(int(q&1))
    require(vm.run(frame)[8:]==expected, 'interpreter')
    return table


@lru_cache(1024)
def difference(left, right):
    a,b = transition(left).tolist(),transition(right).tolist()
    roots = [(u,u,u,()) for u in range(256)]
    seen = {(u,u) for u in range(256)}
    for x,y,u,history in roots:
        for k in range(3):
            z,w = a[x][k],b[y][k]
            if ((z^w)&1) != (left[4]^right[4]):
                return u,history+(k,)
            if (z,w) not in seen:
                seen.add((z,w))
                roots.append((z,w,u,history+(k,)))
    return None


def calibration(group):
    installed = {k:device(group,k) for k in CATEGORIES}
    programs = {}
    for k,spec in installed.items():
        raw = compile_bytes(spec)
        tr = execute(raw)
        require(np.array_equal(tr,transition(spec)), 'reference dynamics')
        programs[k] = dict(cells=8+int(len(tr)==512),nodes=len(json.loads(raw)['nodes']),
                           size=len(raw),digest=rawhash(raw.encode()),checked=len(tr)*3)
    witnesses = {}
    for a,b in [('plain','memory'),('plain','load'),('memory','load')]:
        w = difference(installed[a],installed[b])
        cert = None
        if w:
            m,q = w
            cmd = q+(0,)*max(0,4-len(q))
            cert = dict(mask=m,steps=cmd,at=len(q),left=raw_reply(installed[a],m,cmd),
                        right=raw_reply(installed[b],m,cmd))
        witnesses[a+'-'+b] = cert
    return dict(programs=programs,witnesses=witnesses)


def grade(raw, rule, paid, truth, goals):
    relation = execute(raw)
    require(np.array_equal(relation,transition(rule)), 'deployed dynamics')
    data = [(u,w) for u,w,y in paid]
    body = walk(relation,batch(data))
    observed = np.array([y for u,w,y in paid],dtype=np.uint8)
    head = [int(2*int(observed[body==b].sum()) > int((body==b).sum())) for b in (0,1)]
    pred = np.array(head,dtype=np.uint8)[walk(relation,batch(goals))]
    answers = np.array([raw_reply(truth,*q) for q in goals])
    hit = pred==answers
    if head[0]==head[1]:
        witness = (255 if head[0]==truth[4] else 0,(0,))
    else:
        witness = difference(truth,(*rule[:-1],head[0]))
    if witness:
        m,w = witness
        expected = raw_reply(truth,m,w)[-1]
        actual = head[int(walk(relation,batch([witness]))[0,-1])]
        require(expected!=actual, 'separating witness')
    return dict(head=head,train=int((np.array(head)[body]==observed).sum()),
                exact=witness is None,first=witness,hits=int(hit[:,-1].sum()),
                whole=int(hit.all(axis=1).sum()),outputs=rawhash(pred.tobytes()),
                final=''.join(str(y) for y in pred[:,-1]))


@lru_cache(1024)
def balanced(deck):
    groups = {}
    for i in range(8):
        signature = tuple((u>>i)&1 for u in deck)
        groups[signature] = groups.get(signature,0) | (1<<i)
    return [u for u in range(256) if u.bit_count()==4 and
            all(m.bit_count()==1 or (m&u).bit_count()*2==m.bit_count() for m in groups.values())]


def fixed():
    rng = Random('shuttle ordered pairs')
    offer = []
    for lap,gap,x in product(range(3),repeat=3):
        y = (x+gap)%3
        z = (x+2*gap+lap)%3
        word = (x,y,z,(x+1)%3)
        prefix = word[:2] if lap else word[:1]
        prior = tuple(m for m,w in offer if w[:len(prefix)]==prefix)
        offer.append((rng.choice(balanced(prior)),word))
    for x in range(3):
        offer.append((rng.choice(balanced(())),(x,(x+1)%3,(x+2)%3,x)))
    return offer


def menu(rows):
    prior = [(m,w) for m,w,y in rows[2:]]
    cuts = {p:tuple(m for m,w in prior if w[:2]==p) for p in KEYS}
    depth = min(map(len,cuts.values()))
    paid = set(prior)
    return [(m,q+t) for q,deck in cuts.items() if len(deck)==depth for t in KEYS
            for m in balanced(deck) if (m,q+t) not in paid]


def read_rows(record):
    return [(u,tuple(w),tuple(y)) for u,w,y in record['rows']]


def acquisition(record, engine, rows, buyer, group, truth, counts):
    require(record['kind']==engine and record['fresh']==(32 if engine=='sat' else 0), 'charges')
    require(len(rows)==32 and set(record['fit'])=={'16','32'}, 'prefix bounds')
    uniform = stream(394320+group,30,4)
    design = fixed()
    for i, ((m,w,y), action) in enumerate(zip(rows,record['actions'],strict=True)):
        require(type(m) is int and m in range(256) and len(w)==len(y)==4 and
                all(type(c) is int and c in range(3) for c in w), 'port')
        same(raw_reply(truth,m,w), y, 'host')
        stamp = action['forecast']
        require(action['pre']==digest([m,w,stamp]), 'action hash')
        if engine=='factor':
            require(not stamp,'reused buys')
            continue
        if i<2:
            expected = OPEN[i]
        elif buyer=='uniform':
            expected = uniform[i-2]
        elif buyer=='fixed' or (buyer=='adaptive' and i<11):
            expected = design[i-2]
        elif buyer=='dispute':
            size = stamp['n']
            require(stamp['cost']['rows']==i and size==sum(stamp['votes']), 'disagreement coverage')
            score = size**2 - sum(v*v for v in stamp['votes'])
            require(stamp['disagreement']==score and stamp['events']==size*4*20736, 'forecast work')
            require(score>0 or (m,w)==uniform[i-2], 'uniform fallback')
            counts['disputes'] += int(score>0)
            counts['uniform_fallback'] += int(score==0)
            continue
        else:
            possible = menu(rows[:i])
            require((m,w) in possible, 'adaptive offer')
            if 'votes' in stamp:
                require(len(possible)==stamp['candidates'] and sum(stamp['votes'])==64
                        and stamp['sampled']==2048 and stamp['retained']==64, 'adaptive forecast')
            else:
                require(stamp['blocks']==0 and possible[0]==(m,w), 'empty adaptive fallback')
            continue
        require(not stamp and (m,w)==expected, 'fixed or uniform schedule')
    counts['paid_runs'] += record['fresh']


def verify_prefix(saved, engine, paid, truth, totals):
    models = [unpack(s) for s in saved['models']]
    s = saved['stats']
    work = s['cost']
    require(len(set(models))==len(models)==s['n'] and s['bank']==digest(models), 'bank')
    same(s['kinds'],Counter(m[0] for m in models),'model tally')
    require(0<=work['models']<=128 and work['models']<=len(models)<=work['models']+1, 'model cap')
    if len(models)!=work['models']:
        require(s['base'] and models[-1][1]==BASE and not work['complete'], 'extra installation')
    if engine=='sat':
        require(work['rows']==len(paid) and work['count']==128 and
                work['conflicts']<=work['budget']==50000 and
                work['unique']==(work['complete'] and len(models)==1), 'sat caps')
        require(work['complete']==(work['stop']=='exhausted'), 'sat termination')
    else:
        require(work['work']==work['unary']+work['pairs']+work['triples']<=6000000 and
                work['conditions']+work['moves']==work['steps'] and
                work['branches']<=work['branch_limit']==2048, 'factor caps')
        require(work['complete']==(work['stop']=='complete'), 'factor termination')
    require(work['stop']!='count' or work['models']==128, 'premature stop')
    require(not work['complete'] or truth in models, 'missing true mechanism')
    for spec in models:
        require(all(raw_reply(spec,u,w)==y for u,w,y in paid), 'candidate fit')
    rules = select(paid,models,s)
    raw = {tag:compile_bytes(rule) for tag,rule in rules.items()}
    arms = {tag:rawhash(code.encode()) for tag,code in raw.items()}
    same(arms,saved['arms'],'selection')
    require(set(arms.values())==set(saved['pool']), 'selected bodies')
    for tag,name in arms.items():
        item = saved['pool'][name]
        require(unpack(item['rule'])==rules[tag] and item['raw']==raw[tag], 'compiled program')
    totals.update(models=len(models),complete=int(work['complete']), included=int(truth in models),
                  unique=int(work['complete'] and len(models)==1), absent_plain=int(not s['plain_found']),
                  cost=work['conflicts'] if engine=='sat' else work['work'])
    return set(models), dict(inclusion=truth in models,stats=s,arms=arms,early=digest(saved),pool={})


def audit(run, results):
    reference = json.loads(Path('shuttle/calibration.json').read_bytes())
    same({i:calibration(i) for i in range(8)},reference,'reference calibration')
    prefixes = {e:{str(n):Counter() for n in (16,32)} for e in ('sat','factor')}
    overview = Counter()
    heads = Counter()
    changed = {e:{b:Counter() for b in BUYERS} for e in prefixes}
    verified = []
    for group, kind, buyer in product(range(8), CATEGORIES, BUYERS):
        truth = device(group,kind)
        exams = stream(294320+group,128,12)
        banks = {}
        for engine in ('sat','factor'):
            filename = f'{group}-{kind}-{buyer}-{engine}.json'
            record, fees = json.loads((run/filename).read_bytes())
            grades, elapsed = json.loads((results/filename).read_bytes())
            require(min(fees['cpu'],fees['wall'],fees['peak_kib'],elapsed)>0, 'recorded resources')
            rows = read_rows(record)
            if engine=='sat':
                paid = rows
            else:
                same(rows,paid,'paid replay')
            acquisition(record,engine,rows,buyer,group,truth,overview)
            out = dict(transcript=digest(rows),forecast=digest(record['actions']))
            for n in (16,32):
                fit = record['fit'][str(n)]
                members,stage = verify_prefix(fit,engine,rows[:n],truth,prefixes[engine][str(n)])
                complete = fit['stats']['cost']['complete']
                if engine=='sat':
                    banks[n] = members,complete
                else:
                    first,solved = banks[n]
                    require((not solved or members<=first) and (not complete or first<=members), 'support disagreement')
                    overview[f'complete_both_{n}'] += int(complete and solved)
                    overview[f'complete_discrepancy_{n}'] += int(complete!=solved)
                for name, artifact in fit['pool'].items():
                    rule = unpack(artifact['rule'])
                    scores = {}
                    for cap in ((16,32) if n==16 else (32,)):
                        score = grade(artifact['raw'],rule,rows[:cap],truth,exams)
                        if n==cap:
                            same(artifact['head'],score['head'],'original head')
                        scores[str(cap)] = score
                        overview['body_scores'] += 1
                    stage['pool'][name] = scores
                if n==16:
                    for tag,name in stage['arms'].items():
                        entry = stage['pool'][name]
                        heads[tag] += int(entry['16']['head']!=entry['32']['head'])
                if kind in ('memory','load'):
                    for cap,score in stage['pool'][stage['arms']['weighted']].items():
                        prefix = f'{n}-{cap}'
                        changed[engine][buyer][prefix+'_hits'] += score['hits']
                        changed[engine][buyer][prefix+'_whole'] += score['whole']
                        changed[engine][buyer][prefix+'_exact'] += int(score['exact'])
                out[str(n)] = stage
            same(out, grades, filename)
            verified.append([filename,digest(record),digest(out)])
    return dict(records=len(verified),files=digest(verified),overview=overview,profiles=prefixes,
                changed_heads=heads,
                changed_weighted=changed)


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('pilot',type=Path)
    arg.add_argument('scores',type=Path)
    options = arg.parse_args()
    print(json.dumps(audit(options.pilot,options.scores), sort_keys=True, indent=2))
