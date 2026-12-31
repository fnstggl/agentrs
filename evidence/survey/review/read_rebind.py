"""Read the four-selector transfer archives with Python and NumPy only."""
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
import sys

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np

LAWS = ('Flat', 'Flip', 'Key', 'Lag', 'Run')
ARMS = ('deleted', 'intact', 'wrong', 'misleading', 'restored')
PRICES = (4, 8, 16)
FIRST = 472400
DELTAS = ((0,1), (1,0), (0,-1), (-1,0), (0,0))
LAG = [1,1,1,1]
RUN = [0,1,1,0]


def require(v, msg):
    if not v:
        raise ValueError(msg)


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(x):
    return sha256(x if isinstance(x,bytes) else canonical(x)).hexdigest()


def load(root, label, first):
    rows = json.loads(gzip.decompress((root / (label+'.json.gz')).read_bytes()))
    keys = list(product(range(first, first+8), LAWS))
    require([(d['g'],d['k']) for d in rows] == keys, label+' membership')
    return dict(zip(keys, rows))


def bill(n):
    return dict(actions=n*15, launches=n, moves=n*12, orders=n, replies=n*12, requests=n, resets=n)


def meter(row, cap):
    require(set(row) == {'cpu','wall','kib'} and all(math.isfinite(z) and z>=0 for z in row.values())
            and row['kib'] > 0, 'meter')
    return row['kib'] <= 524288 and row['cpu'] <= cap


def totals(rows):
    return dict(cpu=math.fsum(t['cpu'] for t in rows), wall=math.fsum(t['wall'] for t in rows),
                kib=max(t['kib'] for t in rows))


def check_total(actual, *parts):
    require(all(math.isclose(actual[k], z, abs_tol=1.e-10, rel_tol=1.e-12)
                for k,z in totals(parts).items()), 'cost sum')


@lru_cache(None)
def surface(g):
    r = np.random.default_rng(g)
    a = r.standard_normal((24,24))
    # Convolution normalization cancels at the zero threshold.
    for axis in range(2):
        a = sum(math.exp(-i*i/4.5)*np.roll(a, i, axis) for i in range(-6,7))
    return a >= 0, int(r.integers(4)), int(r.choice([1,-1]))


def observed(g, k, words, rotated=True):
    t = (1+g%3) if rotated else 0
    mat, key, _ = surface(g)
    orientation = {'Flat':1, 'Flip':-1}.get(k, surface(g-20000*int(rotated))[2])
    if rotated:
        orientation *= -1
    # Transform the observer and commands before indexing the physical surface.
    out = []
    for start, *steps in words:
        i,j = divmod(start,24)
        for _ in range(t):
            i,j = j,-i
        if rotated:
            i,j = (i+7)%24, (j+11)%24
        cells = [mat[i,j]]
        row = []
        prev = None
        for d in steps:
            if prev != d:
                anchor = cells[-1]
            prev = d
            m = 4 if d==4 else (d+t)%4
            u,v = DELTAS[m]
            i,j = (i+u)%24, (j+v)%24
            value = mat[i,j]
            changed = False
            if k == 'Lag':
                changed = value != cells[-2 if len(cells)>1 else 0]
            if k == 'Run':
                changed = value != anchor
            if k == 'Key':
                changed = m == key
            cells.append(value)
            row.append(orientation*(1+int(changed)))
        out.append(row)
    return out


def schedule():
    words = [[s]+[4]*12 for s in (0,300)]
    words += [[24*r]+[d]*12 for r,d in zip((0,12,6,18,3,15), [0,2]*3)]
    rng = np.random.default_rng(455091)
    for _ in range(8):
        words.append([int(rng.integers(576)), *rng.integers(4, size=12).tolist()])
    return words


@lru_cache(None)
def targets(g):
    rng = np.random.default_rng(g+100000)
    data = []
    for a in range(128):
        w = [int(rng.integers(576))]
        if a<64:
            w += rng.integers(4, size=24).tolist()
        else:
            w.append(int(rng.integers(4)))
            while len(w)<25:
                w.append(w[-1] if rng.random()<.75 else int(rng.integers(4)))
        data.append(w)
    return data


def refs(code, repeats):
    mem = 0
    for t,b in enumerate(repeats):
        yield mem if code[b] else t
        mem = (mem,t,t+1)[code[2+b]]


def language():
    # Enumerate repeat strings. A product of two memories and a prior has
    # only five equality partitions after the first step.
    distinct = {}
    words = [(0,)+w for w in product((0,1), repeat=6)]
    for c in product(range(2),range(2),range(3),range(3)):
        signature = tuple(tuple(refs(c,w)) for w in words)
        distinct.setdefault(signature,c)
    require(len(distinct)==25, 'grammar quotient')
    return tuple(distinct.values())


CODES = language()


def advance(p, d):
    i,j = divmod(p,24)
    u,v = DELTAS[d]
    return 24*((i+u)%24)+(j+v)%24


MOVE = [advance(i,d) for i in range(576) for d in range(5)]
LIFT = canonical(MOVE).decode()


def pairs(word, code):
    trail = [word[0]]
    for d in word[1:]:
        trail.append(advance(trail[-1], d))
    repeat = [a==b for a,b in zip([4]+word[1:-1],word[1:])]
    return [(trail[t+1],trail[j]) for t,j in enumerate(refs(code,repeat))]


def constraints(code, words, y):
    # Signed union-find. The least address is positive in its own coordinate.
    parent, phase = {}, {}
    def root(a):
        if a not in parent:
            parent[a],phase[a] = a,1
        s = 1
        while parent[a]!=a:
            s *= phase[a]
            a = parent[a]
        return a,s
    for word,row in zip(words[2:],y[2:]):
        for (p,q),z in zip(pairs(word,code),row):
            a,u = root(p)
            b,v = root(q)
            sign = u*v*(1 if abs(z)==1 else -1)
            if a==b and sign<0:
                return None
            if a!=b:
                parent[max(a,b)] = min(a,b)
                phase[max(a,b)] = sign
    ix = sorted(parent)
    entries = [root(a) for a in ix]
    components = sorted(set(a for a,s in entries))
    b = np.zeros((len(ix),len(components)))
    for j,(a,s) in enumerate(entries):
        b[j,components.index(a)] = s
    return ix,b


@lru_cache(1)
def covariance():
    # Dot products of translated separable filter rows, then sign correlation.
    u = np.minimum(np.arange(24),24-np.arange(24))
    w = np.exp(-u*u/4.5)*(u<=6)
    c = np.array([sum(w[i]*w[(i+j)%24] for i in range(24)) for j in range(24)])
    c /= c[0]
    a,b = np.divmod(np.arange(576),24)
    return np.arcsin(c[np.subtract.outer(a,a)]*c[np.subtract.outer(b,b)])*(2/np.pi)


@lru_cache(None)
def configurations(m):
    require(1<=m<=14, 'orientation size')
    bits = np.arange(1<<(m-1))[:,None] >> np.arange(m-1,-1,-1)
    return (1.-2.*(bits & 1))


def fit(words, y, stats):
    size = len(words)
    measured = np.abs(y)
    if np.all(measured==1):
        return -1, {}
    for d in range(4):
        if np.array_equal(1+(np.array(words)[:,1:]==d), measured):
            return d, {}
    k = covariance()
    bank = {}
    cache = {}
    for code in CODES:
        r = constraints(code, words, y)
        if r is None:
            continue
        ix,b = r
        stats['candidate_codes'] += 1
        key = tuple(ix), b.tobytes()
        if key not in cache:
            solved = np.linalg.solve(k[np.ix_(ix,ix)], b)
            gram = b.T @ solved
            n = b.shape[1]
            # Reproduce the specified finite search and challenge it by full enumeration.
            rng = np.random.default_rng(46500+size*3)
            trials = rng.choice([-1.,1.], (32,n))
            trials[0] = 1.
            trials[1] = np.where(np.linalg.eigh(gram)[1][:,0]<0,-1.,1.)
            for _ in range(24):
                old = trials.copy()
                for j in rng.permutation(n):
                    descent = trials[:,j]*(trials @ gram[:,j])-gram[j,j]
                    trials[descent>1.e-10,j] *= -1
                if np.array_equal(old,trials):
                    break
            v = trials * trials[:,0,None]
            energy = np.einsum('ij,ij->i',v,v@gram)
            i = int(energy.argmin())
            exact = configurations(n)
            best = np.einsum('ij,ij->i',exact,exact@gram).min()
            stats['orientation_banks'] += 1
            stats['orientations_checked'] += len(exact)
            stats['max_components'] = max(stats['max_components'], n)
            stats['above_global_min_1e-8'] += int(energy[i]-best > 1.e-8)
            field = k[:,ix] @ solved @ v[i]
            cache[key] = (float(energy[i]), field)
        bank[code] = cache[key]
    require(bank, 'no feasible reference')
    return None,bank


def program(graph, control, code, field):
    # Validate all operand addresses, including paths never visited by the goals.
    raw = graph['raw'].replace('@move@', LIFT).encode()
    vm = json.loads(raw)
    require(raw==canonical(vm) and digest(raw)==graph['sha'], 'artifact')
    ops = vm['nodes']
    if control is not None:
        want = [['input'],['constant',1]]
        if control>=0:
            want += [['constant',2]]
            if control not in (1,2):
                want += [['constant',control]]
            want += [['compare',0,control if control in (1,2) else 3], ['select',len(want),2,1]]
        state = []
    else:
        a,b,c,d = code
        r = (15,16)
        u = (16,15,14)
        state = [0,0,0,0,4]
        want = [
            ['input'],['read',0],['constant',0],['compare',1,2],['constant',1],
            ['write',0,4],['constant',4],['select',3,6,0],['read',1],['affine',8,5,0],
            ['combine',9,7],['gather',10,MOVE],['select',3,0,11],['write',1,12],
            ['gather',12,(field>0).astype(int).tolist()],['read',2],['read',3],
            ['write',2,14],['read',4],['compare',18,7],['write',4,7],
            ['select',19,r[b],r[a]],['affine',u[d],1,0],['select',19,22,u[c]],
            ['select',3,14,23],['write',3,24],['compare',14,21],['constant',2],['select',26,4,27]]
    require(raw==canonical(dict(initial=state,nodes=want,out=len(want)-1)), 'selector or field')
    require(graph['raw'].encode()==raw.replace(LIFT.encode(),b'@move@'), 'packing')
    units = len(ops)+sum(len(o[2]) for o in ops if o[0]=='gather')
    require((len(ops), len(state),units)==tuple(graph[z] for z in ('nodes','cells','units')), 'capacity')
    return vm


def run(vm, words):
    # The write buffer is distinct from the state at the start of the clock.
    q = list(vm['initial'])
    output = []
    for inputs in np.array(words).T:
        nxt = q.copy()
        a = []
        for op,*b in vm['nodes']:
            if op=='input':
                z = inputs
            elif op=='read':
                z = q[b[0]]
            elif op=='constant':
                z = b[0]
            elif op=='compare':
                z = np.equal(a[b[0]],a[b[1]])
            elif op=='write':
                z = nxt[b[0]] = a[b[1]]
            elif op=='select':
                z = np.where(a[b[0]],a[b[1]],a[b[2]])
            elif op=='combine':
                z = a[b[0]]+a[b[1]]
            elif op=='affine':
                z = a[b[0]]*b[1]+b[2]
            elif op=='gather':
                p = a[b[0]]
                require(np.min(p)>=0 and np.max(p)<len(b[1]), 'out of bounds')
                z = np.asarray(b[1])[p]
            else:
                raise ValueError(op)
            a.append(z)
        output.append(np.broadcast_to(a[vm['out']],inputs.shape))
        q = nxt
    return np.asarray(output[1:],np.int8).T


def grade(train, forecast, paid, goal, ok):
    y = np.asarray(paid)
    sign = max((1,-1),key=lambda s:np.sum(y==s*train))
    target = np.asarray(goal)
    predicted = sign*forecast
    match = predicted==target
    hit = int(match.sum())*ok
    conf = [[int(((forecast==a)&(np.abs(target)==b)).sum()) for b in (1,2)] for a in (1,2)]
    require(sum(map(sum,conf))==3072 and match.shape==(128,24), 'prediction domain')
    return dict(ok=ok,head=sign,hits=hit,q=hit/3072,iid=int(match[:64].sum())*ok,
                persistence=int(match[64:].sum())*ok,whole=int(match.all(1).sum())*ok,
                inverse=int((-predicted==target).sum())*ok,paid_wrong=int((sign*train!=y).sum()),
                head_floor=sum(min(row) for row in conf),confusion=conf,
                training=digest(train.tobytes()),raw=digest(forecast.tobytes()),
                prediction=digest(predicted.tobytes()))


def messages(actual, other, k):
    for p in (actual,other):
        if p is not None:
            require(type(p) is list and all(type(i) is int for i in p) and tuple(p) in CODES, 'packet')
    return dict(deleted=None,intact=actual,wrong=None if actual is None else RUN if k=='Lag' else LAG,
                misleading=other, restored=actual)


def training(root, costs):
    groups = json.loads(gzip.decompress((root/'training-live.json.gz').read_bytes()))
    require([v['group'] for v in groups]==list(range(8)), 'training groups')
    for v in groups:
        require(v['kind']=='live' and [r['block'] for r in v['records']]==list(range(100)), 'blocks')
        for r in v['records']:
            e = r['experience']
            require(e['count']==100 and e['price']==bill(3200), 'training actions')
            costs['practice'].append(e['cost'])
            costs['training'].append(r['train'])
    return [v['hashes']['10000'] for v in groups]


def identify(donors, tapes, sent, seals, costs):
    for (g,k),d in donors.items():
        t = tapes[g,k]
        x,y = t['x'],t['y']
        require(len(x)==32 and x[:2]==schedule()[:2] and t['prices']=={str(i):bill(i) for i in (16,32)},
                'donor acquisition')
        require(all(len(w)==13 and 0<=w[0]<576 and set(w[1:])<=set(range(4)) for w in x[2:]),'orders')
        require(y==observed(g,k,x,False) and d['sha']==t['sha']==digest([x,y]), 'donor replies')
        trace = d['log']['16']
        require(trace['prefix']==digest([x[:16],y[:16]]), 'donor lock')
        arm = d['arms']['live']
        packet = arm['spec'].get('code')
        raw = arm['raw'].encode()
        vm = json.loads(raw)
        require(raw==canonical(vm) and digest(raw)==arm['sha'], 'donor graph')
        if packet is not None:
            net = trace['net']['live']
            i = int(np.argmin(net['loss']))
            require(net['hash']==seals[g-FIRST+20000] and i==trace['choices']['live'], 'donor choice')
            field = np.unpackbits(np.frombuffer(bytes.fromhex(net['fill'][i]),np.uint8)).tolist()
            require(arm['spec']==dict(kind='program',field=field,code=trace['candidates'][i]['code']),
                    'donor source')
            require([o[2] for o in vm['nodes'] if o[0]=='gather']==[MOVE,field], 'donor binding')
            # The archived donors have one of two effective tails. Check the live
            # read and memory lines too, even when paid words hide the rule.
            lag = [['select',3,15,16],['write',3,19],['compare',15,17],
                   ['constant',2],['select',21,4,22]]
            run_tail = [['read',4],['compare',19,7],['select',20,17,16],
                        ['select',3,15,21],['write',3,22],['compare',15,21],
                        ['constant',2],['select',24,4,25]]
            require(packet in (LAG,RUN) and vm['nodes'][19:]==(lag if packet==LAG else run_tail)
                    and vm['out']==len(vm['nodes'])-1, 'donor reference')
            check_total(arm['fit'],trace['common'],net['load'],net['cost'])
        else:
            require(arm['spec']==trace['control'] and arm['fit']==trace['common'], 'simple donor')
        require(np.array_equal(run(vm,x[:16]),np.abs(y[:16])), 'paid donor predictions')
        check_total(arm['cost'],arm['fit'],arm['emission'])
        other = donors[g,'Run' if k=='Lag' else 'Lag']['arms']['live']['spec'].get('code')
        a = messages(packet,other,k)
        wire = {m:len(canonical(p)) if p is not None else 0 for m,p in a.items()}
        row = sent[g+20000,k]
        expected = dict(g=g+20000,k=k,admission=row['admission'],charge=arm['cost'],
                        donor=arm['sha'],arms=a,wire_bytes=wire)
        require(canonical(row)==canonical(expected),'outgoing fragment')
        require(meter(arm['cost'],5) and meter(t['cost'],10), 'donor cap')
        costs['donor_buyer_32'].append(t['cost'])
        costs['donor_fit16_with_emission'].append(arm['cost'])
        costs['admission'].append(row['admission'])


def bind(out, packet, control, bank):
    v = out['info']
    if control is not None:
        require(v==dict(selected=None,used=False,offers=0), 'control info')
        return program(out,control,None,None)
    codes = list(bank)
    scores = [bank[c][0] for c in codes]
    require(v['offers']==len(bank) and v['candidates']==list(map(list,codes)), 'candidate set')
    require(len(v['weights'])==len(scores) and np.allclose(v['weights'],scores,rtol=0.,atol=1.e-8),
            'computed energies')
    valid = packet is not None and tuple(packet) in bank
    chosen = tuple(packet) if valid else codes[int(np.argmin(scores))]
    require(v['used'] is valid and list(chosen)==v['selected'], 'binding choice')
    return program(out,None,chosen,bank[chosen][1])


def audit(root):
    donations = load(root,'send',FIRST)
    costs = defaultdict(list)
    identify(load(root,'learn-rival',FIRST-20000),load(root,'tapes-rival',FIRST-20000),donations,
             training(root,costs),costs)
    recipients = load(root,'recipient',FIRST)
    results = load(root,'transfer',FIRST)
    stats = Counter()
    words = schedule()
    rows = defaultdict(list)
    packed = Counter()
    # No law, identifier or other sender data enter fit() or the choice in bind().
    for (g,k),r in recipients.items():
        y = observed(g,k,words)
        test = targets(g)
        truth = observed(g,k,test)
        report = results[g,k]
        require(words==r['x'] and y==r['y'] and r['sha']==report['sha']==digest([words,y]), 'recipient')
        require(r['prices']==bill(16) and report['target']==digest([test,truth]), 'targets or price')
        require(set(r['stages'])==set(report['scores'])==set(map(str,PRICES)), 'prices')
        costs['recipient_16'].append(r['cost'])
        costs['grade_15'].append(report['cost'])
        packed.update(donations[g,k]['wire_bytes'])
        for n in PRICES:
            cases = r['stages'][str(n)]
            require(set(cases)==set(ARMS), 'arms')
            require(len({(a['nodes'],a['cells'],a['units']) for a in cases.values()})==1,'capacity parity')
            control, bank = fit(words[:n],y[:n],stats)
            if bank:
                stats['nontrivial_fits'] += 1
                energies = [t[0] for t in bank.values()]
                stats['tied_minima'] += int(energies.count(min(energies))>1)
                if energies.count(min(energies))>1:
                    stats['ties_'+str(n)] += 1
            each = {}
            for m in ARMS:
                graph = cases[m]
                packet = donations[g,k]['arms'][m]
                vm = bind(graph,packet,control,bank)
                costs['fit_'+str(n)].append(graph['cost'])
                ok = meter(graph['cost'],5) and meter(r['cost'],10)
                train = run(vm,words[:n])
                forecast = run(vm,test)
                score = grade(train,forecast,y[:n],truth,ok)
                require(not score['paid_wrong'], 'calibration')
                each[m] = dict(score,artifact=graph['sha'],selected=graph['info']['selected'],
                               used=graph['info']['used'])
                stats['graded'] += 1
                if m=='intact' and k=='Key' and control==-1:
                    stats['key_flat_'+str(n)] += 1
                stats['eligible'] += int(ok)
            require(canonical(each)==canonical(report['scores'][str(n)]), (g,k,n,'score'))
            require(each['intact']==each['restored'] and cases['intact']['raw']==cases['restored']['raw'],
                    'restoration')
            if k in ('Lag','Run'):
                require(each['wrong']==each['misleading'], 'opposite donor comparison')
            rows[k,n].append(each)
    for category in costs.values():
        for c in category:
            meter(c,math.inf)
    return dict(checks=stats, goals_per_case=3072, arms=ARMS, profile=summary(rows),
                radius=math.sqrt(2*math.log(2*100000/.05)/8),
                wire_bytes=packed, bills=dict(practice=bill(80000*32),donor_prefix=bill(40*16),
                                             donor_full=bill(40*32),recipient=bill(40*16)),
                meters={k:dict(total=totals(v),records=len(v),peak_cpu=max(t['cpu'] for t in v))
                        for k,v in costs.items()})


def summary(rows):
    out = {}
    for (k,n),group in sorted(rows.items()):
        require(len(group)==8, 'group count')
        def impact(m):
            deltas = [v[m]['hits']-v['deleted']['hits'] for v in group]
            return dict(d=deltas,used=sum(v[m]['used'] for v in group),
                        changed=sum(v[m]['artifact']!=v['deleted']['artifact'] for v in group),
                        hurt=sum(d<0 for d in deltas))
        out[k+str(n)] = dict(total=[sum(v[m]['hits'] for v in group) for m in ARMS],
                              intact=impact('intact'),misleading=impact('misleading'))
    return out


if __name__ == '__main__':
    value = audit(Path(sys.argv[1] if len(sys.argv)>1 else 'survey'))
    print(json.dumps(value,sort_keys=True,separators=(',',':')))
