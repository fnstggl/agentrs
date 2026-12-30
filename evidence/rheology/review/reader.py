"""Independent pilot reconstruction. Does not import host, solver, graph or judge."""
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import base64
import json
import lzma
import sys
import numpy as np

if __package__:
    from . import physics as f
else:
    import physics as f

KINDS = ('snap','slide','keep','reverse')
BUYERS = ('blind','adaptive','special')
ARMS = ('start','library','random','ridge','omp','nnls','separate')
ZERO = [[0,1]]*6
FULL = ZERO[:-1]+[[24,1]]
PROBE = ZERO[:3]+[[24,1],[0,1],[1,1]]
TESTED = 569


def sha(v):
    return sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def device(group,kind):
    rng = Random(329145+group)
    if kind in KINDS[2:]:
        return [(568,1)],int(kind=='reverse')
    ids = rng.sample(range(468) if kind=='snap' else range(468,568),8)
    return [(i,rng.randint(1,8)) for i in ids],0


@lru_cache(None)
def goals(group):
    rng = Random(841302+group)
    return [[[rng.randrange(25),rng.randrange(1,4)] for _ in range(n)]
            for n in (10,14) for _ in range(64)]


@lru_cache(None)
def menu(group):
    rng = Random(514002+group)
    stream = []
    for _ in range(30):
        options = []
        for j in range(48):
            u,v,w = [rng.randrange(25) for _ in range(3)]
            p,q,t = [rng.randrange(1,4) for _ in range(3)]
            if j%4==3:
                word = [[rng.randrange(25),rng.randrange(1,4)] for _ in range(6)]
            else:
                end = ([[u,p]],[[max(u,v),p],[min(u,v),q]],[[u,p],[v,q],[w,t]])[j%4]
                word = ZERO[len(end):]+end
            options.append(word)
        stream.append(options)
    return stream


def readings(law,matrix):
    parts,flip = law
    top = sum(f.SCALE[j]*gain for j,gain in parts)
    vector = sum(gain*matrix[:,j].astype(np.int64) for j,gain in parts)
    out = np.rint(1000*vector/top).astype(int)
    return 1000-out if flip else out


def coefficients(spec):
    weights = {}
    for i,v in spec:
        f.check(type(i) is int and 0<=i<569 and np.isfinite(v) and v>=0,'term')
        weights[i] = weights.get(i,0.)+float(v)
    total = sum(weights.values())
    f.check(total>0 and len(weights)<=16,'spec')
    gains = [(i,round((1<<20)*weights[i]/(total*f.SCALE[i]))) for i in sorted(weights)]
    return tuple((i,v) for i,v in gains if v)


@lru_cache(None)
def assembly(gains,op='',target=None):
    # Recreate canonical op indices for byte comparison. Values are evaluated
    # independently using state equations, never by interpreting these nodes.
    nodes = [['input'],['constant',0],['constant',1]]
    output = 1
    registers = 0
    def add(*args):
        nodes.append(list(args))
        return len(nodes)-1
    def table(xs):
        return add('gather',0,list(xs))
    tokens = [(i%25,1+i//25) for i in range(75)]
    positive = [max(i-64,0) for i in range(128)]
    for i,gain in gains:
        c,a,b = f.BASIS[i]
        if i==568:
            current = table(x for x,p in tokens)
        else:
            prior = add('read',registers)
            if i==target and op:
                prior = add('constant',0) if op=='cut' else add('read',registers)
            if c:
                turn = table(int(x-p*a>=c) for x,p in tokens)
                hold = table(int(x+p*b>c) for x,p in tokens)
                retained = add('select',add('compare',hold,2),prior,1)
                current = add('select',add('compare',turn,2),2,retained)
            else:
                lower = table(64+x-a*p for x,p in tokens)
                upper = table(64-x-b*p for x,p in tokens)
                up = add('combine',lower,add('affine',prior,-1,0))
                inc = add('gather',up,positive)
                down = add('combine',upper,prior)
                dec = add('gather',down,positive)
                lhs = add('combine',prior,inc)
                current = add('combine',lhs,add('affine',dec,-1,0))
            add('write',registers,current)
            registers += 1
        output = add('combine',output,add('affine',current,gain,0))
    charge = len(nodes)+sum(len(t[2]) for t in nodes if t[0]=='gather')
    f.check(len(nodes)<=256 and registers<=16 and charge<=65536,'D01')
    return sha(dict(initial=[0]*registers,nodes=nodes,out=output)),len(nodes)


def output(spec,paid,held,labels):
    gains = coefficients(spec)
    digest,nodes = assembly(gains)
    def raw(values):
        return sum(values[:,i].astype(np.int64)*v for i,v in gains).tolist()
    x = raw(paid)
    n = len(x)
    sx,sy = sum(x),sum(labels)
    cross = sum((n*v-sx)*y for v,y in zip(x,labels))
    norm = sum((n*v-sx)*v for v in x)
    slope = cross/norm if norm else 0.
    intercept = (sy-slope*sx)/n
    def calibrate(z):
        val = round((sy*norm+(n*z-sx)*cross)/(n*norm)) if norm else round(intercept)
        return min(1000,max(0,val))
    return [digest,intercept,slope,list(map(calibrate,raw(held))),nodes*(6*n+64*24)]


def compare(record,specs,paid,held,labels,truth):
    outputs = {key:output(spec,paid,held,labels) for key,spec in specs.items()}
    scores,mae = {},{}
    for key,out in outputs.items():
        err = [abs(y-z) for y,z in zip(out[3],truth,strict=True)]
        scores[key] = sum(e<=20 for e in err)
        mae[key] = sum(err)/len(err)
    f.check(record['gold']==truth,'goal')
    f.check(record['outputs']==outputs,'deployment')
    f.check(record['score']==scores and record['mae']==mae,'endpoint')
    f.check(scores['reference']==128,'representability')


def indices(mode):
    return np.arange(468) if mode=='snap' else np.arange(468 if mode=='slide' else 0,568)


def solve(data,y,ids,ridge=1e-7,unit=False):
    # Greedy nonnegative ridge path. Resolve the selected face directly,
    # dropping coordinates as they encounter zero on the way to the solution.
    x = data[:,ids]
    denom = np.linalg.norm(x,axis=0) if unit else 1
    chosen = []
    w = np.array([])
    error = y
    for _ in range(48):
        score = x.T@error/denom
        score[chosen] = -np.inf
        j = int(score.argmax())
        if len(chosen)>=min(16,len(ids)) or score[j]<1e-9:
            break
        chosen.append(j)
        w = np.r_[w,0.]
        while len(chosen):
            design = x[:,chosen]
            opt = np.linalg.solve(design.T@design+ridge*np.eye(len(chosen)),design.T@y)
            negative = opt<=0
            if not negative.any():
                w = opt
                break
            step = np.min(w[negative]/(w[negative]-opt[negative]).clip(min=1e-16))
            w += step*(opt-w)
            chosen = [i for i,v in zip(chosen,w) if v>1e-10]
            w = w[w>1e-10]
        error = y-x[:,chosen]@w
    return [[int(i),float(q)] for i,q in zip(ids[chosen],w) if q>1e-9] or [[568,1.]]


def vector(spec):
    w = np.zeros(569)
    for j,v in spec:
        w[j] += v
    return w/w.sum()


def fit(data,y,mode,key):
    if key=='start' or np.max(np.abs(data[:,568]-y))<=.000501:
        return [[568,1.]]
    ids = indices(mode)
    if key=='library':
        return solve(data,y,np.linspace(0,567,16,dtype=int))
    if key=='random':
        return solve(data,y,np.random.default_rng(227).choice(ids,16,replace=False))
    if key=='separate':
        bank = [solve(data,y,indices(k),reg,True) for k in KINDS[:2] for reg in (1e-6,.008)]
        return min(bank,key=lambda v:np.square(data@vector(v)-y).mean())
    if key=='ridge':
        x = data[:,ids]
        raw = x.T@np.linalg.solve(x@x.T+.01*np.eye(len(y)),y)
        return solve(data,y,ids[np.argsort(-raw,kind='stable')[:16]],.001)
    return solve(data,y,ids,.001,True) if key=='omp' else solve(data,y,ids)


def select(data,y,offers,mode):
    ids = indices(mode)
    x,z = data[:,ids],offers[:,ids]
    projection = z@x.T
    response = np.linalg.solve(x@x.T+.005*np.eye(len(x)),projection.T)
    residual = np.square(z).sum(1)-(projection*response.T).sum(1)
    bank = [solve(data,y,ids,c,u) for c,u in [(1e-6,False),(.001,True),(.1,True)]]
    votes = np.stack([offers@vector(v) for v in bank])
    return residual/len(ids)+votes.var(0),votes,bank[0]


@lru_cache(None)
def offers(group,step):
    return f.design(menu(group)[step])


def acquire(row,law):
    g,k,policy = [row[s] for s in ('group','kind','policy')]
    f.check(len(row['paid'])==32 and len(row['history'])==30,'receipts')
    paid = [[ZERO,0],[FULL,1000]] if not law[1] else [[ZERO,1000],[FULL,0]]
    data = f.design([ZERO,FULL])
    mode = None
    tested = data.size
    for step,event in enumerate(row['history']):
        f.check(set(event)=={'choice','pred','candidate','value','cost'},'event schema')
        menu_words = menu(g)[step]
        matrix = offers(g,step)
        tested += matrix.size
        if step==0 and policy=='special':
            menu_words = [PROBE]
            matrix = f.design(menu_words)
            tested += matrix.size
        y = np.array([(v-paid[0][1])/(paid[1][1]-paid[0][1]) for w,v in paid])
        scores,votes,candidate = select(data,y,matrix,mode)
        j = step%4 if policy=='blind' else int(scores.argmax())
        f.check(event['choice']==j and event['cost']==tested,f'action {step}')
        f.check(event['pred']==votes[:,j].tolist() and event['value']==float(scores[j]),
                f'forecast {step}')
        f.check(event['candidate']==candidate,f'candidate {step}')
        word = menu_words[j]
        answer = int(readings(law,f.values([word]))[0])
        paid.append([word,answer])
        data = np.vstack((data,matrix[j]))
        if step==0 and policy=='special':
            reading = abs(answer-paid[0][1])
            mode = 'snap' if reading==0 else 'slide' if reading>=43 else None
    f.check(paid==row['paid'],'paid words')
    f.check(row['charge']==448 and row['tested']==tested+569*(16+32)<=10_000_000,'bill')
    return mode


def inspect(row):
    group,kind = row['group'],row['kind']
    law = device(group,kind)
    mode = acquire(row,law)
    words,y = zip(*row['paid'])
    paid = f.values(words)
    f.check(readings(law,paid).tolist()==list(y),'replies')
    tests = goals(group)
    f.check(len({sha(t) for t in tests})==128,'duplicate goals')
    held = np.vstack([f.values(tests[:64]),f.values(tests[64:])])
    truth = readings(law,held).tolist()
    reference = [[i,float(w*f.SCALE[i])] for i,w in law[0]]
    if kind in KINDS[2:]:
        reference = [[568,1.]]
    specs = dict(reference=reference)
    for n in (16,32):
        x = paid[:n]/np.array(f.SCALE)
        labels = (np.array(y[:n])-y[0])/(y[1]-y[0])
        for name in ARMS:
            key = name+('32' if n==32 else '')
            specs[key] = fit(x,labels,mode,name)
            f.check(specs[key]==row['specs'][key],f'fit {key}')
        compare(row['caps'][str(n)],specs,paid[:n],held,y[:n],truth)
    f.check(specs==row['specs'],'membership')
    return paid,held,law


def ambiguity(paid,held,law,n):
    # Privileged diagnostic after reconstruction. Keep all eight gains fixed.
    # Swap one component for a fresh one with equal endpoint and paid trace.
    ids = {i for i,w in law[0]}
    family = range(468) if max(ids)<468 else range(468,568)
    truth = readings(law,held)
    conflicting,swaps,witness = 0,0,None
    for i,gain in law[0]:
        identical = np.all(paid[:n]==paid[:n,i,None],axis=0)
        for j in family:
            if j in ids or not identical[j] or f.SCALE[i]!=f.SCALE[j]:
                continue
            swaps += 1
            alternate = [(j if a==i else a,w) for a,w in law[0]],0
            different = int(np.count_nonzero(abs(truth-readings(alternate,held))>40))
            if different>conflicting:
                conflicting,witness = different,[i,j]
    return dict(swaps=swaps,replace=witness,incompatible=conflicting,
                worst_pair_limit=128-(conflicting+1)//2)


def decode(path=None):
    if path is not None:
        return Path(path).read_bytes()
    encoded = Path('rheology/screen.xz.b64').read_bytes().strip()
    return lzma.decompress(base64.b64decode(encoded,validate=True))


def verify(raw):
    rows = list(map(json.loads,raw.splitlines()))
    keys = list(product(range(4),KINDS,BUYERS))
    f.check([(q['group'],q['kind'],q['policy']) for q in rows]==keys,'membership')
    details = {}
    for key,row in zip(keys,rows):
        paid,held,law = inspect(row)
        g,kind,buyer = key
        if kind in KINDS[:2]:
            details[f'{g}_{kind}_{buyer}'] = {n:ambiguity(paid,held,law,n) for n in (16,32)}
    totals = {}
    for k,b in product(KINDS,BUYERS):
        subset = [q for q in rows if q['kind']==k and q['policy']==b]
        for n in ('16','32'):
            reports = [q['caps'][n]['score'] for q in subset]
            totals[f'{k}_{b}_{n}'] = {name:sum(x[name] for x in reports) for name in reports[0]}
    return dict(input_sha=sha256(raw).hexdigest(),total_charge=sum(q['charge'] for q in rows),
                total_tested=sum(q['tested'] for q in rows),scores=totals,ambiguity=details)


if __name__=='__main__':
    print(json.dumps(verify(decode(*sys.argv[1:])),sort_keys=True))
