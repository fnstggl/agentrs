"""Reconstruct sample order, behavioral distances and retention from paid prefixes."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import islice
import json
from pathlib import Path
import sys
import numpy as np

from receiver.review import selection_check as sc
from receiver.review.practice_check import digest,load,require,stamp,wire
from lab.patch_flow import build

BUYERS = ('seek','approval','entropy','toggle','fixed')
ARMS = ('live','hundred','thousand','shuffled','inclusive','flat','directed','common','random','large')
BATCHES = ((2048,19096350),(8192,19196350))
SOURCES = """receiver/mass.cpp receiver/mass.py receiver/disagree.py receiver/marginal.md
receiver/review/solver.cpp receiver/review/solver.py receiver/lessons.py""".split()
EXTRA = """receiver/retain.py receiver/review/approval.cpp receiver/review/approval.py
receiver/others.py receiver/normalization.md receiver/weigh.py receiver/deploy.py
lab/patch_flow.py receiver/screen.py""".split()


def mt(seed):
    """Standard 64-bit Mersenne Twister stream for reproducing simulation draws."""
    word = (1<<64)-1
    low = (1<<31)-1
    state = [seed]
    for i in range(1,312):
        last = state[-1]
        state.append((6364136223846793005*(last^(last>>62))+i)&word)
    while True:
        for i,a in enumerate(state):
            x = (a&~low)|(state[(i+1)%312]&low)
            v = state[(i+156)%312]^(x>>1)^(0xB5026F5AA96619E9 if x&1 else 0)
            state[i] = v
            v ^= (v>>29)&0x5555555555555555
            v ^= (v<<17)&0x71D67FFFEDA60000
            v ^= (v<<37)&0xFFF7EEE000000000
            yield v^(v>>43)


@lru_cache(None)
def uniforms(seed,n):
    return np.array(list(islice(mt(seed),n)),dtype=np.uint64)


def ranks(seed,n,maxval):
    require(0<maxval<=2*sc.G**2,'positive support')
    used = n
    minimum = 2**64%maxval
    while True:
        w = uniforms(seed,used)
        keep = w[w>=minimum]
        if len(keep)==n:
            return (keep%maxval).astype(np.int64),used
        used += n-len(keep)


def retrieve(groups,rank):
    # The support reader orders eligibility masks as unsigned 64-bit tuples.
    ends = np.cumsum([len(a)*len(d) for _,a,d in groups])
    require(bool(((rank>=0)&(rank<ends[-1])).all()),'rank outside posterior')
    order = np.searchsorted(ends,rank,side='right')
    models = np.empty((len(rank),3),dtype=np.int32)
    for k in np.unique(order):
        m,a,d = groups[k]
        slots = np.flatnonzero(order==k)
        local = rank[slots]-(0 if k==0 else ends[k-1])
        models[slots,0] = m
        models[slots,1] = a[local//len(d)]
        models[slots,2] = d[local%len(d)]
    return models


def compatible(draws,codes,answers):
    m,a,d = draws.T
    for (x,z,y),c,r in zip(sc.lesson.ROWS[codes].tolist(),codes,answers,strict=True):
        bit = sc.TRUTH[x,a]
        if c>=256:
            bit = np.where(bit,~sc.TRUTH[y,a],sc.TRUTH[x,d]&sc.TRUTH[z,a]&((m==0)|sc.TRUTH[z,d]))
        require(bool((bit==r).all()),'sample inconsistent with paid prefix')


@lru_cache(1)
def packed():
    def pack(flags):
        return np.packbits(flags.T,axis=1,bitorder='little')
    truth = sc.TRUTH
    base = np.arange(256)
    contexts = [base^31,(base&224)|(uniforms(18896350,256).astype(np.int64)&31)]
    return pack(truth),[(pack(truth[z]),pack(truth[((z%8)*32)+(z&24)+(z//32)])) for z in contexts]


def responses(draws):
    # A model's eight truth vectors each occupy exactly 32 bytes.
    rows,contexts = packed()
    mode,a,d = draws.T
    approve,eligible = rows[a],rows[d]
    entry = (~approve)&eligible
    recheck = np.broadcast_to(mode[:,None].astype(np.uint8)*255,approve.shape)
    active = ~recheck|eligible
    out = [approve,eligible,entry,approve&active,~approve&active,recheck]
    for forward,reverse in contexts:
        early = approve&~reverse[a]
        late = entry&forward[a]&(~recheck|forward[d])
        out.append(early|late)
    return np.stack(out,axis=1)


def distances(draws):
    # For bit b the sum of XOR losses equals sum(b') + b*(n-2*sum(b')).
    bits = np.unpackbits(responses(draws),axis=2,bitorder='little')
    totals = bits.sum(axis=0,dtype=np.int32)
    correction = np.einsum('ijk,jk->ij',bits,len(draws)-2*totals,dtype=np.int32)
    return totals.sum(axis=1,dtype=np.int32)+correction


def fingerprint(a):
    return digest(np.asarray(a,dtype='<i4').tobytes())


def utilities(draws,losses,w,arm):
    n = len(draws)
    if arm=='random':
        return np.arange(n)
    if arm=='common':
        ids = draws[:,1].tolist()
        freq = Counter(ids)
        return np.array([-freq[x] for x in ids])
    coefficients = w['live' if arm=='large' else arm]
    partial = np.add.accumulate(losses*np.asarray(coefficients),axis=1)[:,-1]
    return partial/(256*(n if arm=='inclusive' else n-1))


def keep(draws,values):
    order = np.lexsort((np.arange(len(values)),values))
    identifiers = (draws[:,0]*sc.G+draws[:,1])*sc.G+draws[:,2]
    # Stable first occurrence for each syntax, then for each approval within it.
    _,pos = np.unique(identifiers[order],return_index=True)
    unique = order[np.sort(pos)]
    _,starts = np.unique(draws[unique,1],return_index=True)
    first = np.zeros(len(unique),dtype=bool)
    first[starts] = True
    chosen = np.concatenate((unique[first],unique[~first]))[:8].tolist()
    plain = unique[:8].tolist()
    require(plain[0]==chosen[0] and len(plain)==len(chosen),'best changed')
    return order,chosen,plain,len(unique),int(first.sum())


def model(triple):
    m,a,d = triple
    return [sc.NAMES[m],sc.RULES[a],sc.RULES[d]]


@lru_cache(None)
def freeze(raw):
    tree = json.loads(raw)
    graph = build(tree)
    data = graph.dump().encode()
    return dict(model=tree,sha=digest(data),size=len(data),nodes=len(graph.ops),cells=len(graph.initial))


def replay(x,y,weights):
    prefix = digest([x,y])
    control,qs,replies = sc.decode(x,y)
    if control is not None:
        packet = dict(pool=[[0,control]],graph=freeze(wire(control)),engineering=True,prefix=prefix)
        return {a:packet for a in ARMS},{}
    groups,conditioning = sc.membership(qs,replies)
    runs,choices = {},{}
    for n,seed in BATCHES:
        rank,calls = ranks(seed,n,conditioning['count'])
        draws = retrieve(groups,rank)
        compatible(draws,qs,replies)
        costs = distances(draws)
        bill = dict(conditioning,paid_check_steps=n*len(qs),draws=n,rng_calls=calls,
                    fork_evaluations=512*n,context_bits=256*8*n,random_contexts=256)
        runs[str(n)] = dict(seed=seed,models=fingerprint(draws),distances=fingerprint(costs),bill=bill)
        for tag in (ARMS[:-1] if n==2048 else ('large',)):
            values = utilities(draws,costs,weights,tag)
            order,chosen,plain,num,distinct = keep(draws,values)
            pool = [[float(values[i]),model(draws[i])] for i in chosen]
            choices[tag] = dict(pool=pool,chosen=chosen,plain=plain,plain_codes=draws[plain].tolist(),
                                unique=num,distinct=distinct,graph=freeze(wire(pool[0][1])),
                                prefix=prefix,ranks=fingerprint(order))
    return choices,runs


def policies(root):
    def ledger(name):
        src = root/name
        lock = load(src/'lock')
        require(lock['prior']['sources']==stamp(SOURCES) and
                lock['code']==digest(Path('receiver/weigh.py').read_bytes()) and
                lock['shifted']==name.endswith('shuffled'),'weight provenance')
        if name.startswith('cost63-'):
            require(lock['others']==digest(Path('receiver/others.py').read_bytes()),'normalization code')
        log = load(src/'steps.json')
        require([row['step'] for row in log]==list(range(1,501)),'weight updates')
        return log
    live = ledger('cost63-live')
    stages = dict(live=live[-1],hundred=live[4],thousand=live[49],
                  shifted=ledger('cost63-shuffled')[-1],inclusive=ledger('cost-live')[-1])
    stages['shuffled'] = stages.pop('shifted')
    weights = dict(flat=[.125]*8,directed=[1.]+[0.]*7)
    for label,row in stages.items():
        z = np.array(row['theta'])
        v = np.exp(z-z.max())
        require((v/v.sum()).tolist()==row['weights'],'softmax')
        weights[label] = row['weights']
    return weights


def run(root):
    weights = policies(root)
    source = stamp(SOURCES+EXTRA)
    files = {f'{g}-{k}.json' for g in range(16) for k in sc.grade.KINDS}
    seen,ordered = {},[]
    totals,fees,adjusted = Counter(),Counter(),Counter()
    coverage = defaultdict(lambda:defaultdict(Counter))
    for buyer in BUYERS:
        buy = root/'buy'/buyer
        base = root/'pool'/buyer
        for folder in (buy,base):
            require({f.name for f in folder.glob('*.json')}==files,'coverage '+str(folder))
        ticket = dict(files=source,purchases=load(buy/'key'),weights=weights)
        require(wire(load(base/'key'))==wire(ticket),'input lock')
        for g in range(16):
            for k in sc.grade.KINDS:
                name = f'{g}-{k}.json'
                tape = load(buy/name)[0]['tape']
                rows = load(base/name)[0]
                require(set(rows['draws'])=={'16','32'},'draw coverage')
                for n in (16,32):
                    x,y = tape['x'][:n],tape['y'][:n]
                    require(len(x)==n,'deadline')
                    key = digest([x,y])
                    packets = {a:rows['choices'][f'{a}-{n}'] for a in ARMS}
                    logs = rows['draws'][str(n)]
                    if key not in seen:
                        expected,ledger = replay(x,y,weights)
                        require(wire(logs)==wire(ledger),'sample ledger '+str((buyer,g,k,n)))
                        for a in ARMS:
                            require(wire(expected[a])==wire(packets[a]),'retention '+str((buyer,g,k,n,a)))
                        seen[key] = digest([expected,ledger])
                    require(digest([packets,logs])==seen[key],'repeated prefix')
                    ordered.append([buyer,g,k,n,key,seen[key]])
                    totals['packets'] += len(packets)
                    if not logs:
                        totals['engineering'] += len(packets)
                        continue
                    totals['sample_sets'] += len(logs)
                    for r in logs.values():
                        fees.update({j:r['bill'][j] for j in ('draws','rng_calls','context_bits','fork_evaluations',
                                                               'paid_check_steps','random_contexts')})
                    # Diagnostics on fixed selections, after reconstruction.
                    true = sc.grade.p.source(g)[k][0]
                    for a,item in packets.items():
                        selected = [v[1] for v in item['pool']]
                        plain = list(map(model,item['plain_codes']))
                        totals['retained'] += len(selected)
                        totals['different_slates'] += int(selected!=plain)
                        if n==16 and (a=='live' or buyer=='seek'):
                            row = coverage[buyer+'/'+k][a]
                            row['first'] += int(selected[0][1]==true[1])
                            row['plain'] += int(any(m[1]==true[1] for m in plain))
                            row['diverse'] += int(any(m[1]==true[1] for m in selected))
                    live,old = [packets[a] for a in ('live','inclusive')]
                    f = buyer+'/'+str(n)
                    adjusted[f] += int(live['chosen'][0]!=old['chosen'][0])
        print('checked',buyer,file=sys.stderr,flush=True)
    return dict(inputs=digest([weights,source]),records=digest(ordered),prefixes=len(ordered),
                unique_prefixes=len(seen),totals=totals,work=fees,coverage16=coverage,
                first_changed_vs_inclusive=adjusted)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,separators=(',',':')))
