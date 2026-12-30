"""Independent inventory development reader. No application or evaluator imports."""
from functools import lru_cache
from hashlib import sha256
from itertools import combinations,product
import json
import math
from pathlib import Path
from random import Random
import numpy as np

KINDS = ('return','spend','keep','flip')
POLICIES = ('blind','local','shared')
OLD = (1,2,4,8,16,0)
TRIPLES = tuple(sum(1<<i for i in t) for t in combinations(range(8),3))
MASKS = np.array(TRIPLES)
ACCEPT = ((MASKS[:,None]&np.arange(256))==MASKS[:,None]).astype(np.int64)


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def law(seed,kind):
    if kind in ('keep','flip'):
        return OLD,int(kind=='flip')
    rng = Random(56000+3*seed)
    common = rng.randrange(8)
    free = [i for i in range(8) if i!=common]
    rows = [sum(1<<j for j in [common,*rng.sample(free,2)]) for _ in range(5)]
    return (*rows,int(kind=='spend')),0


def words(seed,count=128):
    rng = Random(seed)
    result = []
    while len(result)<count:
        trajectory = []
        for p in (.72,.35,.35):
            trajectory += [sum(1<<i for i in range(8) if rng.random()<p),rng.randrange(5)]
        if trajectory not in result:
            result.append(trajectory)
    return result


def answer(spec,key,flip=0):
    i,m,refill = key
    first = int(m&spec[i]==spec[i])
    second = int(refill or (first and not spec[5]))
    return [first^flip,second^flip]


def prediction(spec,design):
    out = 0
    for j,(a,x,b,y,c,z) in enumerate(design):
        if spec[5] and a&spec[x]==spec[x]:
            a ^= spec[x]
        a |= b
        if spec[5] and a&spec[y]==spec[y]:
            a ^= spec[y]
        if (a|c)&spec[z]==spec[z]:
            out |= 1<<j
    return out


@lru_cache(None)
def graph(spec):
    # Independent D01 serialization for this grammar. Bit masks handle execution.
    nodes = [['input'],['constant',0],['constant',1]]+[['read',j] for j in range(8)]
    def choose(test,yes,no):
        n = len(nodes)
        nodes.extend([['compare',test,2],['select',n,yes,no]])
        return n+1
    after = []
    for j in range(8):
        incoming = list(range(256))+[0]*5+list(range(256))
        nodes.append(['gather',0,[x>>j&1 for x in incoming]])
        after.append(choose(len(nodes)-1,2,j+3))
    out = 1
    for station,m in enumerate(spec[:5]):
        need = [j for j in range(8) if m>>j&1]
        flag = 2
        for j in need:
            flag = choose(j+3,flag,1)
        n = len(nodes)
        nodes.extend([['constant',station+256],['compare',0,n],['select',n+1,flag,1],
                      ['combine',out,n+2]])
        out = n+3
        if spec[5]:
            for j in need:
                after[j] = choose(n+2,1,after[j])
    nodes.extend([['write',j,k] for j,k in enumerate(after)])
    check(len(nodes)<=256 and len(nodes)+8*517<=65536,'D01 budget')
    return sha(dict(initial=[0]*8,nodes=nodes,out=out))


def grade(spec,paid,design,gold):
    tally = [0,0]
    for key,labels in paid:
        for b,y in zip(answer(spec,key),labels,strict=True):
            tally[b] += 2*y-1
    head = [int(v>0) for v in tally]
    response = prediction(spec,design)
    chosen = (response if head[1] else 0)|((response^((1<<128)-1)) if head[0] else 0)
    return [graph(tuple(spec)),head,chosen,128-(chosen^gold).bit_count()]


def posterior(data,joint):
    # Use integer multiplicities in the finite prior, accounting for each
    # shared-tool assignment separately when several would explain a plant.
    flip = data[0][1][0]
    original = True
    allowed = np.ones((2,5,56),bool)
    for key,obs in data:
        i,m,full = key
        original &= obs==answer(OLD,key,flip)
        y,z = (q^flip for q in obs)
        for mode in (0,1):
            allowed[mode,i] &= (ACCEPT[:,m]==y)&(z==(full or (y and not mode)))
    groups = []
    counts = []
    for mode in (0,1):
        for common in (range(8) if joint else [None]):
            live = allowed[mode] if common is None else allowed[mode]&((MASKS>>common)&1).astype(bool)
            groups.append([np.flatnonzero(row) for row in live])
            counts.append(math.prod(map(len,groups[-1])))
    counts.append(int(original)*(16*21**5 if joint else 2*56**5))
    return groups,counts,allowed


def margins(state):
    groups,counts,_ = state
    mass = np.zeros((2,5,56),dtype=np.int64)
    for k,local in enumerate(groups):
        if counts[k]:
            for i,choices in enumerate(local):
                mass[2*k//len(groups),i,choices] += counts[k]//len(choices)
    return mass


def forecasts(state):
    groups,counts,_ = state
    positive = margins(state)@ACCEPT
    positive[0] += counts[-1]*((np.array(OLD[:5])[:,None]&np.arange(256))!=0)
    denominator = sum(counts)
    check(denominator>0,'empty posterior')
    return np.dstack((denominator-positive.sum(0),positive[0],positive[1]))/denominator


def replay(row,spec,flip):
    data = []
    policy = row['policy']
    check(row['price']==32*14 and len(row['forecast'])==24 and len(row['rows'])==32,'budget')
    for n in range(32):
        if n<8:
            key = [n%5,255*(n%2),1]
        else:
            u = n-8
            state = posterior(data,policy!='local')
            p = forecasts(state)
            if policy=='blind':
                i = u%5
                m = 255^(1<<((i+u//5)%8))
            else:
                risk = np.square(p).sum(2)
                ties = np.argwhere(risk<=risk.min()+1e-12)
                i,m = map(int,ties[u%len(ties)])
            key = [i,m,0]
            chosen,prob,stamp = row['forecast'][u]
            check(stamp==sha(data) and key==chosen,'prefix or action')
            check(len(prob)==3 and np.allclose(p[i,m],prob,atol=1e-12,rtol=0),'forecast')
        obs = answer(spec,key,flip)
        data.append([key,obs])
        check(row['rows'][n]==data[-1],'receipt')
    return data


def draws(state,count=128):
    groups,counts,_ = state
    rng = np.random.default_rng(1942)
    component = rng.choice(len(counts),size=count,p=np.array(counts)/sum(counts))
    uniforms = rng.random((count,5))
    options = []
    for k,u in zip(component,uniforms):
        if k==len(groups):
            options.append(OLD)
        else:
            need = [TRIPLES[slots[int(f*len(slots))]] for slots,f in zip(groups[k],u)]
            options.append((*need,int(2*k//len(groups))))
    return options


def medoid(options,design):
    values = [prediction(x,design) for x in options]
    # The nearest Boolean vector to their mean minimizes total Hamming distance.
    return min(range(len(values)),key=lambda i:sum((values[i]^v).bit_count() for v in values))


def distinct(state):
    _,counts,allowed = state
    total = int(counts[-1]>0)
    for mode in (0,1):
        for size in range(1,4):
            for slot in combinations(range(8),size):
                mask = sum(1<<k for k in slot)
                joins = allowed[mode]&((MASKS&mask)==mask)
                total += (-1)**(size+1)*int(joins.sum(1).prod())
    return total


def overlap(a,b):
    u = (a|b).bit_count()
    return 8817**(u-3)*10000**(6-u)


def stronger(state):
    groups,counts,_ = state
    check(len(groups)==16,'need joint posterior')
    if counts[-1]:
        return OLD
    if any(counts[8:16]):
        options = draws(state,512)
        return options[medoid(options,words(88570,512))]
    # Conditional expected final-job agreement for non-consuming plants.
    # The (candidate,truth) dependent term is twice q**|union| with
    # q=1-.28*.65**2. The integer objective removes all floating ties.
    local = margins(state)[0]
    scores = [[sum(int(w)*overlap(x,y) for w,y in zip(row,TRIPLES) if w)
               for x in TRIPLES] for row in local]
    best = -1
    for h in range(8):
        if counts[h]:
            slots = [max(choices,key=score.__getitem__) for choices,score in zip(groups[h],scores)]
            utility = sum(row[j] for row,j in zip(scores,slots))
            if utility>best:
                best = utility
                candidate = tuple(TRIPLES[j] for j in slots)+(0,)
    return candidate


def inspect(row):
    seed,kind = row['seed'],row['kind']
    spec,flip = law(seed,kind)
    data = replay(row,spec,flip)
    goals = words(533000+seed*2)
    gold = prediction(spec,goals)^(((1<<128)-1) if flip else 0)
    check(row['gold']==gold,'judge')
    design = words(8857)
    check(not set(map(tuple,goals))&set(map(tuple,design)),'overlap')
    models = dict(start=OLD)
    support = {}
    extra = {}
    for n in (16,32):
        for label,joint in [('independent',False),('joint',True)]:
            key = label+str(n)
            state = posterior(data[:n],joint)
            _,counts,_ = state
            options = draws(state)
            support[key] = [int(counts[-1]>0),sum(x>0 for x in counts[:-1]),len(set(options))]
            models[key] = OLD if counts[-1] else options[medoid(options,design)]
            if joint and n==16:
                models['first'] = options[0]
            if joint and kind in KINDS[:2]:
                winner = stronger(state)
                check(all(answer(winner,key,flip)==obs for key,obs in data[:n]),'inconsistent rival')
                if n==16:
                    frozen = winner
                final = lambda t:grade(t,data[:n],goals,gold)[-1]
                extra[n] = dict(distinct=distinct(state),latent=sum(counts[:-1]),
                                joint=final(models[key]),first=final(options[0]),
                                challenge=final(winner),frozen=final(frozen),model=winner)
    check(row['trees']=={k:list(v) for k,v in models.items()},'model')
    check(row['support']==support,'support')
    models['privileged'] = spec
    for n in (16,32):
        grades = {k:grade(v,data[:n],goals,gold) for k,v in models.items()
                  if n==32 or not k.endswith('32')}
        yes = sum(sum(v) for _,v in data[:n])
        majority = gold.bit_count() if yes>n else 128-gold.bit_count()
        check(row['results'][str(n)]==dict(fit=grades,majority=majority),f'grade {n}')
        check(grades['privileged'][-1]==128,'expressibility')
    if kind in KINDS[:2]:
        for i,mask in enumerate(spec[:5]):
            other = mask&~OLD[i]
            a,b = [i,255,0],[i,255^(other&-other),0]
            check(answer(OLD,a)==answer(OLD,b) and answer(spec,a)!=answer(spec,b),'collision')
    return extra


def screen(rows):
    keys = list(product(range(2),KINDS,POLICIES))
    check([(q['seed'],q['kind'],q['policy']) for q in rows]==keys,'membership')
    check(len(TRIPLES)==56 and len(set(TRIPLES))==56,'grammar')
    result = {}
    for (seed,kind,policy),q in zip(keys,rows):
        extra = inspect(q)
        if extra:
            result[f'{seed}_{kind}_{policy}'] = extra
    for seed in range(2):
        a,b = [law(seed,k)[0] for k in KINDS[:2]]
        check(a[:5]==b[:5] and answer(a,[0,255,0])!=answer(b,[0,255,0]),'separator')
    return dict(paid_units=sum(q['price'] for q in rows),forecasts=24*len(rows),changed=result)


if __name__=='__main__':
    raw = Path('inventory/screen.jsonl').read_bytes()
    output = screen(list(map(json.loads,raw.splitlines())))
    output['input_sha'] = sha256(raw).hexdigest()
    print(json.dumps(output,sort_keys=True))
