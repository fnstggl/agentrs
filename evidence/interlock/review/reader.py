"""Internal development-only reader. No imports from simulator, learner, or judge."""
import hashlib
import json
from functools import lru_cache
from itertools import product
from pathlib import Path
from random import Random


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


CLASSES = ('latch','reset','keep','relabel')


def programs():
    rows = [(0,0,0,i,-1,-1,-1) for i in range(6)]
    for a,b,c,d in product(range(6),repeat=4):
        if len({a,b,c,d})!=4:
            continue
        for p,t,h in product(range(4),range(3),range(3)):
            if a<b or p==3:
                rows.append((a,b,c,d,p,t,h))
    return rows


LIB = programs()


def bind(group,side,transfer=False):
    choices = [(i,j,k) for i,j,k in product(range(1,6),repeat=3)
               if i<j and k not in (i,j)]
    Random(49911).shuffle(choices)
    i,j,k = choices[(group*2+side)%len(choices)]
    return (k-1,j-1,i-1,5) if transfer else (i,j,k,0)


def host(binding,kind,word,transfer=False):
    i,j,k,d = binding
    previous = 0
    for event in word[:-1]:
        x,y = (event>>i)&1,(event>>j)&1
        clock = (event>>k)&1
        if kind=='latch' and clock:
            previous = x^y
        if kind=='reset':
            previous = (1-clock)*(previous^(x*y))
    return ((word[-1]>>d)&1)^previous^int(kind=='relabel')^int(transfer)


@lru_cache(None)
def menu(group,step):
    rng = Random(133703+100*group+step)
    out = []
    for _ in range(16):
        last = rng.randrange(64)
        for _ in range(2):
            out.append([rng.randrange(64) for _ in range(7)]+[last])
    return out


def first(group):
    rng = Random(51600+group)
    return [[63*rng.randrange(2) for _ in range(7)]+[63*(n&1)] for n in range(8)]


def judge(group,transfer=False):
    rng = Random(741239+10*group+int(transfer))
    threshold = .34 if transfer else .5
    return [[sum(1<<i for i in range(6) if rng.random()<threshold)
             for _ in range(12)] for _ in range(128)]


def bitmap(rows):
    # A Python integer evaluates many separate reset trajectories in parallel.
    return [[sum(((v>>j)&1)<<k for k,v in enumerate(frame)) for j in range(6)]
            for frame in zip(*rows,strict=True)]


def eval_bits(spec, packed):
    a,b,c,d,p,t,h = spec
    last = packed[-1][d]
    if p<0:
        return last
    state = 0
    for frame in packed[:-1]:
        x,y,g = frame[a],frame[b],frame[c]
        r = (x^y,x&y,x|y,x&~y)[p]
        if t==0:
            state = (g&r)|(state&~g)
        else:
            state = ((state^r) if t==1 else (state|r))&~g
    return (last^state,last|state,last&~state)[h]


def truth_bits(binding,kind,words,transfer=False):
    return sum(host(binding,kind,w,transfer)<<k for k,w in enumerate(words))


def head(response,gold,n):
    full = (1 << n)-1
    labels = []
    for cell in (full ^ response,response):
        labels.append(int(2*(cell&gold).bit_count()>cell.bit_count()))
    return labels


def predict(response,labels,n):
    return ((response if labels[1] else 0) |
            (((1<<n)-1)^response if labels[0] else 0))


def exact(frame,gold,n):
    # Commissioning always contains both answers. Only identity and reversal
    # can attain zero empirical loss after commissioning.
    opposite = gold^((1<<n)-1)
    for spec in LIB:
        value = eval_bits(spec,frame)
        if value==gold or value==opposite:
            yield spec, int(value!=gold)


def unfold(spec,words,answers,held,target):
    labels = head(eval_bits(spec,bitmap(words)),answers,len(words))
    guess = predict(eval_bits(spec,held),labels,128)
    return 128-(guess^target).bit_count()


@lru_cache(None)
def checksum(program):
    """Distinguish all semantic register-update-predicate combinations.
    State names are oriented by the reset value. Both states must be reachable
    and distinguishable. The tuple contains every one-frame response and update.
    """
    a,b,c,d,p,t,h = program
    if p<0:
        return (d,)
    bits = [(sum((x>>j&1)<<x for x in range(64))) for j in range(6)]
    x,y,g = bits[a],bits[b],bits[c]
    r = (x^y,x&y,x|y,x&~y)[p]
    mask = (1<<64)-1
    next0 = (r & g) if t==0 else r & ~g
    next1 = (mask ^ g | next0) if t==0 else (mask^g)&(mask^r if t==1 else mask)
    response1 = [mask ^ bits[d],mask,0][h]
    check(next0!=0 and response1!=bits[d],'not minimal')
    return bits[d],response1,next0,next1


@lru_cache(None)
def design():
    r = Random(857)
    return bitmap([[r.randrange(64) for _ in range(12)] for _ in range(128)])


def centroids(pool,grade):
    """Post-hoc controls on the pilot. Equal prior required for the d=0 variant."""
    label = [eval_bits(s,design()) ^ (((1<<128)-1) if polarity else 0) for s,polarity in pool]
    total = [sum((z^v).bit_count() for v in label) for z in label]
    nearest = min(range(len(pool)),key=total.__getitem__)
    favored = min(range(len(pool)),key=lambda i:(pool[i][0][3]!=0,total[i]))
    return [grade(pool[k][0]) for k in (nearest,favored)]


def inspect(row):
    group,kind,side,policy = [row[k] for k in ('group','case','side','policy')]
    wires = bind(group,side)
    words = first(group)
    answers = truth_bits(wires,kind,words)
    check(len(row['trace'])==24 and row['cost']==320,'budget')
    pool = list(exact(bitmap(words),answers,8))
    work = 8*len(LIB)
    held_words = judge(group)
    check(len(set(map(tuple,held_words)))==128,'held words')
    target = truth_bits(wires,kind,held_words)
    held = bitmap(held_words)
    if kind in ('latch','reset'):
        p = int(kind=='reset')
        reference = (*wires,p,p,0)
    else:
        reference = LIB[0]
    evidence = {}
    for n in range(8,33):
        if n in (8,16,32):
            if n==16:
                frozen = pool[0][0]
            def grade(x):
                return unfold(x,words,answers,held,target)
            scores = dict(pool=len(pool),fresh=grade(pool[0][0]),start=grade(LIB[0]),
                          fixed=grade(frozen) if n>=16 else None,reference=grade(reference))
            check(row[str(n)]==scores,'cap scores')
            check(scores['reference']==128,'expressibility')
            alternatives = {checksum(spec) for spec,flip in pool}
            check(len(alternatives)==len(pool),'duplicate function')
            if n>=16 and kind in CLASSES[:2]:
                viable = [grade(spec) for spec,_ in pool]
                evidence[n] = [scores['fresh'],len(pool),min(viable),max(viable),*centroids(pool,grade)]
        if n==32:
            break
        options = menu(group,n-8)
        new = bitmap(options)
        work += 32*len(pool)+len(LIB)
        votes = [eval_bits(spec,new) ^ (((1<<32)-1) if flip else 0) for spec,flip in pool]
        probabilities = [sum(z>>j&1 for z in votes)/len(pool) for j in range(32)]
        j = max(range(32), key=lambda i:min(probabilities[i],1-probabilities[i])) if policy=='adaptive' else 0
        y = host(wires,kind,options[j])
        check(row['trace'][n-8]==[j,probabilities[j],y],'action, forecast or reply')
        words.append(options[j])
        answers |= y<<n
        pool = [entry for entry,z in zip(pool,votes) if (z>>j&1)==y]
    check(work==row['candidate_words'],'candidate work')
    check(pool==list(exact(bitmap(words),answers,32)), 'fresh consistency')
    return evidence


def pilot(data):
    keys = list(product(range(2),CLASSES,range(2),('blind','adaptive')))
    check([(r['group'],r['case'],r['side'],r['policy']) for r in data]==keys,'membership')
    check(len(LIB)==8106 and len(set(map(checksum,LIB)))==len(LIB),'solver index')
    details = [inspect(r) for r in data]
    for g,k in product(range(2),CLASSES[:2]):
        b = [bind(g,s) for s in range(2)]
        check(truth_bits(b[0],k,first(g))==truth_bits(b[1],k,first(g)),'twins')
        check(any(host(b[0],k,w)!=host(b[1],k,w) for w in menu(g,0)),'legal separation')
        for wires in b:
            replies = {}
            for w in menu(g,0):
                replies.setdefault(w[-1],set()).add(host(wires,k,w))
            check(max(map(len,replies.values()))==2,'initial head collision')
    return dict(classes=len(LIB),trajectories=32*32,bill=sum(r['candidate_words'] for r in data),
                changed={f'{g}-{k}-{s}-{p}':d for (g,k,s,p),d in zip(keys,details) if k in CLASSES[:2]})


if __name__=='__main__':
    raw=Path('interlock/pilot.jsonl').read_bytes()
    result=pilot(list(map(json.loads,raw.splitlines())))
    result['input_sha']=hashlib.sha256(raw).hexdigest()
    print(json.dumps(result,sort_keys=True))
