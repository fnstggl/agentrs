"""Conditional completion of the rated primitives. No device or grading access."""
from itertools import permutations,product
from functools import lru_cache
from math import factorial
from random import Random
import numpy as np
from lab.infix import TABLE,STYLE,check
from work.route import canonical,digest

CODES = (1,5,6,0,4,3,2)
ORDER = tuple(permutations(range(3)))
M = 6**7
BASIC = ['immediate',list(range(21))]


def primitive(x,y):
    check(len(x)==len(y) and len(x)>=2 and x[0]==[1] and y[0] in (1,5))
    reverse = y[0]==5
    d = [6-z if reverse else z for z in y]
    for i,w in enumerate(x[1:],1):
        if w!=[1,7*i+5]:
            break
    else:
        i = len(x)
    n = min(i-1,21)
    known = [CODES.index(z) for z in d[1:n+1]]
    free = [j for j in range(7) for _ in range(3-known.count(j))]
    check(len(known)+len(free)==21)
    return reverse,d,known,free


def positions(meaning):
    used = [0]*7
    pos = []
    for name in meaning:
        check(used[name]<3)
        pos.append(3*name+used[name])
        used[name] += 1
    return pos


def fixed(meaning):
    seen = positions(meaning)
    return ['immediate',[n+7*(j%3) for n,j in zip(meaning,seen)]]


@lru_cache(1)
def ranks():
    z = np.arange(M)
    order = np.array(ORDER,dtype=np.int8)
    return np.hstack([order[z//6**k%6] for k in range(7)])


def reduce_word(ops,digits,rules,right):
    """Reduce adjacent operands across successively weaker binding levels."""
    v = list(digits)
    pairs = list(zip(rules,ops))
    for level in (2,1,0):
        while any(a==level for a,_ in pairs):
            candidates = [i for i,(a,b) in enumerate(pairs) if a==level]
            i = candidates[-1 if right and level==0 else 0]
            _,op = pairs.pop(i)
            v[i:i+2] = [int(TABLE[op,v[i],v[i+1]])]
    check(len(v)==1)
    return v[0]


def filter_late(style,meaning,words,d):
    pos = positions(meaning)
    alive = np.arange(M if style!='immediate' else 1)
    work = lookups = 0
    for word,response in zip(words,d,strict=True):
        if not len(alive):
            break
        ids = [t//7-1 for t in word[1:]]
        digits = [v%7 for v in word]
        ops = [meaning[j] for j in ids]
        if style=='immediate':
            lookups += 1
            work += 1
            if reduce_word(ops,digits,[2]*len(ops),False)!=response:
                alive = alive[:0]
        else:
            # At most five operator occurrences, so the trit table is small.
            lookup = np.array([reduce_word(ops,digits,L,style=='pending')
                               for L in product(range(3),repeat=len(ops))])
            code = np.zeros(len(alive),dtype=np.int32)
            for j in ids:
                code = 3*code+ranks()[alive,pos[j]]
            work += len(alive)
            lookups += len(lookup)
            alive = alive[lookup[code]==response]
    return alive,dict(checks=work,patterns=lookups,hash=digest(alive.astype('<i4').tobytes()))


@lru_cache(1)
def mock():
    rng = Random(16096350)
    return [[rng.randrange(7)]+[7*(rng.randrange(21)+1)+rng.randrange(7) for _ in range(n)]
            for n in (6,7,9,12) for _ in range(256)]


def bank(x,y):
    flag,d,known,free = primitive(x,y)
    early = len(x)==16
    check(len(known)==15 if early else len(known)>=20)
    rng = np.random.default_rng(16196350 if early else 16296350)
    count = factorial(len(free))
    for j in range(7):
        count //= factorial(free.count(j))
    tail = 1+len(known)
    records = {}
    bank,weight = [],[]
    for style in STYLE:
        if early:
            left = M*count
            trials = 512
            bills = dict(checks=0,patterns=0,hash=None)
            for _ in range(trials):
                meaning = known+rng.permutation(free).tolist()
                if style=='immediate':
                    row = fixed(meaning)
                else:
                    levels = ranks()[rng.integers(M),positions(meaning)].astype(int)
                    row = [style,(7*levels+meaning).tolist()]
                bank.append(row)
        else:
            meaning = known+free
            pos = positions(meaning)
            ids,bills = filter_late(style,meaning,x[tail:],d[tail:])
            left = len(ids)*(M if style=='immediate' else 1)
            if len(ids)>512:
                ids = rng.choice(ids,512,replace=False)
            trials = len(ids)
            for i in ids:
                if style=='immediate':
                    bank.append(fixed(meaning))
                else:
                    bank.append([style,(7*ranks()[i,pos].astype(int)+meaning).tolist()])
        if trials:
            check((left*512)%trials==0)
            weight += [left*512//trials]*trials
        records[style] = dict(count=left,represented=trials,**bills)
    check(len(bank)==len(weight)>0)
    return bank,weight,flag,records,fixed(known+free)


def choose(x,y,predict):
    pool,weight,reverse,detail,direct = bank(x,y)
    matches = (predict([BASIC],[reverse],x)[0]==y).all()
    if matches:
        # The installed atom has mass 2*21!, dominating the ENTIRE
        # remaining conditional support at every occurrence.
        check(2*factorial(21)>sum(weight)//512)
        pool.insert(0,BASIC)
        weight.insert(0,2*factorial(21)*512)
    check(np.all(predict(pool,[reverse]*len(pool),x)==y))
    if matches:
        top,bill = 0,dict(profiles=0,decision='dominant atom')
    else:
        z = predict(pool,[reverse]*len(pool),mock())
        votes = np.zeros((len(mock()),7),dtype=np.int64)
        ix = np.arange(len(mock()))
        check(sum(weight)*len(mock())<2**63)
        np.add.at(votes,(ix,z),np.array(weight)[:,None])
        agreement = votes[ix,z].sum(1)
        top = int(agreement.argmax())
        bill = dict(profiles=int(z.size),decision='agreement',
                    best=int(agreement[top]),scale=sum(weight)*len(mock()),
                    utilities=digest(agreement.astype('<i8').tobytes()))
    return pool[top],direct,dict(strata=detail,top=top,flag=reverse,installed=bool(matches),
        bank=digest(canonical([pool,weight])),size=len(pool),**bill)
