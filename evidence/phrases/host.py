"""Local independent simulator. Tile lengths are decided from actual layout costs."""
from random import Random
from .port import check,word


def draw(r,n=24,size=4):
    active = list(range(1,n+1))
    order = active.copy()
    r.shuffle(order)
    permissions = {}
    for start in range(0,n,size):
        common = set(r.sample(active,n//2))
        other = sorted(set(active)-common)
        for item in order[start:start+size]:
            lost = r.choice(sorted(common))
            new = r.choice(other)
            permissions[item] = common-{lost}|{new}
    return permissions


def install(g,k):
    r = Random(g)
    rel = draw(r)
    glyph = r.randrange(1,25)
    sign = 1-2*r.getrandbits(1)
    if k in ('Line','Flip'):
        return 'line',None,(-1 if k=='Flip' else 1)
    if k=='Key':
        return 'key',glyph,sign
    check(k in ('Optimal','Suffix'))
    return k.lower(),rel,sign


def amounts(rule,allowed,w):
    if rule in ('key','line'):
        return [4-int(a==allowed) for a in w]
    def lengths(i):
        if i<2:
            return (1,)
        if i>=3:
            middle = w[i-2]
            if middle in allowed.get(w[i-3],()) and middle in allowed.get(w[i-1],()):
                if rule=='suffix':
                    return (3,)
                if w[i-1] in allowed.get(middle,()):
                    return (3,2,1)
                return (3,1)
        if w[i-1] in allowed.get(w[i-2],()):
            return (2,) if rule=='suffix' else (2,1)
        return (1,)
    costs = [0,4,5,8]
    total = [0]
    for j in range(1,len(w)+1):
        total.append(min(total[j-p]+costs[p] for p in lengths(j)))
    return [v-u for u,v in zip(total,total[1:])]


def evaluate(env,w):
    word(w,len(w))
    rule,allowed,sign = env
    return [sign*v for v in amounts(rule,allowed,w)]


def device(env):
    n = 0
    def submit(w):
        nonlocal n
        word(w)
        check(n<32)
        n += 1
        return evaluate(env,w)
    return submit


def goals(g):
    r = Random(g+200000)
    orders = [[r.randrange(1,25) for _ in range(44)] for _ in range(64)]
    for _ in range(64):
        subset = r.sample(range(1,25),8)
        orders.append([r.choice(subset) for _ in range(44)])
    return orders
