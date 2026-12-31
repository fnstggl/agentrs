"""The measurement uses ordinary deposit counts. No solver imports."""
from random import Random

KINDS = ('Keep','Flip','Offset','Single','Double')


def source(key,kind):
    if kind not in KINDS:
        raise ValueError('unknown law')
    r = Random(key)
    tile = r.sample(range(64),17)
    a,b,s = r.randint(9,23),r.randint(1,12),r.choice((-1,1))
    return kind,tile,a,b,{'Keep':1,'Flip':-1}.get(kind,s)


def goals(key):
    r = Random(830000+key)
    jobs = []
    for i in range(128):
        n = r.randint(8,12)
        w = [r.randrange(64)]
        for j in range(n-1):
            if i<64:
                w.append(r.randrange(64))
            else:
                a,b = divmod(w[-1],8)
                w.append(8*((a+r.randint(-1,1))%8)+(b+r.randint(-1,1))%8)
        jobs.append(w)
    return jobs


def detail(spec,word):
    if type(word) is not list or not 1<=len(word)<=12 or any(type(x) is not int or not 0<=x<64 for x in word):
        raise ValueError('illegal print')
    k,tile,a,b,s = spec
    board = [[0]*8 for _ in range(8)]
    last = None
    for token in word:
        if k=='Offset' and last==token:
            continue
        last = token
        dr,dc = divmod(token,8)
        for t in tile:
            r,c = divmod(t,8)
            board[(r+dr)%8][(c+dc)%8] += 1
    limit = {'Single':1,'Double':2}.get(k,len(word))
    quantity = sum(min(x,limit) for row in board for x in row)
    return quantity,s*(b+(a*quantity+4)//8)


def port(spec):
    def measure(word):
        if len(word)>6:
            raise ValueError('overlong purchase')
        return detail(spec,word)[1]
    return measure


def charges(words):
    n = sum(len(w) for w in words)
    return dict(resets=len(words),replies=len(words),positions=n,settings=2*n)
