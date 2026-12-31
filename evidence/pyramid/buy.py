"""The buyer sees ordered public frames and replies. The judge is a separate caller."""
from random import Random
from itertools import combinations
import sys
from .port import history,pack_word,OPEN,prices,request
from .records import archive,measure,digest,canonical,require
from . import stars


def sequence(b,submit):
    x,y,log = [],[],[]
    r = Random(413801)
    pairs = list(combinations(range(27),2))
    Random(413802).shuffle(pairs)
    if b=='rival':
        from .rival import choose
    for n in range(32):
        info = {}
        if n<2:
            u = OPEN[n]
        elif b=='uniform':
            u = [[r.randrange(8) for _ in range(27)] for _ in range(4)]
        elif b=='fixed':
            j = 4*(n-3)
            u = stars.DIAGNOSTIC if n==2 else [
                stars.pulse(*pairs[i],1 if i%2==0 else 3) for i in range(j,j+4)]
        elif b=='stars':
            u,info = stars.choose(x,y)
        elif b=='rival':
            v = choose(x,y)
            u,info = v if isinstance(v,tuple) else (v,{})
        else:
            raise ValueError(b)
        request(u)
        word = pack_word(u)
        log.append(dict(before=digest(canonical([x,y,word,info])),info=info))
        y.append(submit(word))
        x.append(u)
    history(x,y,32)
    return dict(x=x,y=y,sha=digest(canonical([x,y])),log=log,
                prices={str(n):prices(n) for n in (16,32)})


def collect(g,k,b):
    from .host import device,world
    env = device(world(g,k))
    (d,cost) = measure(sequence,b,env)
    return dict(g=g,k=k,**d,cost=cost)


def goals(g,k):
    from .host import goals as draw,evaluate,world
    def make():
        setup = world(g,k)
        x = draw(g)
        return x,[evaluate(setup,u) for u in x]
    (x,y),cost = measure(make)
    return dict(g=g,k=k,x=x,y=y,cost=cost)


def replay(t,b):
    def run():
        idx = 0
        def respond(w):
            nonlocal idx
            require(w==pack_word(t['x'][idx]),'changed action')
            idx += 1
            return t['y'][idx-1].copy()
        v = sequence(b,respond)
        require(idx==32 and all(t[k]==q for k,q in v.items()),'nonidentity')
        return digest(canonical(v))
    sha,cost = measure(run)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],repeat=sha,actions=0,cost=cost)


if __name__=='__main__':
    b = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv)>2 else 0
    if b=='goals':
        archive('goals',goals,limit)
    elif b.startswith('audit-'):
        from .records import read
        d = read('tapes-'+b[6:])
        archive(b,lambda g,k:replay(d[g,k],b[6:]),limit)
    else:
        archive('tapes-'+b,lambda g,k:collect(g,k,b),limit)
