"""Fork a synthetic bench after 24 rounds without buying the prefix a second time."""
from random import Random
from .design import pair,conflict
from .records import archive,digest,canonical,measure,read,require,path
from .interface import history,costs,validate
from . import host


def words():
    rng = Random(481823)
    def tree():
        a,b,c,d = rng.sample(range(4),4)
        w = [2*a+rng.getrandbits(1)]
        for i,j in ((a,b),(b,c),(c,d)):
            w.append(pair(rng.randrange(5),i,j))
        return w
    prefix = [[],[0,1]]+[tree() for _ in range(22)]
    ending = [conflict(0),conflict(1)]+[[0,2,pair(k)] for k in range(5)]+[conflict(2)]
    return prefix+ending,prefix+[tree() for _ in range(8)]


def paths(g,k):
    env = host.world(g,k)
    rng = Random(g+100000)
    x,nx = words()
    def response(w):
        validate(w)
        return int(rng.random()<host.rate(env,w)/20)
    y = list(map(response,x[:24]))
    state = rng.getstate()
    real = y+list(map(response,x[24:]))
    rng.setstate(state)
    neutral = y+list(map(response,nx[24:]))
    history(x,real)
    history(nx,neutral)
    return dict(x=x,nx=nx,y=real,ny=neutral,sha=digest(canonical([x,real])),
                bill=dict(prefix=costs(x[:24]),actual=costs(x),neutral=costs(nx),
                          total=costs(x+nx[24:])))


def buy(g,k):
    output,cost = measure(paths,g,k)
    return dict(output,g=g,k=k,cost=cost)


def pool(g,k,t):
    blocked = {tuple(w) for law in host.LAWS for key in ('x','nx') for w in t[g,law][key]}
    require(t[g,'Mesh']['y'][:24]==t[g,'Stop']['y'][:24],'changed twin divergence')
    require(t[g,'Mesh']['ny']==t[g,'Stop']['ny'],'neutral divergence')
    initial,x,excluded = host.goals(g,blocked)
    env = host.world(g,k)
    return dict(g=g,k=k,initial=initial,x=x,excluded=excluded,digest=digest(canonical(x)),
                truth=[host.rate(env,w) for w in x])


if __name__=='__main__':
    archive('late-tapes',buy)
    t = read('late-tapes')
    archive('late-goals',lambda g,k:pool(g,k,t))
