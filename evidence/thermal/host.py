"""Synthetic eight-zone airflow. Private graph and random perturbations."""
from random import Random

KINDS=('mix','lag','keep','recode')
BASE=[[j,j,0] for j in range(8)]


def clean(graph,weights,tape):
    if not 1<=len(tape)<=16:
        raise ValueError('duration')
    x=z=[0]*8
    y=[]
    for u in tape:
        if len(u)!=8 or not all(type(j) is int and -1<=j<=1 for j in u):
            raise ValueError('command')
        new=[]
        for i,(p,q,d) in enumerate(graph):
            supply=2*(z if d else x)[p]+x[q]
            new.append(round((3*x[i]+supply+16*u[i])/8))
        x,z=new,x
        y.append(sum(t*w for t,w in zip(x,weights,strict=True)))
    return y


def draw(h):
    rng=Random(5234123+h)
    w=[1,1,2,2,3,3,4,4]
    rng.shuffle(w)
    g=[rng.sample([j for j in range(8) if j!=i],2)+[0] for i in range(8)]
    lag=[r.copy() for r in g]
    for i in rng.sample(range(8),3):
        lag[i][2]=1
    a,b,c=[rng.randint(-8,8) for _ in range(3)]
    while c==a:
        c=rng.randint(-8,8)
    return w,dict(mix=(g,b),lag=(lag,b),keep=(BASE,a),recode=(BASE,c))


def stream(h,key,n,steps=8):
    r=Random(f'heat/control/{h}/{key}')
    return [[[r.randrange(-1,2) for j in range(8)] for t in range(steps)] for i in range(n)]


def noise(h,noisy,n=32):
    r=Random(f'heat/noise/{h}')
    return [[r.getrandbits(4).bit_count()-2 if noisy else 0 for i in range(8)] for t in range(n)]


def public(h):
    a=stream(h,'opening',8)
    a[0][:-1]=[[0]*8 for t in range(7)]
    fixed=[[[v if j==i else 0 for j in range(8)] for v in [1,1,1,0,-1,-1,0,0]] for i in range(8)]
    return a,fixed,[stream(h,f'options/{j}',24) for j in range(8)],stream(h,'late',16)


def instrument(g,w,b,errors):
    def ask(x):
        if len(x)!=8:
            raise ValueError('illegal purchase')
        y=clean(g,w,x)
        e=next(cursor)
        return [b]+[b+r+s for r,s in zip(y,e,strict=True)]
    cursor=iter(errors)
    return ask
