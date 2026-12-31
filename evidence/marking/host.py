"""Reference behavior via suffix matches, independent of program execution."""
import re
import numpy as np
from .port import OPEN,word,price,check
from .records import DESIGNS,RULES,archive,measure,require,digest,canonical


def install(g,k):
    require(k in RULES,'rule')
    rng=np.random.default_rng(g)
    params=rng.permutation(12)[:9].tolist()
    return params,int(k=='Invert') if k in ('Keep','Invert') else int(rng.integers(2))


def marks(k,ids,flip,w):
    if k in ('Keep','Invert','Rewire'):
        j=ids[-1] if k=='Rewire' else 0
        return [((a>>j)&1)^flip for a in w]
    # One character per input position. High bits indicate which brackets can match.
    def annotate(t):
        z=(t>>ids[-1])&1
        for j in (0,2,4,6):
            i,h=ids[j:j+2]
            z=2*z+int(bool(t&(1<<i)) and not t&(1<<h))
        return chr(65+z)
    text=''.join(map(annotate,w))
    require(k in ('Sequence','Concurrent'),'law')
    # The alphabet includes [ and ] so escape every member in character classes.
    def escaped(bit,b=True):
        return '['+re.escape(''.join(chr(65+i) for i in range(32) if bool(i&bit)==b))+']'
    a,b,c,d,e=escaped(8),escaped(4,False)+'*',escaped(2),escaped(1,False)+'*',escaped(16)
    regex=[a+b+c+d+e] if k=='Sequence' else [a+b+e,c+d+e]
    tests=[re.compile(q+'$') for q in regex]
    return [int(all(t.search(text,0,i) for t in tests))^flip for i in range(1,len(text)+1)]


def sticky(data,g):
    rng=np.random.default_rng(g)
    flags=1<<np.arange(12)
    update=(rng.random((len(data),data.shape[1]-1,12))<.4)@flags
    for j in range(1,data.shape[1]):
        mask=update[:,j-1]
        data[:,j]=(data[:,j]&mask)|(data[:,j-1]&~mask)
    return data


def schedule(g,b):
    require(b in DESIGNS,'buyer')
    data=np.random.default_rng(g+100000).integers(4096,size=(30,8))
    if b=='persistent':
        sticky(data,g+110000)
    return OPEN+data.tolist()


def port(g,k):
    ids,flip=install(g,k)
    def answer(w):
        word(w)
        return marks(k,ids,flip,w)
    return answer


def buy(x,answer):
    y=[]
    orders=[]
    for j,w in enumerate(x):
        word(w)
        prefix=digest(canonical([x[:j],y,w]))
        y.append(answer(w))
        orders.append(dict(commit=prefix,reply=digest(canonical(y[-1]))))
    check(x,y)
    return dict(x=x,y=y,sha=digest(canonical([x,y])),orders=orders,
                prices={str(n):price(n) for n in (16,32)})


def fixed(g,k,b):
    answer=port(g,k)
    v,c=measure(lambda:buy(schedule(g,b),answer))
    return dict(g=g,k=k,**v,cost=c)


def goals(g,k):
    ids,flip=install(g,k)
    x=np.random.default_rng(g+200000).integers(4096,size=(128,24))
    sticky(x[64:],g+210000)
    x=x.tolist()
    return dict(x=x,y=[marks(k,ids,flip,w) for w in x])


def unit(g,k):
    v,c=measure(goals,g,k)
    return dict(g=g,k=k,**v,cost=c)


if __name__=='__main__':
    for b in DESIGNS:
        archive('tapes-'+b,lambda g,k:fixed(g,k,b))
    archive('goals',unit)
