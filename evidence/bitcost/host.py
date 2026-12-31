"""Reset, append interleaved measurements and report the total charge."""
from random import Random
from .interface import opening,validate

LAWS = ('Raw','Reverse','Level','Delta','Trend')


def site(g,k):
    if k not in LAWS:
        raise ValueError('law')
    rand = Random(g)
    owners = [i//6 for i in range(36)]
    rand.shuffle(owners)
    constant = rand.randint(1,15)
    fee,unit = rand.uniform(24,40),rand.uniform(.9,1.1)
    sign = 1-2*rand.getrandbits(1)
    return dict(law=k,groups=owners,level=constant if k=='Level' else 0,fee=fee,
                unit=unit,sign={'Raw':1,'Reverse':-1}.get(k,sign))


def encode(s,word):
    validate(word,24)
    streams = [[0,0] for _ in range(6)]
    bits = 0
    for token in word:
        ch,value = divmod(token,16)
        history = streams[s['groups'][ch]]
        if s['law']=='Delta':
            forecast = history[-1]
        elif s['law']=='Trend':
            forecast = 2*history[-1]-history[-2]
        else:
            forecast = s['level']
        residual = value-forecast
        index = 2*residual if residual>=0 else -2*residual-1
        gamma = format(index+1,'b')
        bits += len(gamma)*2-1
        history.append(value)
    return bits


def clean(s,w):
    return s['sign']*(s['fee']+s['unit']*encode(s,w))


def sensor(g,k):
    s = site(g,k)
    r = Random(g+100000)
    n = 0
    def ask(w):
        nonlocal n
        validate(w)
        if n>=32 or (n<2 and w!=opening()[n]):
            raise ValueError('quota')
        n+=1
        return clean(s,w)+r.gauss(0,.12)
    return ask


def goals(g):
    r = Random(g+800000)
    return [[r.randrange(576) for _ in range(r.randint(18,24))] for _ in range(128)]
