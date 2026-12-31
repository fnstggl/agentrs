"""Examiner-side meter. Local integer units send outputs upward on the current clock."""
from random import Random
from .port import model,request,unpack
from lab.graph import check


def world(g,k):
    r = Random(g)
    wire = list(range(27))
    r.shuffle(wire)
    j,sign = r.randrange(1,27),r.getrandbits(1)
    if k in ('Flat','Flip'):
        return model('flat'), int(k=='Flip')
    if k=='Tap':
        return model('tap',tap=j), sign
    check(k in ('Drop','Carry'))
    return model(k.lower(),wire),sign


def evaluate(env,u):
    setup,sign = env
    kind = setup['kind']
    request(u,len(u))
    left = [0]*13
    answer = []
    for v in u:
        if kind=='flat':
            value = sum(v)//27
        elif kind=='tap':
            value = (sum(v[1:])+v[setup['tap']])//27
        else:
            signals = [v[i] for i in setup['order']]
            for j in range(13):
                total = left[j]+sum(signals[3*j:3*j+3])
                reading,rem = divmod(total,3)
                if kind=='carry':
                    left[j] = rem
                signals.append(reading)
            value = signals[-1]
        answer.append(7-value if sign else value)
    return answer


def device(env):
    n = 0
    def submit(tokens):
        nonlocal n
        check(n<32)
        u = unpack(tokens)
        n += 1
        return evaluate(env,u)
    return submit


def goals(g):
    r = Random(g+200000)
    def row():
        return [r.randrange(8) for _ in range(27)]
    result = [[row() for _ in range(12)] for _ in range(64)]
    for _ in range(64):
        v = [row()]
        for _ in range(11):
            v.append([max(0,min(7,z+r.choice([-1,0,1]))) for z in v[-1]])
        result.append(v)
    return result
