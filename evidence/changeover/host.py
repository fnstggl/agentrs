"""Guarded job-cost measurements. Internal setup, prices and actions remain separate."""
from random import Random

LAWS = ('Original','Recode','Rebind','Immediate','Confirm')
OPEN = [[],[0,0]]


def world(group,kind):
    if kind not in LAWS:
        raise ValueError('unknown operation')
    r = Random(group)
    schedules = []
    while len(schedules)<3:
        demands = [r.randrange(-1,2) for _ in range(10)]
        if min(demands.count(a) for a in (-1,0,1))>=2 and demands not in schedules:
            schedules.append(demands)
    bins = [i%3 for i in range(10)]
    r.shuffle(bins)
    rates = [r.uniform(1.5,5.5) for _ in range(3)]
    offset = r.uniform(8,12)
    sign = {'Original':1,'Recode':-1}.get(kind,1-2*r.getrandbits(1))
    return dict(kind=kind,recipe=schedules if kind in LAWS[3:] else
                (bins if kind=='Rebind' else [i%3 for i in range(10)]),
                rates=rates,offset=offset,sign=sign)


def validate(jobs,limit=40):
    if (type(jobs) is not list or len(jobs)>limit or
            any(type(a) is not int or not 0<=a<10 for a in jobs)):
        raise ValueError('schedule')


def counts(spec,jobs):
    validate(jobs)
    kind,recipe = spec['kind'],spec['recipe']
    if kind in LAWS[:3]:
        v = [0,0,0]
        for job in jobs:
            v[recipe[job]] += 1
        return v
    out = []
    for row in recipe:
        changes = 0
        current,previous = 0,None
        for j in jobs:
            target = row[j]
            if target>=0 and target!=current and (kind=='Immediate' or target==previous):
                current = target
                changes += 1
            previous = target
        out.append(changes)
    return out


def bill(spec,jobs):
    v = counts(spec,jobs)
    return spec['sign']*(spec['offset']+sum(b*y for b,y in zip(v,spec['rates'],strict=True)))


def sensor(group,spec):
    noise = Random(group+400000)
    n = 0
    def charge(jobs):
        nonlocal n
        if n>=32 or (n<2 and jobs!=OPEN[n]):
            raise ValueError('quota or opening')
        validate(jobs,8)
        n += 1
        return bill(spec,jobs)+noise.gauss(0,.25)
    return charge


def costs(x):
    return dict(readings=len(x),resets=len(x),jobs=sum(map(len,x)),
                tokens=len(x)+sum(map(len,x)))


def goals(group):
    r = Random(group+900000)
    out = []
    for i in range(128):
        n = r.randint(12,32)
        w = []
        while len(w)<n:
            job = r.randrange(10)
            repeat = 1 if i<64 else r.randint(1,3)
            w.extend([job]*repeat)
        out.append(w[:n])
    return out
