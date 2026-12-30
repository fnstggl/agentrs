"""Private side of a synthetic stream-processing benchmark. No learner imports."""
from random import Random


def gate(rng):
    # Reject inessential pins and very skewed lights.
    while True:
        t = rng.randrange(256)
        if 3 <= t.bit_count() <= 5 and all(any(bit(t,i) != bit(t,i^j)
                    for i in range(8)) for j in (1,2,4)):
            return t


def bit(x,i):
    return (x >> i) & 1


def lab(key):
    # Previous installations share parts, never an instruction naming a part.
    r = Random(f"factory-{key}")
    return [gate(r) for _ in range(3)]


def device(key, serial, kind):
    r = Random(f"relay-{key}/{serial}/{kind}")
    bag = lab(key)
    pins = r.sample(range(8), 8)
    def apply(t,a,b,c):
        return bit(t, 4*a+2*b+c)
    def part(t,x):
        return apply(t,*x)
    if kind in ('keep','relabel'):
        return sum((bit(c,0) ^ int(kind=='relabel'))<<c for c in range(256))
    # Challenge panels change wiring and introduce a previously undemonstrated
    # outer operation. One stress panel replaces the interior operation too.
    first = gate(r) if kind=='alien' else r.choice(bag)
    second = r.choice(bag)
    root = r.choice(bag) if kind=='practice' else gate(r)
    def answer(c):
        x = [bit(c,p) for p in pins]
        a = part(first, x[:3])
        b = part(second,x[3:6]) if kind=='bridge' else x[3]
        return apply(root, a, b, x[6])
    return sum(answer(c)<<c for c in range(256))


def observe(table, word):
    suffix = 0
    out = []
    for token in word:
        if type(token) != int or not 0 <= token < 4:
            raise ValueError('not a command')
        suffix = (4*suffix+token) % 256
        out.append(bit(table,suffix))
    return out


def past(key,n=20):
    # No access to tables by the learner. Fully commission earlier installations
    # with ordinary four-command sequences. Cost includes earlier readouts.
    for i in range(n):
        t = device(key,i,'practice')
        yield [(w,observe(t,w)) for w in
               ([c//64,(c//16)%4,(c//4)%4,c%4] for c in range(256))]


def schedule(key,serial):
    r = Random(f"public-{key}/{serial}")
    return [[r.randrange(4) for _ in range(length)]
            for length in [5]*8+[7]*16]


def portable(key, serial, second, paired=False):
    """New installation. A latent part recurs under new pins and new output law.
    The first installation has a single hidden gate. Subsequent installations
    compose it with an independently drawn part from the earlier factory.
    Pair control uses another first installation, without a routing label.
    """
    bank = lab(key)
    new = gate(Random(f"undocumented-{key}/{serial}/{paired}"))
    r = Random(f"downstream-{key}/{serial}/{second}/{paired}")
    pos = r.sample(range(8),8)
    root,other = gate(r),r.choice(bank)
    def answer(c):
        x=[bit(c,p) for p in pos]
        a=bit(new,4*x[0]+2*x[1]+x[2])
        b=bit(other,4*x[3]+2*x[4]+x[5]) if second else x[3]
        return bit(root,4*a+2*b+x[6])
    return sum(answer(c)<<c for c in range(256))
