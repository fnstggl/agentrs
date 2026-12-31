"""Local total width meter. No dependency on graph code or inference."""
from random import Random

KINDS = ('Keep', 'Flip', 'Repeat', 'Touch', 'Fuse')


def font(key, kind):
    if kind not in KINDS:
        raise ValueError('unknown font')
    r = Random(key)
    edges = list(range(9))*2
    r.shuffle(edges)
    params = r.randint(80,112), r.randint(8,24), r.randint(16,32)
    sign = r.choice((-1,1))
    return kind, edges, params, {'Keep':1,'Flip':-1}.get(kind,sign)


def detail(spec, line):
    kind, edges, (a,b,c), sign = spec
    n = len(line)
    if not 1 <= n <= 48 or any(type(t) is not int or not 0 <= t < 2*len(edges) for t in line):
        raise ValueError('invalid line')
    glyph = [t//2 for t in line]
    weight = sum(t%2 for t in line)
    joined = []
    i = 0
    while i+1 < n and kind not in ('Keep','Flip'):
        u,v = glyph[i:i+2]
        if (u == v if kind == 'Repeat' else edges[u]%3 == edges[v]//3):
            joined.append(i)
            if kind == 'Fuse':
                i += 1
        i += 1
    return (n,weight,len(joined)), sign*((a*n+b*weight-c*len(joined)+4)//8)


def port(spec):
    def measure(line):
        if type(line) is not list or not 1 <= len(line) <= 16:
            raise ValueError('purchase length')
        return detail(spec,line)[1]
    return measure


def goals(key):
    r = Random(4700000+key)
    result = []
    for i in range(128):
        word = []
        for _ in range(r.randint(24,48)):
            g = word[-1]//2 if i>=64 and word and r.getrandbits(1) else r.randrange(18)
            word.append(2*g+r.getrandbits(1))
        result.append(word)
    return result


def charges(words):
    sizes = [len(w) for w in words]
    return dict(resets=len(words), replies=len(words), lengths=sizes, glyphs=sum(sizes),
                weight_settings=sum(sizes))
