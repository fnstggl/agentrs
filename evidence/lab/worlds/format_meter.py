"""A four-level instrument, driven by Python string operations. Host only."""
import csv
from random import Random
from itertools import groupby

def channel(h):
    return Random(f'meter/wiring/{h}').sample(range(4),4)

def instrument(h,seed,kind):
    symbols=channel(h)
    rng=Random(f'meter/keys/{seed}')
    keys=rng.sample(range(4),4)
    rng=Random(f'meter/macros/{seed}/{kind}')
    if kind=='csv':
        macros=['x',',','"','\\']
        rng.shuffle(macros)
        for j in rng.sample(range(4),2):
            macros[j]+=rng.choice(['x',',','"','\\','",',',,'])
        opts=dict(escapechar='\\',doublequote=bool(rng.randrange(2)))
        def measure(s):
            row=next(csv.reader([s],**opts))
            return max(0,len(row)-1)
    elif kind=='lines':
        macros=['x','\r','\n','\r\n']
        rng.shuffle(macros)
        for j in rng.sample(range(4),2):
            macros[j]+=rng.choice(['x','\r','\n','\r\n','\nx','\r\r'])
        def measure(s):return len(s.splitlines())
    elif kind=='runs':
        macros=['a','b','c','d']
        rng.shuffle(macros)
        for j in rng.sample(range(4),2):
            macros[j]+=rng.choice('abcd')
        # A deliberately noncumulative sensor. Count the trailing run only.
        def measure(s):
            if not s:return 0
            return min(3,len(s)-len(s.rstrip(s[-1])))
    elif kind in ('keep','relabel'):
        macros=['a','b','c','d']
        if kind=='relabel':symbols=symbols[1:]+symbols[:1]
        def measure(s):return 'abcd'.index(s[-1]) if s else 0
    elif kind in ('practice','unrelated'):
        macros=['a','b','aa','ab']
        rng.shuffle(macros)
        motif=rng.choice(['a','b','aa','ab','ba','bb'])
        def measure(s):
            if kind=='practice':return s.count(motif)
            return min(3,len(s)-len(s.rstrip(motif[0])))
    else:raise ValueError(kind)
    buttons=[macros[i] for i in keys]
    def trace(w):
        assert all(a in range(4) for a in w)
        text=''.join(buttons[a] for a in w)
        end=0
        y=[symbols[measure('')%4]]
        for a in w:
            end+=len(buttons[a])
            y.append(symbols[measure(text[:end])%4])
        return y
    return trace

def words(key,n,L):
    rng=Random(key)
    return [tuple(rng.choices(range(4),k=L)) for _ in range(n)]

def setup(seed):
    return words(f'meter/setup/{seed}',8,6)

def questions(seed):
    return words(f'meter/grade/{seed}',2048,14)+words(f'meter/stress/{seed}',256,48)
