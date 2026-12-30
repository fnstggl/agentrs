"""Host for CSV and shell-like tokenization. No command execution."""
from random import Random
import csv,shlex
from itertools import product
KINDS=('csv','shell','keep','inverse')
A=6
def draw(seed,block,n,length,alphabet):
    rng=Random(f'state/{seed}/{block}')
    ids=rng.sample(range(len(alphabet)**length),n)
    return [tuple(alphabet[(v//len(alphabet)**j)%len(alphabet)] for j in range(length)) for v in ids]

def maps(seed):
    rng=Random(f'state/{seed}/macro')
    layout=rng.sample(range(A),A)
    inventory=['x',',','"','\\',"'"]
    extra=[''.join(z) for n in (1,2,3,4) for z in product(inventory,repeat=n)]
    tail=rng.sample([s for s in extra if s not in ['x',',x','"','\\']],2)
    keys=['x',',x','"','\\',*tail]
    return layout,[keys[i] for i in layout]

def prior(seed):
    order,_=maps(seed)
    return [
        [(1^s^int(k==1),s^int(k==1)) for k in order] for s in (0,1)]

def read(kind,s):
    if kind=='csv':
        return len(next(csv.reader([s],escapechar=chr(92))))%2
    if kind=='shell':
        try:return len(shlex.split(s.replace(',',' '),posix=True,comments=False))%2
        except ValueError:return 0
    raise ValueError(kind)

def service(seed,kind):
    layout,keys=maps(seed)
    if kind in ('keep','inverse'):
        def reply(w):
            h=int(kind=='keep')
            out=[]
            for a in w:
                h^=int(layout[a]==1)
                out.append(h)
            return tuple(out)
        return reply
    def reply(w):
        s='x'
        out=[]
        for a in w:
            s+=keys[a]
            out.append(read(kind,s))
        return tuple(out)
    return reply

def samples(seed):
    layout,_=maps(seed)
    start=[layout.index(i) for i in (0,1)]
    return draw(seed,'initial',8,12,start)+draw(seed,'tape',24,12,list(range(A)))

def goals(seed):
    return draw(seed,'test',128,24,list(range(A)))
