"""An opaque filename selector. All answers come from Python's fnmatchcase.
The prefix of a file is a seven-letter slug. No file system access."""
from fnmatch import fnmatchcase
from random import Random

D=7
CHARS='abcdefgh'
KINDS=('one','two','other','keep','invert','exception')

def charset(seed):
    r=Random(41*seed+91)
    x=list(range(8))
    r.shuffle(x)
    return [tuple(x[i:i+2]) for i in range(0,8,2)]

def device(groups,seed,kind):
    r=Random(seed)
    base=tuple(r.randrange(8) for _ in range(D))
    a=list(range(D))
    r.shuffle(a)
    if kind=='practice':
        count=r.choice((1,2,3,4))
        n,m=(count,0) if r.randrange(2) else (0,count)
    else:
        n,m=dict(one=(1,2),two=(2,2),other=(1,3),keep=(0,1),invert=(0,1),exception=(1,2))[kind]
    if kind in ('keep','invert'):
        a[0]=0
    masks=[tuple(range(8)) for _ in base]
    for j in a[:n]:
        masks[j]=(base[j],)
    for j in a[n:n+m]:
        masks[j]=next(g for g in groups if base[j] in g)
    if kind=='exception':
        j=a[n]
        masks[j]=masks[j]+(r.choice([c for c in range(8) if c not in masks[j]]),)
    patt=''.join('?' if len(g)==8 else '['+''.join(CHARS[c] for c in g)+']' for g in masks)+'.dat'
    def answer(word):
        assert len(word)==D
        return int(fnmatchcase(''.join(CHARS[c] for c in word)+'.dat',patt)) ^ int(kind=='invert')
    def tests(n,exclude):
        # Balanced challenges. Perturb one constrained field in a positive file.
        q=Random(98765431+seed*317)
        seen=set(exclude)
        pos,neg=[],[]
        for _ in range(100*n):
            w=tuple(q.choice(g) for g in masks)
            j=q.choice(a[:n_req])
            v=w[:j]+(q.choice([c for c in range(8) if c not in masks[j]]),)+w[j+1:]
            if w in seen or v in seen:
                continue
            assert answer(w)!=answer(v)
            pos.append(w)
            neg.append(v)
            seen.update((w,v))
            if len(pos)==n:
                return pos+neg
        raise ValueError('test capacity')
    n_req=n+m
    return base,answer,tests
