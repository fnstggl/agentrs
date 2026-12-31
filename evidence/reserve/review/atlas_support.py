"""Reconstruct anonymous Fill domains and exhaust the remaining Cartesian products."""
from collections import Counter
from functools import lru_cache
from itertools import product
from math import prod,log

if __package__:
    from . import bench_records as records
else:
    import bench_records as records
h,check=records.h,records.check


class Template:
    def __init__(self):
        self.domains = {j:set(h.PAIRS) for j in h.CLASSES}
        self.blocks = {}
        self.strips, self.tests, self.extra, self.width = 0,0,0,0
        self.hits,self.contacts = Counter(),Counter()
        self.late = 0

    def offer(self):
        base = [j for j,b in self.blocks.items() for _ in b]
        if self.strips<6 and self.width<9:
            scores = {}
            for j,d in self.domains.items():
                counts = Counter(sum(b>=self.width for b in pair) for pair in d)
                if counts[1]+counts[2]:
                    scores[j] = (counts[1]+.06*counts[2])/len(d)-.04*self.hits[j]
            if scores:
                pairs = [j for j in sorted(scores,key=scores.get,reverse=True) for _ in range(2)]
                w = base+pairs[:2*((14-len(base))//2)]
                return 0,w+[0]*(14-len(w))
        labels = [self.width]*10
        for block in self.blocks.values():
            for i in block:
                labels[i] = block.start
        score = {}
        for j,d in self.domains.items():
            freq = Counter((labels[u],labels[v]) for u,v in d)
            if len(freq)>1:
                s = .003*self.contacts[j]
                for key in sorted(freq):
                    p = freq[key]/len(d)
                    s -= p*log(p)
                score[j] = s
        if not score:
            return 2,None
        j = max(score,key=score.get)
        return 1,[j,j]+base+[0]*(12-len(base))

    def digest(self):
        return dict(domains=list(map(len,self.domains.values())),width=self.width,
                    discovery=self.strips,tests=self.tests,strips=self.late,adaptive=self.extra,
                    recognized=int(self.strips>0))

    def ingest(self,phase,word,y):
        if phase==0:
            check(all(y[:self.width]),'discovery template')
            previous,collect = set(),True
            for off in range(self.width,13,2):
                j = word[off]
                if not j:
                    break
                pair = y[off:off+2]
                check(word[off+1]==j and pair[0]>=pair[1],'strip')
                amount = sum(pair)
                self.hits[j]+=1
                if collect:
                    pool = self.domains[j]
                    pool = {p for p in pool if sum(i>=self.width for i in p)==amount}
                    if amount==2 and self.width and self.strips<4:
                        collect=False
                    if collect and amount:
                        block=range(self.width,self.width+amount)
                        pool = {p for p in pool if set(block)<=set(p)}
                        if self.width==2 and amount==1:
                            pool = {p for p in pool if 0 in p}
                        check(j not in self.blocks and block.stop<=10,'new block')
                        self.blocks[j]=block
                        self.width=block.stop
                    self.domains[j]=pool
                if not collect:
                    self.contacts.update(previous|{j})
                    self.late+=1
                previous.add(j)
            self.strips+=1
        elif phase==1:
            j=word[0]
            check(word[1]==j and sum(y[:2])==2,'saturation')
            for block in self.blocks.values():
                missing=len(block)-sum(y[2+i] for i in block)
                self.domains[j]={p for p in self.domains[j] if len(set(p).intersection(block))==missing}
            self.tests+=1
        else:
            check(phase==2,'policy')
            self.extra+=1
        while True:
            forced=[next(iter(d)) for d in self.domains.values() if len(d)==1]
            check(len(set(forced))==len(forced) and all(self.domains.values()),'domains feasible')
            shrink=[d for d in self.domains.values() if len(d)>1 and d.intersection(forced)]
            if not shrink:
                return
            for d in shrink:
                d.difference_update(forced)


def behavior(m):
    return tuple(sorted(tuple(j for j,pair in enumerate(m[1]) if i in pair) for i in h.BENCHES))


def pool_key(m):
    names={}
    return tuple(names.setdefault(i,len(names)) for pair in m[1] for i in pair)


def exhaustive(template,x,y):
    """No native branch tests. Filter distinct assignments by literal Hall decisions."""
    domains=list(map(sorted,template.domains.values()))
    count=prod(map(len,domains))
    check(count<=1000000,'review tractability')
    kept=[]
    distinct=0
    # Discovery words first for speed. Doubled admissions are literally replayed.
    pairs=list(zip(x[2:],y[2:],strict=True))
    for jobs in product(*domains):
        if len(set(jobs))!=24:
            continue
        distinct+=1
        m='fill',jobs
        if all(h.play(w,m)==v for w,v in pairs):
            check(h.evaluate(x,m)==b''.join(y),'all paid decisions')
            kept.append(m)
    check(kept,'nonempty exact support')
    return kept,dict(cartesian=count,injections=distinct,feasible=len(kept))


@lru_cache(None)
def proxies():
    # Reproduce the public synthetic selection stream, separate from any goals.
    state=4421735557
    mask=2**64-1
    def draw(n):
        nonlocal state
        state ^= (state<<13)&mask
        state ^= state>>7
        state ^= (state<<17)&mask
        return (state*n)>>64
    words=[]
    for i in range(192):
        pool=list(h.CLASSES)
        for j in range(24,1,-1):
            k=draw(j)
            pool[j-1],pool[k] = pool[k],pool[j-1]
        words.append(tuple(pool[draw(7 if i%2 else 24)] for _ in range(24)))
    return tuple(words)


def medoid(bank,chosen):
    values={pool_key(m):int.from_bytes(h.evaluate(proxies(),m),'little') for m in bank}
    costs={key:sum((v^other).bit_count() for other in values.values()) for key,v in values.items()}
    minimum=min(costs.values())
    check(costs[pool_key(chosen)]==minimum,'representative choice')
    return dict(total=minimum,ties=list(costs.values()).count(minimum),size=len(values))


def confirm(kept,work,first,word=None):
    unique={pool_key(m):m for m in kept}
    check(work['fits']==len(unique)==work['retained']==work['exact'] and first in kept,'full bank')
    if word is not None:
        rows=[h.display(h.play(word,m),work['invert']) for m in unique.values()]
        check(all(abs(p-sum(col)/len(rows))<=1.e-12
                  for p,col in zip(work['p'],zip(*rows),strict=True)),'full-bank forecast')
