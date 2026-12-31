"""Constructive calibration by restored star tests and subset containment."""
from collections import Counter,defaultdict
from itertools import combinations
from functools import lru_cache
import hashlib
import json

OPEN=[[0]*32,[1]*32]
PAIRS=[sum(1<<i for i in v) for v in combinations(range(7),2)]
LARGE=[sum(1<<i for i in v) for v in combinations(range(7),4)]+[127^(1<<i) for i in range(7)]
FULL=(1<<42)-1
TRIPLES=((0,1,2),(0,3,4),(1,3,5))
THREE=[sum(1<<j for j in t) for t in TRIPLES]
CODES=[tuple((q>>j)&1 for q in THREE) for j in range(7)]
CONTAINS=[sum(1<<j for j,u in enumerate(LARGE) if (u^v).bit_count()==2) for v in PAIRS]


def digest(a):
    return hashlib.sha256(json.dumps(a,sort_keys=True,separators=(',',':'),
                          allow_nan=False).encode()).hexdigest()


def check(a):
    if not a:
        raise ValueError('incompatible restored-star observations')


def mask(*bits):
    return sum(1<<i for i in bits)


def project(p,h):
    return (p&((1<<h)-1))|((p>>(h+1))<<h)


@lru_cache(None)
def next_edge(row):
    # All distance-six alternatives share the same path at this stage.
    z=row.bit_count()
    return min((abs(z-2*(v&row).bit_count()),i) for i,v in enumerate(CONTAINS))[1]


def layouts(labels,short_first=False):
    """Return batches of star tests. A transition costs one or two extra keys."""
    buckets=defaultdict(list)
    for item,state in labels.items():
        j=next_edge(state)
        q=state&CONTAINS[j]
        if q and q!=state:
            buckets[j].append(item)
    plan=[]
    order=[]
    last=None
    size=0
    for a,tests in sorted(buckets.items(),key=lambda x:(len(x[1]),x[0])):
        for t in tests:
            price=2 if last is None or a==last else 3+int(bool(PAIRS[a]&PAIRS[last]))
            if size+price>32 or (short_first and not plan and len(order)==10):
                plan.append((size,order))
                order=[]
                size=0
                price=2
            order.append((a,t))
            size+=price
            last=a
    if order:
        plan.append((size,order))
    return plan


def star(a,x):
    return [v for key in x for v in (a,key)]


class StopPrefix(Exception):
    pass


class Buyer:
    def __init__(self,ask):
        self.ask=ask
        self.events=[]
        self.x=[]
        self.y=[]
        self.sign=0
        self.mode=None
        self.hidden=6
        self.work=Counter()
        self.known={0:0}  # extended bit set -> opaque key
        self.states={}
        self.parity=[]

    def buy(self,w,role,n=0):
        check(0<len(w)<=32 and all(type(i) is int and 0<=i<64 for i in w))
        w=w+[w[-1]]*(32-len(w))
        event=dict(before=digest([self.x,self.y,w]),role=role,comparisons=n)
        result=self.ask(w.copy())
        check(len(result)==32 and all(type(z) is int and z in (0,1) for z in result))
        self.x.append(w)
        self.events.append(event)
        self.y.append(result.copy())
        if len(self.y)==1:
            self.sign=result[0]
        self.work.update(orders=1,moves=34,readings=32,star_tests=n)
        return [z^self.sign for z in result]

    def find(self):
        self.mode=None
        for w in OPEN:
            self.buy(w,'calibration')
        self.mode=0 if (self.y[0][1]^self.sign) else 1
        for start in range(1,64,16):
            items=list(range(start,min(start+16,64)))
            reply=self.buy(star(0,items),'neighbors',len(items))
            if start==1:
                close=[]
                outer=[]
            for q,v in zip(items,reply[1::2]):
                (close if v else outer).append(q)
        if not close:
            return
        check(len(close)==21 and len(outer)==42)
        self.states=dict.fromkeys(outer,FULL)
        self.landmarks(close)
        check(len(self.known)==22 and set(self.known)=={0,*PAIRS})
        for depth in range(7):
            batch=layouts(self.states,short_first=depth==1)
            for index,(length,tasks) in enumerate(batch):
                self.containment(depth,index,length,tasks)
        check(len(self.parity)==3 and len(self.x)==30)
        check(self.mode!=3 or tuple(self.parity) in CODES)
        self.finish()

    def landmarks(self,near):
        k=self.known
        a=near[0]
        other=near[1:]
        z=self.buy(star(a,other[:16]),'first-star',16)
        e=dict(zip(other[:16],z[1::2]))
        b=next(i for i in other[:16] if not e[i])
        k[mask(0,1)]=a
        k[mask(2,3)]=b
        rest=[q for q in other if q!=b]
        z=self.buy(star(b,rest[:16]),'disjoint-star',16)
        f=dict(zip(rest[:16],z[1::2]))
        # Restore the first star, then jump to its nonneighbor.
        first=star(a,other[16:])+[a]
        second=star(b,rest[16:])+[b]
        z=self.buy(first+second+[0,0,a],'star-and-law',7)
        e.update(zip(other[16:],z[1:len(first):2]))
        f.update(zip(rest[16:],z[len(first)+1:len(first)+len(second):2]))
        self.mode=2+z[len(first)+len(second)+2]
        cross=[q for q in rest if e[q] and f[q]]
        arms=[q for q in rest if e[q]!=f[q]]
        right=[q for q in rest if not(e[q] or f[q])]
        check([len(cross),len(arms),len(right)]==[4,12,3])
        u=cross[0]
        k[mask(0,2)]=u
        d,g,h=right
        k[mask(4,5)]=d
        k[mask(4,6)]=g
        k[mask(5,6)]=h
        items=arms+cross[1:]
        z=self.buy(star(u,items),'cross',15)
        adjacent=dict(zip(items,z[1::2]))
        k[mask(1,3)]=next(q for q in cross[1:] if not adjacent[q])
        twins=[q for q in cross[1:] if adjacent[q]]
        check(len(twins)==2)
        z=self.buy(star(d,arms),'outside-one',12)
        first=dict(zip(arms,z[1::2]))
        left=next(q for q in arms if e[q] and adjacent[q])
        z=self.buy(star(g,arms)+[g,b,left,twins[0]],'outside-two',13)
        second=dict(zip(arms,z[1:24:2]))
        k[mask(0,3)]=twins[1-z[27]]
        k[mask(1,2)]=twins[z[27]]
        for t in arms:
            i=(0 if e[t] else 2)+(1-adjacent[t])
            j=4 if first[t] and second[t] else 5 if first[t] else 6
            k[mask(i,j)]=t

    def containment(self,depth,index,length,tasks):
        w=[]
        items=[]
        last=None
        k=self.known
        for j,t in tasks:
            host=PAIRS[j]
            if last is not None and last!=host:
                w.append(k[last])
                if host&last:
                    bridge=next(u for u in PAIRS if not u&(host|last))
                    w.append(k[bridge])
            w.extend([k[host],t])
            items.append((len(w)-1,j,t))
            last=host
        check(len(w)==length)
        # The first two tests share order 15. The third is in order 16.
        extra=TRIPLES[:2] if depth==0 and index==2 else TRIPLES[2:] if depth==1 and index==0 else ()
        probes=[]
        for a,b,c in extra:
            w.extend([0,0,k[mask(a,b)],k[mask(a,c)],k[mask(b,c)]])
            probes.append(len(w)-1)
        z=self.buy(w,'containment-'+str(depth+1),len(tasks))
        for pos,j,t in items:
            self.states[t]&=CONTAINS[j] if z[pos] else FULL^CONTAINS[j]
            check(self.states[t])
        self.parity.extend(z[j] for j in probes)
        if self.mode==3 and len(self.parity)==3:
            self.hidden=CODES.index(tuple(self.parity))

    def finish(self):
        far=[]
        for t,row in self.states.items():
            if row.bit_count()==1:
                k=LARGE[row.bit_length()-1]
                self.known[k]=t
            else:
                check(row==FULL^(2**35-1))
                far.append(t)
        check(len(far)==7 and len(self.known)==57)
        u,v,w=[self.known[127^b] for b in THREE]
        first=star(u,far)+[u]
        z=self.buy(first+star(v,far),'six-one',14)
        q=self.buy(star(w,far),'six-two',7)
        for i,t in enumerate(far):
            code=z[2*i+1],z[len(first)+2*i+1],q[2*i+1]
            col=CODES.index(code)
            self.states[t]=1<<(35+col)
            self.known[127^(1<<col)]=t
        check(len(self.known)==64)

    def result(self):
        try:
            self.find()
        except StopPrefix:
            pass
        if self.mode<2:
            return [self.mode,[]],dict(complete=True,work=dict(self.work))
        labels=[-1]*64
        for u,t in self.known.items():
            labels[t]=u
        occupied={}
        # At a partial deadline, complete only the measured memberships.
        def place(t,seen):
            q=self.states[t]
            while q:
                v=q&-q
                q-=v
                self.work['matching_steps']+=1
                if v in seen:
                    continue
                seen.add(v)
                if v not in occupied or place(occupied[v],seen):
                    occupied[v]=t
                    return True
            return False
        for t in sorted(self.states,key=lambda j:self.states[j].bit_count()):
            check(place(t,set()))
        for flag,t in occupied.items():
            labels[t]=LARGE[flag.bit_length()-1]
        p=[project(u,self.hidden) for u in labels]
        check(sorted(p)==list(range(64)))
        return [self.mode,p],dict(complete=all(s.bit_count()==1 for s in self.states.values()),
                 work=dict(self.work),omitted=self.hidden,disclosure=self.parity,
                 choices=[s.bit_count() for s in self.states.values()])


def active(ask):
    a=Buyer(ask)
    a.find()
    while len(a.x)<32:
        a.buy([(13*len(a.x)+7*i)%64 for i in range(32)],'control')
    return dict(x=a.x,y=a.y,events=a.events,work=dict(a.work))


def solve(x,y):
    check(len(x)==len(y) and len(x) in (16,32))
    it=iter(zip(x,y,strict=True))
    def replay(word):
        row=next(it,None)
        if row is None:
            raise StopPrefix()
        check(row[0]==word)
        return row[1]
    a=Buyer(replay)
    spec,bill=a.result()
    while len(a.x)<len(x):
        a.buy([(13*len(a.x)+7*i)%64 for i in range(32)],'control')
    bill['work']=dict(a.work)
    return spec,bill
