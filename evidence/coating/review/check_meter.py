"""Independent arithmetic, graph and measurement reader. Python standard library."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations,product
from pathlib import Path
from random import Random
import hashlib
import json
import math
import sys

KINDS=('Keep','Flip','Offset','Single','Double')


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes) else canonical(x)).hexdigest()


def stamp(g,law):
    check(law in KINDS,'law')
    rng=Random(g)
    tile=tuple(rng.sample(range(64),17))
    a,b,s=9+rng.randrange(15),1+rng.randrange(12),2*rng.randrange(2)-1
    return tile,a,b,dict(Keep=1,Flip=-1).get(law,s)


def goals(g):
    rng=Random(830000+g)
    lines=[]
    for j in range(128):
        n=8+rng.randrange(5)
        line=[rng.randrange(64)]
        for _ in range(1,n):
            if j<64:
                token=rng.randrange(64)
            else:
                r,c=divmod(line[-1],8)
                token=((r+rng.randrange(3)-1)&7)*8+((c+rng.randrange(3)-1)&7)
            line.append(token)
        lines.append(line)
    return lines


def add(i,j,n=8):
    return ((i//n+j//n)%n)*n+(i+j)%n


def negate(i,n=8):
    return -(i//n)%n*n+(-i)%n


@lru_cache(128)
def pieces(tile,n=8):
    check(len(tile)==len(set(tile)) and all(type(i) is int and 0<=i<n*n for i in tile),'points')
    return tuple(sum(1<<add(i,j,n) for i in tile) for j in range(n*n))


def trace(law,tile,word):
    check(type(word) is list and 1<=len(word)<=12 and all(type(i) is int and 0<=i<64 for i in word),'word')
    check(len(tile)==17 and law in KINDS,'specification')
    flags=pieces(tuple(tile))
    seen_twice=seen=count=0
    result=[]
    for i,j in enumerate(word):
        if law in KINDS[:3]:
            count+=17*int(law!='Offset' or not i or word[i-1]!=j)
        else:
            seen_twice|=seen&flags[j]
            seen|=flags[j]
            count=seen.bit_count()+(seen_twice.bit_count() if law=='Double' else 0)
        result.append(count)
    return result


def value(m,a,b,s):
    return s*(b+(a*m+4)//8)


def bill(words):
    check(all(type(t) is list and 1<=len(t)<=6 and all(type(i) is int and 0<=i<64 for i in t) for t in words),'purchases')
    n=sum(map(len,words))
    return dict(resets=len(words),replies=len(words),positions=n,settings=2*n)


def assemble(law,tile=()):
    check(law in KINDS,'law')
    nodes=[['input']]
    def emit(*x):
        nodes.append(list(x))
        return len(nodes)-1
    if law in KINDS[:3]:
        init=[0]
        delta=emit('constant',17)
        if law=='Offset':
            init.append(-1)
            hit=emit('compare',0,emit('read',1))
            delta=emit('select',hit,emit('constant',0),delta)
            emit('write',1,0)
        out=emit('combine',emit('read',0),delta)
        emit('write',0,out)
    else:
        check(len(tile)==17,'stamp size')
        flags=pieces(tuple(tile))
        levels=1+int(law=='Double')
        init=[0]*(levels*16)
        # Map full shifted sets to nibbles. Each cell stores a layer of a nibble.
        ones=[int.bit_count(i) for i in range(16)]
        joined=[15&((i>>4)|i) for i in range(256)]
        both=[(i>>4)&i for i in range(256)]
        out=None
        for j in range(16):
            ink=emit('gather',0,[(r>>(4*j))&15 for r in flags])
            for k in range(levels):
                reg=j*levels+k
                address=emit('combine',emit('affine',emit('read',reg),16,0),ink)
                record=emit('gather',address,joined)
                emit('write',reg,record)
                n=emit('gather',record,ones)
                out=n if out is None else emit('combine',out,n)
                if k+1<levels:
                    ink=emit('gather',address,both)
    return canonical(dict(nodes=nodes,initial=init,out=out))


def integer(i):
    check(type(i) is int and -2**31<=i<2**31,'D01 integer')
    return i


@lru_cache(128)
def decode(raw):
    obj=json.loads(raw)
    check(raw==canonical(obj) and len(raw)<=1000000 and set(obj)=={'initial','nodes','out'},'encoding')
    initial,nodes=obj['initial'],obj['nodes']
    check(type(nodes) is list and type(initial) is list and 0<len(nodes)<=256 and len(initial)<=32,'D01 limits')
    pending=set()
    types=[]
    lengths=[]
    def ref(j,t=int):
        check(0<=integer(j)<len(types) and types[j] is t,'typed reference')
    for v in initial:
        integer(v)
    ops=[]
    for node in nodes:
        check(type(node) is list and 1<=len(node)<=5,'node')
        op,*args=node
        kind=int
        if op=='input':
            check(not args,'input')
        elif op=='constant':
            v,=args
            integer(v)
        elif op in ('read','write'):
            check(0<=integer(args[0])<len(initial),'cell')
            if op=='write':
                j,t=args
                check(j not in pending,'multiple store')
                pending.add(j)
                ref(t)
                kind=None
            else:
                check(len(args)==1,'read')
        elif op in ('combine','compare'):
            left,right=args
            ref(left)
            ref(right)
            if op=='compare':
                kind=bool
        elif op=='affine':
            i,a,b=args
            ref(i)
            integer(a)
            integer(b)
        elif op=='select':
            i,j,k=args
            ref(i,bool)
            ref(j)
            ref(k)
        elif op=='gather':
            i,table=args
            ref(i)
            check(type(table) is list and 1<=len(table)<=16384,'table length')
            lengths.append(len(table))
            for x in table:
                integer(x)
        else:
            raise ValueError('outside coating instruction subset')
        ops.append((op,args))
        types.append(kind)
    ref(obj['out'])
    charge=len(nodes)+sum(lengths)
    check(charge<=65536,'charge')
    cost=dict(nodes=len(nodes),cells=len(initial),bytes=len(raw),charge=charge,tables=len(lengths),
              entries=sum(lengths),longest=max(lengths,default=0))
    return initial,ops,obj['out'],cost


def execute(raw,word):
    initial,ops,out,_=decode(raw)
    check(type(word) is list and len(word)<=4096,'horizon')
    state=initial
    trace=[]
    for x in word:
        integer(x)
        v=[]
        future=state.copy()
        for op,a in ops:
            if op=='input':
                y=x
            elif op=='constant':
                y=a[0]
            elif op=='read':
                y=state[a[0]]
            elif op=='write':
                future[a[0]]=v[a[1]]
                y=None
            elif op=='gather':
                t=v[a[0]]
                check(0<=t<len(a[1]),'table address')
                y=a[1][t]
            elif op=='select':
                y=v[a[1]] if v[a[0]] else v[a[2]]
            elif op=='compare':
                y=v[a[0]]==v[a[1]]
            elif op=='affine':
                y=integer(v[a[0]]*a[1]+a[2])
            elif op=='combine':
                y=integer(v[a[0]]+v[a[1]])
            else:
                raise ValueError(op)
            v.append(y)
        trace.append(v[out])
        state=future
    return trace


def fit(m,y):
    check(len(m)==len(y),'calibration pairs')
    n=len(m)
    if n==0:
        return F(13,2),F(2)
    x=sum(m)
    z=sum(map(abs,y))
    delta=n*sum(i*i for i in m)-x*x
    if not delta:
        # Project onto the span of (1,constant).
        p=F(z,n*(1+m[0]*m[0]))
        return p,m[0]*p
    b=F(n*sum(i*abs(v) for i,v in zip(m,y))-x*z,delta)
    return (z-x*b)/n,b


def predict(m,coef,sign):
    b,a=coef
    return [sign*math.floor(max(0,b+a*v)+F(1,2)+F(1,10**9)) for v in m]


def score(y,q):
    d=[abs(x-t) for x,t in zip(y,q,strict=True)]
    return [sum(v<=1 for v in d),d.count(0),sum(d)]


def increment(a,d):
    return value(17+d,a,0,1)-value(17,a,0,1)


def scales():
    area=range(18)
    scales=range(9,24)
    tied=[(d,e) for a,b in combinations(scales,2) for d,e in product(area,repeat=2)
          if increment(a,d)==increment(b,e)]
    check(all(d>e or d==e<=11 for d,e in tied),'scale ordering')
    two=[increment(a,17) for a in scales]
    check(len(set(two))==15,'34−17 decoding')
    ranges=[]
    for a in scales:
        err=[8*value(17+d,a,0,1)-a*(17+d) for d in area]
        k=799*a-64*err[0]
        ranges.append([(k+64*min(err)+7)//8,(k+64*max(err))//8])
    gap=min(r[0]-q[1] for q,r in zip(ranges,ranges[1:]))
    check(gap>0,'range overlap')
    return dict(ties=len(tied),max_equal=max(i for i,j in tied if i==j),increments=two,ranges=ranges,gap=gap)


def small():
    # Enumerate all lexicographically canonical 5-subsets by testing the orbit of each.
    def canonical_shape(t):
        return min(tuple(sorted(add(i,j,4) for i in t)) for j in range(16))==t
    tiles=[p for p in combinations(range(16),5) if canonical_shape(p)]
    check(len(tiles)==273,'tiny translation orbits')
    reports={}
    for depth in (1,2):
        rows=[]
        for t in tiles:
            translated=[frozenset(add(i,j,4) for i in t) for j in range(16)]
            # Remove excess from total deposited mass by set intersections.
            auto=[len(translated[0]&s) for s in translated]
            pairs=[10-(c if depth==1 else 0) for c in auto]
            triples=[]
            for i,j in product(range(16),repeat=2):
                triple=len(translated[0]&translated[i]&translated[j])
                if depth==1:
                    loss=auto[i]+auto[j]+len(translated[i]&translated[j])-triple
                else:
                    loss=triple
                triples.append(15-loss)
            rows.append(bytes([5]+pairs+triples))
        report={}
        for n,cols in enumerate((1,17,273),1):
            samples=[r[:cols] for r in rows]
            histogram=Counter(Counter(samples).values())
            report[str(n)]=dict(classes=sum(histogram.values()),histogram=sorted(histogram.items()),
                                table=sha(b''.join(samples)))
        reports[str(depth)]=report
    return reports


def all_contacts(tile):
    f=pieces(tuple(tile))
    pairs=[(f[0]&u).bit_count() for u in f]
    triple=[(f[0]&u&v).bit_count() for u,v in product(f,repeat=2)]
    return pairs,triple


def case(g):
    tile,a,b,s=stamp(g,'Single')
    reflected=tuple(negate(i) for i in tile)
    pairs,T=all_contacts(tile)
    pairs2,U=all_contacts(reflected)
    check(pairs==pairs2 and sum(pairs)==289,'autocorrelation')
    split=next(([0,j//64,j%64] for j in range(4096) if T[j]!=U[j]),None)
    check((split is None)==(pieces(reflected)[0] in pieces(tile)),'reflection equivalence')
    q=split or [0,1,3]
    words=[[0],[0,0],[0,0,0],[0,1],[0,1,1],[0,1,2],q]
    fresh=goals(g)
    lines=words+fresh
    nonoverlap=[i for i,m in enumerate(pairs) if not m]
    for i in nonoverlap:
        check(trace('Single',tile,[0,i])==trace('Double',tile,[0,i])==[17,34],'nonoverlap')
    cases={}
    witness={}
    for law in KINDS:
        _,_,_,s=stamp(g,law)
        raw=assemble(law,tile)
        cost=decode(raw)[-1]
        m=[]
        for line in lines:
            path=execute(raw,line)
            check(path==trace(law,tile,line),'D01 intermediate counts')
            m.append(path[-1])
        y=[value(v,a,b,s) for v in m]
        check(predict(m,(b,F(a,8)),s)==y and score(y,[-z for z in y])[0]==0,'sign and identity')
        coef=fit(m[:7],y[:7])
        fitted=predict(m[7:],coef,1 if y[0]>0 else -1)
        bought=[value(trace(law,tile,z)[-1],a,b,s) for z in words]
        check(bought==y[:7],'visible data')
        probes=[]
        for line in (q,q*3):
            readings=[]
            for t in (tile,reflected):
                v=trace(law,t,line)
                check(execute(assemble(law,t),line)==v,'reflection implementation')
                readings.append(value(v[-1],a,b,s))
            probes.append(readings)
        if law in KINDS[3:]:
            check(abs(y[2]-y[5])>2,'installed collision')
            if split:
                check(all(i!=j for i,j in probes),'lost separator')
        cases[law]=dict(y=bought,reflection=probes,gap=abs(y[2]-y[5]),nodes=cost['nodes'],cells=cost['cells'],
                        charge=cost['charge'],raw=len(raw),sha=sha(raw),q=score(y[7:],fitted),truth=sha(y))
        witness[law]=dict(coefficients=list(map(str,coef)),a=a,b=b,
                          max_error=max(abs(i-j) for i,j in zip(fitted,y[7:],strict=True)))
    check(cases['Single']['y'][0]==cases['Double']['y'][0],'opening')
    check(cases['Single']['y'][:2]==cases['Offset']['y'][:2],'alias')
    old=[execute(assemble('Keep'),z)[-1] for z in fresh]
    check(predict(old,fit([],[]),1)==[value(17*len(z),16,7,1) for z in fresh],'stop')
    return dict(key=g,openings=words,bill=bill(words),split=split,autocorrelation=pairs,disjoint=nonoverlap,
                cases=cases,stop=len(fresh)),witness


def alternate(g):
    # Algebraic diagnostic on the fixed shapes, separate from the measured split.
    tile,a,b,s=stamp(g,'Single')
    inverse=tuple(map(negate,tile))
    c,T=all_contacts(tile)
    _,U=all_contacts(inverse)
    j=max(range(len(T)),key=lambda i:abs(T[i]-U[i]))
    u,v=divmod(j,64)
    d=51-c[u]-c[v]-c[add(negate(u),v)]
    readings={}
    for depth,k in enumerate(KINDS[3:],1):
        counts=[depth*(d+x) for x in (T[j],U[j])]
        y=[value(m,a,b,s) for m in counts]
        check(abs(y[0]-y[1])>2,'no tolerance gap')
        readings[k]=y
    return dict(key=g,triple=[0,u,v],contact=[T[j],U[j]],nine=readings)


def calibration_control():
    x=[[0],[0,0],[0,0,0]]+[[0,1]*3 for _ in range(4)]+[[0] for _ in range(25)]
    lo=value(102,9,1,1)
    hi=value(34,23,12,1)
    check(lo>hi,'alternating control split')
    checks={}
    # n is attainable run count for Offset, length for the two mass laws.
    for k in KINDS[:3]:
        m=([17]*3 if k=='Offset' else [17,34,51])+[102]*4+[17]*25
        levels=[17*j for j in range(1 if k=='Offset' else 8,13)]
        for cap in (16,32):
            err=Counter()
            for a,b in product(range(9,24),range(1,13)):
                for s in ((1,-1) if k=='Offset' else ((1,) if k=='Keep' else (-1,))):
                    y=[value(v,a,b,s) for v in m[:cap]]
                    out=predict(levels,fit(m[:cap],y),1 if y[0]>0 else -1)
                    err.update(abs(value(v,a,b,s)-p) for v,p in zip(levels,out,strict=True))
            check(max(err)<=1,'public control')
            checks[k+str(cap)]=dict(total=sum(err.values()),exact=err[0],worst=max(err))
    return dict(min_offset=lo,max_single=hi,grades=checks,prices={str(n):bill(x[:n]) for n in (16,32)})


def run(path):
    evidence=path.read_bytes()
    data=scales()
    rec=dict(pairs=105,max_tied=data['max_equal'],sum=799,step=data['increments'])
    tiny=small()
    rows,examples=zip(*(case(g) for g in range(71500,71508)))
    expected=dict(small=tiny,scale=rec,rows=rows)
    check(canonical(expected)+b'\n'==evidence,'preflight differs')
    summary={}
    for k in KINDS:
        graphs=[decode(assemble(k,stamp(g,k)[0]))[-1] for g in range(71500,71508)]
        costs={key:max(cost[key] for cost in graphs) for key in graphs[0]}
        fits=[r['cases'][k]['q'] for r in rows]
        summary[k]=dict(fitted=[sum(u) for u in zip(*fits)],minimum=min(v[0] for v in fits),
                        worst=max(t[k]['max_error'] for t in examples),resources=costs)
    total=sum(sum(map(len,r['openings']+goals(r['key']))) for r in rows)*len(KINDS)
    return dict(input=sha(expected),classes={k:[v[str(i)]['classes'] for i in (1,2,3)] for k,v in tiny.items()},
                executions=dict(purchases=7*40,goals=128*40,prefix_counts=total,reflected_checks=4*40,
                                no_purchase=128*8),scales=data,by_law=summary,
                disjoint=[[r['key'],r['disjoint']] for r in rows if r['disjoint']],
                extensions={k:[abs(r['cases'][k]['reflection'][1][0]-r['cases'][k]['reflection'][1][1])
                               for r in rows] for k in KINDS[3:]},
                example=examples[6]['Keep'],synthetic_control=calibration_control(),
                alternate=[alternate(g) for g in range(71500,71508)])


if __name__=='__main__':
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path('coating/preflight.json')
    print(canonical(run(path)).decode())
