"""Exhaustive prefix census and independent exact cover on the measured Block scripts."""
from collections import Counter
from itertools import permutations
import math
import random
import numpy as np
if __package__:
    from . import read_math as m
else:
    import read_math as m
check=m.check

BASIS=[0]*6+[1,2,3,3,4,4,4]+[5]*19
QUADS=('30045351211422231031100524434331','54041021350333220051442324253512')
FINAL=('11222332021002012031301132003030','00111132132021013333022202122122')
SPLITTERS=('33314325204520300254501101350534','30412245414024534345542535531405',
           '51555115520122052153223054243455')
FREE=np.array([i for i in range(1,49) if i not in (1,7)],dtype='u1')


def identify(y,h):
    raw=np.array(y)^h
    key=next((k for k,i,j in ((1,6,7),(2,7,8),(3,8,10),(4,10,13),(5,13,19))
              if not raw[i:j].any()),6)
    return 2 if raw[20] and raw[27] else 3,key


def line_cases():
    total=0
    for key in range(1,7):
        assignments=[[1,*before,u,*([1]*(6-key))]
            for before in permutations(range(2,7),key-1)
            for u in range(7,49)]
        # Complete unseen trailing slots uniquely for full-length mode tests.
        for p in assignments:
            pool=iter(sorted(set(range(1,49))-set(p)))
            for i in range(key+1,7):
                p[i]=next(pool)
        for mode in (2,3):
            reports=m.signals(mode,np.array(assignments)[:,BASIS])
            check(all(identify(row,0)==(mode,key) for row in reports),'block basis')
            total+=len(reports)
    return total


def encode(mode,pattern,steps):
    """Compute the complete response using the parity or positivity of prior visits."""
    n=len(steps)
    values=np.column_stack((np.ones(n,'u1'),np.full(n,7,'u1'),steps))[:,pattern]
    pos=((values//7).cumsum(axis=1,dtype='u1')%7)*7+(values%7).cumsum(axis=1,dtype='u1')%7
    counters=np.zeros((49,n),dtype='u1')
    counters[0]=1
    rows=np.arange(n)
    response=np.zeros(n,dtype='u4')
    for q in pos.T:
        used=counters[q,rows]
        response=(response<<1)+((used!=0) if mode==2 else used%2)
        counters[q,rows]=used+1
    return response


def census(mode,pattern,targets):
    order=list(dict.fromkeys(q for q in pattern if q>=2))
    k=len(order)
    # Enumerate every complete distinct tuple in first-appearance order.
    # This avoids simulating the native prefix recursion.
    size=math.perm(46,k)
    tail=np.indices((45,)*(k-1),dtype='u1').reshape(k-1,-1).T
    tail=tail[(np.diff(np.sort(tail,axis=1).astype(int),axis=1)>0).all(1)]
    targets=np.array(sorted(set(targets)),dtype='u4')
    codes=np.empty(size,dtype='u4')
    pools={int(v):[] for v in targets}
    position=0
    for first in FREE:
        rows=np.empty((len(tail),k),dtype='u1')
        rows[:,order[0]-2]=first
        rows[:,np.asarray(order[1:])-2]=FREE[FREE!=first][tail]
        code=encode(mode,pattern,rows)
        codes[position:position+len(code)]=code
        position+=len(code)
        for i in np.flatnonzero(np.isin(code,targets,kind='sort')):
            pools[int(code[i])].append(rows[i].tolist())
    check(position==size,'enumeration')
    codes.sort()
    codes=codes.astype(np.int64)
    records={}
    for v,pool in pools.items():
        tally=Counter(prefixes=1,proposals=len(pool))
        check(1<=len(pool)<=128,'recorded pool')
        # Every surviving encoded prefix of j keys has (46-j) P (k-j) full extensions.
        before=size
        fixed=set()
        for t,u in enumerate(pattern,1):
            fresh=u>=2 and u not in fixed
            if fresh:
                fixed.add(u)
            j=len(fixed)
            factor=math.perm(46-j,k-j)
            width=1<<(32-t)
            base=(v//width)*width
            left,right=np.searchsorted(codes,[base,base+width])
            after=int(right-left)
            check(before%factor==0 and after%factor==0,'full extensions')
            tried=before//factor
            tally['steps']+=tried
            tally['conflicts']+=(before-after)//factor
            if fresh:
                tally.update(assignments=tried,prefixes=tried)
            before=after
        check(before==len(pool),'terminal census')
        records[v]=(pool,tally)
    return records


def packed(reply,h):
    return int.from_bytes(np.packbits(np.asarray(reply)^h).tobytes(),'big')


def groups(mode,key):
    names=[j for j in range(1,48) if j!=key]
    for i in range(0,46,4):
        group=names[i:i+4]
        pattern=list(map(int,(QUADS if i<44 else FINAL)[mode-2]))
        yield group,pattern


def solve(mode,key,rows,x,y,stats):
    # Place one candidate for each group and each available vector. Algorithm X
    # branches on the least-covered column including individual displacement values.
    matrix=[]
    for j,(keys,pool) in enumerate(rows):
        for values in pool:
            matrix.append((frozenset([50+j,*values]),dict(zip(keys,values))))
    full=set(range(1,49))-{1,7}|set(range(50,50+len(rows)))
    found=[]
    def visit(left,possible,partial):
        stats['cover_nodes']+=1
        if not left:
            p=[partial[j] for j in range(48)]
            h=y[0][0]
            if np.array_equal(m.flat(m.tape([mode,p],x))^h,m.flat(y)):
                found.append(p)
            return
        coverage={i:[] for i in sorted(left)}
        for j in possible:
            for col in matrix[j][0]:
                coverage[col].append(j)
        for j in min(coverage.values(),key=len):
            active,assignment=matrix[j]
            following=[k for k in possible if active.isdisjoint(matrix[k][0])]
            visit(left-active,following,{**partial,**assignment})
    visit(full,list(range(len(matrix))),{0:1,key:7})
    check(len(found)==1,'non-singleton support')
    return found[0]


def evaluate(t,census_by_kind,stats):
    x,y,events,work=(t[k] for k in ('x','y','events','work'))
    lag,h=m.open_mode(y)
    charged=Counter(orders=32,replies=968,moves=1032)
    def event(i,w,kind,**details):
        check(x[i]==w and events[i]==dict(before=m.sha([x[:i],y[:i],w]),kind=kind,**details),'event')
    for i in (0,1):
        event(i,m.OPEN[i],'opening')
    if lag>=0:
        first=2
        model=[lag,[]]
        answer=dict(control=lag)
        results={16:answer,32:answer}
    else:
        first=27
        event(2,BASIS,'line')
        mode,key=identify(y[2],h)
        rows=[]
        for i,(names,code) in enumerate(groups(mode,key),3):
            event(i,[[0,key,*names][j] for j in code],'block',basis=key,mode=mode)
            pool,price=census_by_kind[mode,len(names)][packed(y[i],h)]
            charged.update(price)
            rows.append((names,pool))
        model=[mode,solve(mode,key,rows,x[:15],y[:15],stats)]
        check(np.array_equal(m.flat(m.tape(model,x))^h,m.flat(y)),'late consistency')
        digest=m.sha([model[1]])
        event(15,random.Random(636892).choices(range(48),k=32),'joint',
              count=1,complete=True,pairs=1,pool=digest)
        charged.update(witness_trials=1,witness_traces=1)
        before=dict(charged)
        for i,(names,pool) in enumerate(rows[:-1],16):
            for j,code in enumerate(SPLITTERS):
                pattern=np.array(list(map(int,code)))
                charged.update(split_tests=1,split_traces=len(pool))
                values=np.array([[1,7,*z] for z in pool])[:,pattern]
                signals=m.signals(mode,values)
                expected=[sum(int(bit)<<k for k,bit in enumerate(sig)) for sig in signals]
                if len(set(expected))==len(pool):
                    break
            check(len(set(expected))==len(pool),'split failure')
            event(i,np.asarray([0,key,*names])[pattern].tolist(),'separate',choice=j,count=len(pool),
                  expected=m.sha(expected))
        results={}
        for cap,price in ((16,before),(32,charged)):
            pricing={k:v for k,v in price.items() if k not in
                     ('orders','replies','moves','witness_trials','witness_traces')}
            results[cap]=dict(basis=key,count=1,retained=1,complete=True,fallback=False,pool=digest,
                          initial=[len(pool) for _,pool in rows],work=pricing)
        stats.update(singleton=1)
    for i in range(first,32):
        event(i,random.Random(648251+i).sample(range(48),32),'cover',control=lag if lag>=0 else None)
    check(all(work[k]==v for k,v in charged.items()),'prefix charges')
    stats.update(charged)
    return model,results


def verify(rows):
    stats=Counter(basis_trials=line_cases())
    tables={}
    for mode in (2,3):
        tapes=[t for t in rows if t['k']==m.LAWS[mode+1]]
        for kind,pattern,idx in ((4,QUADS[mode-2],range(3,14)),(2,FINAL[mode-2],[14])):
            targets=[packed(t['y'][i],t['y'][0][0]) for t in tapes for i in idx]
            tables[mode,kind]=census(mode,list(map(int,pattern)),targets)
            stats.update(exhaustive=math.perm(46,kind))
    decoded={(t['g'],t['k']):evaluate(t,tables,stats) for t in rows}
    return stats,decoded


def fit(expected,issue,n):
    model,logs=expected
    check(issue['spec']==model and set(issue['work'])==set(logs[n]),'block release')
    for field,value in logs[n].items():
        if field=='work':
            check(all(issue['work']['work'][k]==v for k,v in value.items()),'block fit cost')
        else:
            check(issue['work'][field]==value,'block estimator')
