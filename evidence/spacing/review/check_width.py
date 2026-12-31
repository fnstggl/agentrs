"""Independent evidence reader for the local width problem. Python + NumPy."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations,product
from pathlib import Path
from random import Random
import hashlib
import json
import math
import sys

import numpy as np

KINDS=('Keep','Flip','Repeat','Touch','Fuse')


def check(x,msg):
    if not x:
        raise ValueError(msg)


def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes) else canonical(x)).hexdigest()


def font(g,kind):
    r=Random(g)
    e=[j%9 for j in range(18)]
    r.shuffle(e)
    ab=(80+r.randrange(33),8+r.randrange(17),16+r.randrange(17))
    sign=2*r.randrange(2)-1
    return kind,e,ab,dict(Keep=1,Flip=-1).get(kind,sign)


def goals(g):
    r=Random(4700000+g)
    def line(runs):
        word=[]
        for i in range(24+r.randrange(25)):
            j=word[-1]>>1 if runs and i and r.getrandbits(1) else r.randrange(18)
            word.append(j*2+r.getrandbits(1))
        return word
    return [line(j>=64) for j in range(128)]


def measurements(words,kind,edges):
    # Maximum cardinality matching on a path equals greedy size from the left.
    out=[]
    for word in words:
        check(0<len(word)<=48 and all(type(u) is int and 0<=u<2*len(edges) for u in word),'line')
        count=prior=0
        for i,j in zip(word,word[1:]):
            p,q=i>>1,j>>1
            if kind=='Repeat':
                count+=int(p==q)
            elif kind in ('Touch','Fuse') and edges[p]%3==edges[q]//3:
                if kind=='Touch':
                    count+=1
                else:
                    prior,count=count,max(count,1+prior)
            else:
                prior=count
        out.append((len(word),sum(t&1 for t in word),count))
    return out


def value(z,scale,sign):
    n,b,j=z
    a,d,c=scale
    return sign*((n*a+b*d-j*c+4)//8)


def bill(lines):
    sizes=[len(w) for w in lines]
    check(all(1<=n<=16 for n in sizes),'purchase horizon')
    return dict(glyphs=sum(sizes),weight_settings=sum(sizes),lengths=sizes,
                resets=len(lines),replies=len(lines))


def assemble(kind,edges):
    """Recreate the canonical byte stream without the application compiler."""
    check(kind in KINDS,'model')
    nodes=[['input'],['gather',0,[1,65]*18]]
    initial=[0]
    inc=1
    def emit(*t):
        nodes.append(list(t))
        return len(nodes)-1
    if kind in KINDS[2:]:
        initial.insert(0,-1)
        if kind=='Repeat':
            left=right=emit('gather',0,[i>>1 for i in range(36)])
        else:
            check(len(edges)==18 and all(type(e) is int and 0<=e<9 for e in edges),'edges')
            left=emit('gather',0,[e//3 for e in edges for _ in range(2)])
            rhs=['gather',0,[e%3 for e in edges for _ in range(2)]]
            right=nodes.index(rhs) if rhs in nodes else emit(*rhs)
        match=emit('compare',left,emit('read',0))
        correction=emit('select',match,emit('constant',4096),emit('constant',0))
        inc=emit('combine',inc,correction)
        carry=emit('select',match,emit('constant',-1),right) if kind=='Fuse' else right
        emit('write',0,carry)
    index=len(initial)-1
    out=emit('combine',emit('read',index),inc)
    emit('write',index,out)
    return canonical(dict(nodes=nodes,initial=initial,out=out))


def execute(raw,words):
    """Typed straight-line D01 subset. Stores are simultaneous. Reset each row."""
    body=json.loads(raw)
    check(raw==canonical(body) and set(body)=={'nodes','initial','out'},'canonical structure')
    nodes=body['nodes']
    check(len(nodes)<=256 and len(body['initial'])<=32,'graph limits')
    results=[]
    for word in words:
        check(0<len(word)<=48 and all(type(t) is int and 0<=t<36 for t in word),'inputs')
        state=body['initial'][:]
        for token in word:
            values=[]
            stores={}
            def pick(i,kind=int):
                check(0<=i<len(values) and type(values[i]) is kind,'edge')
                return values[i]
            for node in nodes:
                op,*args=node
                if op=='input':
                    y=token
                elif op=='read':
                    y=state[args[0]]
                elif op=='write':
                    cell,ref=args
                    check(0<=cell<len(state) and cell not in stores,'write')
                    stores[cell]=pick(ref)
                    y=None
                elif op=='gather':
                    r,table=args
                    addr=pick(r)
                    check(0<=addr<len(table),'table index')
                    y=table[addr]
                elif op=='compare':
                    y=pick(args[0])==pick(args[1])
                elif op=='select':
                    y=pick(args[1] if pick(args[0],bool) else args[2])
                elif op=='constant':
                    y=args[0]
                elif op=='combine':
                    y=pick(args[0])+pick(args[1])
                else:
                    raise ValueError(op)
                check(y is None or type(y) is bool or (type(y) is int and -(2**31)<=y<2**31),'integer')
                values.append(y)
            terminal=pick(body['out'])
            for k,v in stores.items():
                state[k]=v
        row=tuple((terminal>>(6*i))&63 for i in range(3))
        check(terminal<64**3 and row[0]==len(word) and row[1]<=row[0] and row[2]<row[0],'packing')
        results.append(row)
    return results


def reduce_system(matrix):
    rows=[[F(k) for k in row] for row in matrix]
    i=0
    for col in range(len(rows[0])-1):
        pivot=next((j for j in range(i,len(rows)) if rows[j][col]),None)
        if pivot is None:
            continue
        rows[i],rows[pivot]=rows[pivot],rows[i]
        rows[i]=[v/rows[i][col] for v in rows[i]]
        for j,r in enumerate(rows):
            if j!=i and r[col]:
                rows[j]=[v-r[col]*w for v,w in zip(r,rows[i],strict=True)]
        i+=1
    return rows[:i]


def fit(z,y):
    if not z:
        return 0,(F(12),F(2),F(-3))
    cols=list(zip(*z))
    def dot(a,b):
        return sum(v*w for v,w in zip(a,b,strict=True))
    # Rational normal equations. Project onto the row space for minimum norm.
    rows=reduce_system([[dot(a,b) for b in cols]+[dot(a,map(abs,y))] for a in cols])
    reduced=[r[:-1] for r in rows]
    aux=reduce_system([[dot(a,b) for b in reduced]+[rows[i][-1]] for i,a in enumerate(reduced)])
    w=tuple(dot(c,[r[-1] for r in aux]) for c in zip(*reduced))
    return len(rows),w


def predict(z,w,sign):
    return [sign*math.floor(max(0,sum(u*v for u,v in zip(row,w,strict=True)))+F(1,2)+F(1,10**9))
            for row in z]


def score(values,truth):
    errors=[abs(u-v) for u,v in zip(values,truth,strict=True)]
    return [sum(v<=1 for v in errors),errors.count(0),sum(errors)]


def large(g):
    edges=font(g,'Touch')[1]
    u=next(i for i,v in enumerate(edges) if v in (0,4,8))
    v=next(i for i,s in enumerate(edges) if s not in (0,4,8))
    if edges[v]%3==edges[u]//3:
        v=next(i for i,s in enumerate(edges) if s%3!=edges[u]//3)
    x=[[0],[1],[2*u]*2,[2*v,2*u],[2*u]*3]
    words=x+goals(g)
    rows={}
    for kind in KINDS:
        _,_,abc,flag=font(g,kind)
        counts=measurements(words,kind,edges)
        raw=assemble(kind,edges)
        check(counts==execute(raw,words),'all terminal counts')
        truth=[value(z,abc,flag) for z in counts]
        y=truth[:5]
        rank,w=fit(counts[:5],y)
        rec=predict(counts[5:],w,1 if sum(y)>=0 else -1)
        terms=[F(a,8) for a in (abc[0],abc[1],-abc[2])]
        oracle=predict(counts[5:],terms,flag)
        known=score(oracle,truth[5:])
        wrong=score([-q for q in oracle],truth[5:])
        vm=json.loads(raw)
        rows[kind]=dict(bytes=len(raw),graph=sha(raw),cells=len(vm['initial']),nodes=len(vm['nodes']),
                        truth=sha(truth),exact=known[1],wrong=wrong[0],rank=rank,y=y,
                        refit=score(rec,truth[5:]))
        check(known==[128,128,0] and wrong[0]==0,'known versus reversed')
        if kind in ('Touch','Fuse'):
            check(rank==3 and abs(y[2]-y[3])>=2,'pair discrepancy')
    check(rows['Keep']['y'][2]==rows['Keep']['y'][3],'installed tie')
    a,b=(rows[k]['y'] for k in KINDS[3:])
    check(a[:4]==b[:4] and abs(a[4]-b[4])>=2,'overlap')
    return dict(key=g,lines=x,charges=bill(x),rows=rows)


def controls():
    x=[[0],[1]]
    e=list(range(9))*2
    z=execute(assemble('Keep',e),x)
    singleton=[[value(v,(96,b,24),1) for v in z] for b in (16,24)]
    probes=[[0],[2],[0,2]]
    joint=[]
    for e1 in (e,[1,0]+e[2:]):
        observed=execute(assemble('Touch',e1),probes)
        check(observed==measurements(probes,'Touch',e1),'joint bits')
        joint.append([value(v,(96,16,24),1) for v in observed])
    z=execute(assemble('Keep',e),goals(61599))
    truth=[value(v,(96,16,24),1) for v in z]
    return dict(joint=joint,singletons=singleton,stop=score(predict(z,fit([],[])[1],1),truth))


def representatives():
    # Name the three colors by order of first occurrence on successive edges.
    def canonical_row(row):
        if row[0]>=3:
            return False
        return next(c for p in row for c in divmod(p,3) if c)!=2
    rows=np.asarray([p for p in permutations(range(9)) if canonical_row(p)],dtype='u1')
    relation=(rows[:,:,None]%3==rows[:,None,:]//3).reshape(len(rows),81)
    keys=np.packbits(relation,axis=1).view('V11')
    check(len(rows)==len(np.unique(keys))==60480,'distinct relation count')
    return rows


@lru_cache(1)
def lookup():
    # Bit i means boundary i is eligible. Dropping or consuming the first
    # boundary reduces the remaining problem by one or two positions.
    free=[0]
    for mask in range(1,32768):
        free.append(max(free[mask//2],(mask%2)+free[mask//4]))
    return np.array([[z.bit_count() for z in range(32768)],free],dtype='u1')


def signatures(bindings,lines):
    # Shape is law by representative by line.
    out=np.empty((2,len(bindings),len(lines)),dtype='u1')
    for i,word in enumerate(lines):
        ids=np.asarray(word)//2
        relation=bindings[:,ids[:-1]]%3==bindings[:,ids[1:]]//3
        packed=np.packbits(relation,axis=1,bitorder='little').copy().view('<u2').reshape(-1)
        out[:,:,i]=lookup()[:,packed]
    return out


def scales(words,y):
    # Forward calculation for every scale and every legal boundary count.
    targets=Counter()
    for a,b,c in product(range(80,113),range(8,25),range(16,33)):
        if (a+4)//8!=y[0] or (a+b+4)//8!=y[1]:
            continue
        signature=[]
        for line,label in zip(words[2:],y[2:],strict=True):
            offset=a*len(line)+b*sum(t%2 for t in line)+4
            hits=[j for j in range(len(line)) if (offset-c*j)//8==label]
            if not hits:
                break
            check(len(hits)==1,'single count per scale')
            signature.append(hits[0])
        else:
            targets[tuple(signature)]+=1
    return targets


def small(key,rows):
    r=Random(87000+key)
    words=[[0],[1]]+[[r.randrange(18) for _ in range(16)] for _ in range(30)]
    counts=signatures(rows,words[2:])
    actual=list(range(9))
    Random(key).shuffle(actual)
    cases={}
    for kind in KINDS[3:]:
        _,_,scale,_=font(key,kind)
        truth=[value(z,scale,1) for z in measurements(words,kind,actual)]
        report={}
        for n in (16,32):
            index=scales(words[:n],truth[:n])
            laws={}
            for label,table in zip(KINDS[3:],counts,strict=True):
                nrows=total=0
                for bits,multiplicity in index.items():
                    compatible=int((table[:,:len(bits)]==bits).all(axis=1).sum())
                    nrows+=compatible
                    total+=multiplicity*compatible
                laws[label]=[nrows,total]
            check(laws[kind][1]>0,'true law missing')
            report[str(n)]=dict(scales=sum(index.values()),codes=len(index),laws=laws)
        cases[kind]=dict(y=truth,report=report)
    return dict(key=key,x=words,charges=bill(words),cases=cases)


def run(path):
    raw=path.read_bytes()
    rows=representatives()
    cases=[large(g) for g in range(61200,61208)]
    tiny=[small(g,rows) for g in (61500,61501)]
    expected=dict(assignments=len(rows),cases=cases,small=tiny,controls=controls())
    check(canonical(expected)+b'\n'==raw,'preflight record changed')
    aggregates={}
    for kind in KINDS:
        fits=[v['rows'][kind] for v in cases]
        aggregates[kind]=dict(exact=sum(v['exact'] for v in fits),
                              refit=[sum(a) for a in zip(*(v['refit'] for v in fits))],
                              wrong=sum(v['wrong'] for v in fits))
    return dict(record=sha(expected),counts=aggregates,relations=[len(rows),math.factorial(18)//(2**9*6)],
                controls=expected['controls'],witnesses=sum(len(c['lines']) for c in cases)*5,
                goals=sum(v['exact'] for v in aggregates.values()),
                small={v['key']:{k:o['report'] for k,o in v['cases'].items()} for v in tiny})


if __name__=='__main__':
    p=Path(sys.argv[1] if len(sys.argv)>1 else 'spacing/preflight.json')
    print(canonical(run(p)).decode())
