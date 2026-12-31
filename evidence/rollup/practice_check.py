"""Rebuild short-language practice and counterfactual returns from public receipts."""
from collections import Counter, defaultdict
from itertools import combinations_with_replacement, product
import json
from pathlib import Path
from random import Random
import sys

import numpy as np
from lab.rollup import build
from rollup.visibility_check import canonical, digest, execute, require

BIN = ('add', 'sub', 'min', 'max')
WIN = ('lag', 'delta', 'sum3', 'min3', 'max3')
OP = dict(add=np.add, sub=np.subtract, min=np.minimum, max=np.maximum)
T = np.arange(8)
LAG = (T[None,:] == T[:,None]+1).astype(np.int64)
SUM = (np.triu(np.ones((8,8),dtype=int)) - np.triu(np.ones((8,8),dtype=int),3))
TRANS = dict(lag=LAG, delta=np.eye(8,dtype=int)-LAG, sum3=SUM)
FOCUS = np.maximum(0, T[:,None]-np.arange(3))


def unary(name, z):
    if name in TRANS:
        return z @ TRANS[name]
    windows = np.take(z,FOCUS,axis=-1)
    return windows.min(-1) if name=='min3' else windows.max(-1)


def evaluate(t,x,sub=None):
    if t is None:
        return sub
    if isinstance(t,int):
        return x[:,:,t]
    left = evaluate(t[1],x,sub)
    if len(t)==2:
        return unary(t[0],left)
    return OP[t[0]](left,evaluate(t[2],x,sub))


def enumerate_nodes(tree, path=()):
    yield path,tree
    if isinstance(tree,tuple):
        for i in range(1,len(tree)):
            yield from enumerate_nodes(tree[i],path+(i,))


def replace(t,at,replacement):
    if not at:
        return replacement
    j = at[0]
    return t[:j]+(replace(t[j],at[1:],replacement),)+t[j+1:]


def training_device(i):
    # The latent generator is used only by this local reference oracle.
    r=Random(9102700+i)
    a,b,c=[r.randrange(6) for _ in range(3)]
    outer,inner=[BIN[r.randrange(4)] for _ in range(2)]
    if r.randrange(2):
        t=(outer,(inner,a,b),c)
    else:
        t=(outer,a,(inner,b,c))
    if r.randrange(2):
        bfs=sorted(enumerate_nodes(t),key=lambda item:len(item[0]))
        at,node=bfs[r.randrange(len(bfs))]
        t=replace(t,at,(WIN[r.randrange(5)],node))
    sign=[1,-1][r.randrange(2)]
    return lambda rows:sign*evaluate(t,rows)


def dense(seed,n):
    r=Random(seed)
    return np.array([r.randrange(7)-3 for _ in range(n*48)]).reshape(n,8,6)


COMMON=dense(9419102,2)
OPEN=np.zeros((2,8,6),int)
OPEN[1,0,:]=3


def ordered():
    # First enumerate the full ordered syntax, including both associations
    # and all placements of one optional unary. No symmetry pruning here.
    def binary():
        yield from range(6)
        for f,a,b in product(BIN,range(6),range(6)):
            yield (f,a,b)
            for g,c in product(BIN,range(6)):
                yield (g,(f,a,b),c)
                yield (g,c,(f,a,b))
    for t in binary():
        yield t
        for p,child in enumerate_nodes(t):
            for w in WIN:
                yield replace(t,p,(w,child))


def representative(t):
    # Order by number of leaves, number of windows, and construction order
    # within the fixed shape. Smaller child first only for commutative nodes.
    if isinstance(t,int):
        return (1,0,(t,)),t
    x,a=representative(t[1])
    if len(t)==2:
        return (x[0],x[1]+1,(0,x,WIN.index(t[0]))),(t[0],a)
    y,b=representative(t[2])
    if t[0]!='sub' and x>y:
        x,y,a,b=y,x,b,a
    return (x[0]+y[0],x[1]+y[1],(1,x,y,BIN.index(t[0]))),(t[0],a,b)


def orbit(t):
    if isinstance(t,int):
        return 1
    if len(t)==2:
        return orbit(t[1])
    return orbit(t[1])*orbit(t[2])*(2 if t[0]!='sub' and t[1]!=t[2] else 1)


def key(a):
    # First nonzero entry positive. Legal short outputs are in [-27,27].
    first=next((v for v in a.ravel() if v),0)
    return ((a if first>=0 else -a).astype('i1')).tobytes()


def index():
    count=Counter()
    order={}
    for t in ordered():
        k,r=representative(t)
        count[r]+=1
        order[r]=k
    require(all(orbit(t)==n for t,n in count.items()),'commutative multiplicity')
    idx=defaultdict(list)
    shapes=Counter()
    for t in sorted(order,key=order.get):
        a=evaluate(t,COMMON)
        require(abs(a).max()<=27,'index range')
        idx[key(a)].append(t)
        n,u=order[t][:2]
        shapes[f'{n}/{u}']+=1
    return idx,dict(raw=sum(count.values()),canonical=len(count),shapes=shapes,
                    keys=len(idx),max_bucket=max(map(len,idx.values())))


def actions():
    yield from range(6)
    for op in WIN:
        for j in range(6):
            yield op,j
    for op in BIN:
        choices=product(range(6),repeat=2) if op=='sub' else combinations_with_replacement(range(6),2)
        for a,b in choices:
            yield op,a,b


OPTIONS=list(actions())
POSITIONS={t:i for i,t in enumerate(OPTIONS)}


def slate(x):
    # One evaluation per action family, then use a hole in the context.
    leaf=np.moveaxis(x,2,0)
    parts=[leaf]+[unary(w,leaf) for w in WIN]
    for name in BIN:
        a,b=np.array([(u,v) for op,u,v in OPTIONS[36:] if name==op]).T
        parts.append(OP[name](leaf[a],leaf[b]))
    return np.concatenate(parts)


def recover(idx,x,y,counts):
    require(x.shape==(16,8,6) and y.shape==(16,8),'public prefix')
    bucket=idx.get(key(y[2:4]),())
    fits=[]
    both=0
    for t in bucket:
        z=evaluate(t,x)
        plus,minus=np.array_equal(z,y),np.array_equal(-z,y)
        if plus or minus:
            fits.append((t,1 if plus else -1))
        both+=int(plus and minus)
    counts.update(trials=len(bucket),viable=len(fits),signed_fits=len(fits)+both,
                  sign_ambiguous=int(both>0),multiple_fits=int(len(fits)>1),
                  absent=int(not fits))
    if fits:
        size=sum(1 for _ in enumerate_nodes(fits[0][0]))
        require(all(sum(1 for _ in enumerate_nodes(t))>=size for t,s in fits),'shortest')
        counts['multiple_shortest']+=int(sum(sum(1 for _ in enumerate_nodes(t))==size for t,s in fits)>1)
    return (fits[0] if fits else None), len(bucket), len(fits)


def sample_d01(t,p,x,pred,counts):
    for j,op in enumerate(OPTIONS):
        changed=replace(t,p,op)
        # Convert the immutable tree to the emitter's list format.
        obj=json.loads(build(json.loads(canonical(changed))).dump())
        actual=[execute(obj,lot) for lot in x.tolist()]
        require(np.array_equal(pred[j],actual),'D01 intervention')
        counts.update(graphs=1,graph_ticks=int(pred[j].size))


def predict(i,idx,x,y,counts,samples):
    # Only early replies are available. The second half of x contains
    # public query inputs. It never enters recovery, site choice or fitting.
    selected,trials,fits=recover(idx,x[:16],y,counts)
    doc=dict(i=i,x=digest(x.astype('i1').tobytes()),y=y.tolist(),solution=selected,
             trials=trials,fits=fits,site=None)
    if not selected:
        return doc,None,None,None
    t,s=selected
    slots=[(p,u) for p,u in enumerate_nodes(t)
           if isinstance(u,tuple) and all(isinstance(v,int) for v in u[1:])]
    picked=None
    if slots:
        p,node=slots[Random(9619102+i).randrange(len(slots))]
        picked=POSITIONS[node]
        doc['site']=p
        hole=replace(t,p,None)
        training=evaluate(hole,x[:16],slate(x[:16]))
        e1=np.abs(y-training).reshape(135,-1).sum(1)
        e2=np.abs(y+training).reshape(135,-1).sum(1)
        signs=np.where(e1>e2,-1,1)
        doc['signs']=''.join('+' if v==1 else '-' for v in signs)
        counts.update(with_site=1,forced=135,fit_ties=int(np.sum(e1==e2)),
                      fit_negative=int(np.sum(signs<0)),multiple_sites=int(len(slots)>1))
    else:
        counts['atomic']+=1
    forecast=s*evaluate(t,x[16:])
    doc['forecast']=digest(forecast.astype('<i2').tobytes())
    pred=None
    if slots:
        raw=evaluate(hole,x[16:],slate(x[16:]))
        pred=raw*signs[:,None,None]
        require(np.array_equal(pred[picked],forecast),'unchanged expression')
        doc['pred']=digest(pred.astype('<i2').tobytes())
        if node[0] not in samples:
            samples[node[0]]=[i,list(p)]
            sample_d01(t,p,x,np.concatenate((training,raw),axis=1),counts)
    return doc,forecast,pred,picked


def check_lesson(i,idx,record,counts,samples):
    x=np.concatenate((OPEN,COMMON,dense(9519102+i,28)))
    ask=training_device(i)
    y=ask(x[:16])
    expect,forecast,pred,picked=predict(i,idx,x,y,counts,samples)
    # Check the full pre-outcome commitment before generating later replies.
    expect['before']=digest(expect)
    require(expect['before']==record['before'],'causal commitment')
    future=ask(x[16:])
    verified=forecast is not None and np.array_equal(forecast,future)
    expect.update(future=future.tolist(),verified=verified)
    counts.update(investigations=1,verified=int(verified),eligible=int(verified and picked is not None))
    if pred is not None:
        correct=(pred==future).sum(axis=(1,2))
        rotated=np.concatenate((future[-1:],future[:-1]))
        shifted=(pred==rotated).sum(axis=(1,2))
        expect.update(hits=correct.tolist(),shifted=shifted.tolist())
        if verified:
            require(correct[picked]==128,'identity reward')
            winners=int(np.sum(correct==128))
            zero=not future.any()
            counts.update(allzero=int(zero),identical_rotation=int(np.array_equal(correct,shifted)),
                          nonzero_shift_perfect=int(not zero and shifted.max()==128),
                          identical_nonzero=int(not zero and np.array_equal(correct,shifted)),
                          perfect_actions=winners,unique_unchanged=int(winners==1),
                          tied_unchanged=int(winners>1),shifted_perfect=int(np.sum(shifted==128)),
                          shifted_identity_max=int(shifted[picked]==shifted.max()))
    require(canonical(expect)==canonical(record),'raw record')


def read(path):
    return json.loads(path.read_bytes())


def inspect(root,progress=None):
    record=read(root/'key')
    files=('rollup/source.py','rollup/lesson_host.py','rollup/practice.py','rollup/practice.md',
           'lab/context_credit.py','lab/rollup.py')
    require(record['files']=={s:digest(Path(s).read_bytes()) for s in files},'implementation')
    require(record['actions']==digest(OPTIONS) and len(POSITIONS)==135,'actions')
    idx,coverage=index()
    require(record['count']==coverage['canonical'] and record['buckets']==coverage['keys'],'index')
    seals=read(root/'index')
    require(len(seals)==500 and {s.name for s in root.glob('*.json')}=={f'{j}.json' for j in range(500)},
            'block coverage')
    setup=sorted(root.glob('setup-*-*'))
    for path in setup:
        require(len(read(path))==2 and min(read(path))>=0,'index timing')
    counts=Counter()
    samples={}
    prefix={}
    for block in range(500):
        rows,cost=read(root/f'{block}.json')
        require(len(rows)==20 and digest(rows)==seals[block],'block seal')
        require(len(cost['time'])==2 and min(cost['time'])>=0 and cost['peak']>0,'telemetry')
        for j,row in enumerate(rows):
            i=block*20+j
            try:
                check_lesson(i,idx,row,counts,samples)
            except Exception as exc:
                raise ValueError(i) from exc
        n=(block+1)*20
        if n in (100,1000,10000):
            prefix[str(n)]={k:counts[k] for k in ('eligible','verified','forced','atomic')}
        if progress and n%1000==0:
            progress(n)
    n=counts['investigations']
    bill=dict(resets=32*n,calibration=2*n,settings=32*48*n,tokens=32*16*n,replies=32*8*n,
              fit_ticks=counts['trials']*128,forced_fit_ticks=counts['forced']*128,
              forced_feedback_ticks=counts['forced']*128)
    return dict(blocks=digest(seals),grammar=coverage,checks=dict(counts),charges=bill,
                sample=samples,prefix=prefix)


if __name__=='__main__':
    dest=Path(sys.argv[1]) if len(sys.argv)>1 else Path('rollup/.cache/practice')
    print(canonical(inspect(dest)).decode())
