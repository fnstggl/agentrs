"""Cold width inverse for nine ordered marker purchases."""
from collections import Counter
import ctypes as ct
from functools import lru_cache
from itertools import product
import os
import time

import numpy as np


DEFAULT=list(range(9))*2
OFF=(1,2,3,5,6,7)
OPEN=[[0],[1]]
MARKERS=[[4*i]*6+[4*i+2]*10 for i in range(9)]
BEGIN=OPEN+MARKERS
MAXIMUM=7484400


def width(a,b,c,n,t,j):
    return (a*n+b*t-c*j+4)//8


def count(kind,e,w):
    k=0
    wait=False
    prev=None
    for t in w:
        i=t//2
        if prev is not None and not wait and (
                prev==i if kind=='Repeat' else
                kind in ('Touch','Fuse') and e[prev]%3==e[i]//3):
            k+=1
            wait=kind=='Fuse'
        else:
            wait=False
        prev=i
    return k


def unjoin(a,b,c,w,v):
    n=len(w)
    t=sum(k%2 for k in w)
    return next((z for z in range(n) if width(a,b,c,n,t,z)==v),None)


@lru_cache(512)
def initial(ys):
    # The maximum normal reply bounds the baseline. At least three mixed
    # lines must be entirely off diagonal, with at most one join.
    result=[]
    same=len(set(ys[2:11]))==1
    touch={5*i+9*j+h:(i,j,h) for i,j,h in product(range(2),repeat=3)}
    fuse={0:(0,0,0),1:(0,0,1),3:(1,0,-1),5:(0,1,-1),8:(1,1,-1)}
    for a in range(80,113):
        if width(a,0,16,1,0,0)!=ys[0]:
            continue
        vals=[b for b in range(8,25) if width(a,b,16,1,1,0)==ys[1]]
        if same:
            for kind,j in [('Keep',0),('Repeat',14)]:
                for c in range(16,17 if not j else 33):
                    if width(a,0,c,16,0,j)==ys[2]:
                        result.extend((kind,a,b,c,(),()) for b in vals)
            continue
        if not 2*a-4<=max(ys[2:11])<=2*a:
            continue
        for c in range(16,33):
            code={width(a,0,c,16,0,j):j for j in range(16)}
            joins=[code.get(y,-1) for y in ys[2:11]]
            for kind,t in [('Touch',touch),('Fuse',fuse)]:
                if any(j not in t for j in joins):
                    continue
                diag=tuple(v for j in joins for v in t[j][:2])
                if sum(diag)!=6:
                    continue
                cross=tuple(t[j][2] for j in joins)
                result.extend((kind,a,b,c,diag,cross) for b in vals)
    return tuple(result)


def scalar(st,i,n,bold):
    kind,a,b,c,d,_=st
    joins=(n-1 if kind=='Repeat' else 0 if not d else
           d[i]*(n//2 if kind=='Fuse' else n-1))
    return width(a,b,c,n,bold,joins)


def repeat_question(states,bill=None):
    # Prefer a complete calibration with maximum leverage on the bold slope.
    if not states[0][4]:
        return [0,2]*8 if len({s[1] for s in states})>1 else [1,3]*8
    best=word=None
    groups={}
    for i in range(18):
        bits=tuple(s[4][i] if s[4] else 0 for s in states)
        groups.setdefault(bits,i)
    for i in groups.values():
        for n in range(16,0,-1):
            for b in range(n,-1,-1):
                if bill is not None:
                    bill['scale_options']+=1
                    bill['scale_forecasts']+=len(states)
                hist=Counter(scalar(s,i,n,b) for s in states)
                cost=(sum(z*z for z in hist.values()),max(hist.values()),-b,-n,i)
                if best is None or cost<best:
                    best,word=cost,[2*i+1]*b+[2*i]*(n-b)
        if best[0]==len(states) and best[2]==-16:
            break
    if best[0]==len(states)**2:
        raise ValueError('remaining calibrations not separable by repeated glyphs')
    return word


def calibrated(words,ys):
    states=initial(tuple(ys[:11]))
    for i in range(11,len(words)):
        if len(states)<=1:
            break
        w=words[i]
        if not states[0][4]:
            states=[s for s in states if width(*s[1:4],len(w),sum(v%2 for v in w),count(s[0],DEFAULT,w))==ys[i]]
            continue
        if len({v//2 for v in w})!=1:
            raise ValueError('expected repeated-glyph calibration')
        states=[s for s in states if scalar(s,w[0]//2,len(w),sum(v%2 for v in w))==ys[i]]
    return states


@lru_cache(1)
def native():
    lib=ct.CDLL(os.environ['SPACING_RIVAL_LIB'])
    i,p=ct.c_int32,ct.c_void_p
    lib.spacing_enumerate.argtypes=[p,p,p,p]
    lib.spacing_filter.argtypes=[i,p,i,p,i,i]
    lib.spacing_predictions.argtypes=[i,p,i,p,i,i,p]
    for f in (lib.spacing_enumerate,lib.spacing_filter,lib.spacing_predictions):
        f.restype=i
    return lib


def pairings(letters):
    if not letters:
        yield ()
        return
    for j in range(1,len(letters)):
        for p in pairings(letters[1:j]+letters[j+1:]):
            yield ((letters[0],letters[j]),)+p


def anchors(st,words,ys):
    kind,a,b,c,diag,cross=st
    choices=[]
    letters=tuple(i for i,t in enumerate(diag) if t)
    if len(letters)!=6:
        raise ValueError('diagonal size')
    other=[]
    for w,y in zip(words[11:],ys[11:]):
        j=unjoin(a,b,c,w,y)
        if j is None:
            raise ValueError('incompatible calibration')
        if len({v//2 for v in w})>1 and not all(diag[v//2] for v in w):
            other.append((w,j))
    for p in pairings(letters):
        arr=[-1]*18
        for k,(i,j) in enumerate(p):
            arr[i]=arr[j]=4*k
        if any(r>=0 and arr[2*t]>=0 and arr[2*t+1]>=0 and
               (arr[2*t]==arr[2*t+1])!=bool(r) for t,r in enumerate(cross)):
            continue
        if all(count(kind,arr,w)==unjoin(a,b,c,w,y) for w,y in zip(words[11:],ys[11:])
               if all(diag[v//2] for v in w)):
            choices.append(arr)
    if not choices or (len(choices)>1 and other):
        raise ValueError('unresolved diagonal pairing')
    return choices,other


def complete(st,anchor,evidence,bill,cache=None):
    fixed=np.asarray(anchor,dtype=np.int32)
    limits=np.asarray(st[-1],dtype=np.int32)
    if fixed.shape!=(18,) or limits.shape!=(9,):
        raise ValueError('bad inverse constraints')
    # Reuse only a bank conditioned on a prefix of these same constraints.
    cond=tuple((tuple(w),j) for w,j in evidence)
    key=(st,tuple(anchor))
    skip=0
    if cache and cache.get('bank') is not None and cache['key']==key and cond[:len(cache['history'])]==cache['history']:
        rows=cache.pop('bank')
        skip=len(cache['history'])
        n=len(rows)
        bill['cached_rows']=n
    else:
        rows=np.empty((MAXIMUM,18),dtype=np.uint8)
        counters=np.zeros(2,dtype=np.uint64)
        n=native().spacing_enumerate(fixed.ctypes.data,limits.ctypes.data,rows.ctypes.data,counters.ctypes.data)
        if n<0:
            raise ValueError('invalid marker constraints')
        bill.update(assignments=int(counters[0]),edge_checks=int(counters[1]),marker_support=n)
    for w,j in evidence[skip:]:
        if not n:
            break
        q=np.asarray([v//2 for v in w],dtype='u1')
        bill['filters']+=n
        bill['filter_glyphs']+=n*len(w)
        n=native().spacing_filter(n,rows.ctypes.data,int(st[0]=='Fuse'),q.ctypes.data,len(q),j)
        if n<0:
            raise ValueError('invalid paid measurement')
    bill['conditional_support']=n
    if cache is not None:
        part=rows[:n]
        if n*4<len(rows):
            part=part.copy()
            bill['copied_bytes']=part.nbytes
        cache.update(key=key,history=cond,bank=part)
        return part
    return rows[:n]


def forecast(bank,words,fuse,bill):
    models=np.ascontiguousarray(bank,dtype=np.uint8)
    q=np.ascontiguousarray(words,dtype=np.uint8)
    if (models.ndim!=2 or models.shape[1]!=18 or q.ndim!=2 or
            not 1<=len(models)<=16384 or not 1<=len(q)<=16384):
        raise ValueError('forecast shape')
    n=len(models)
    m,t=q.shape
    out=np.empty((m,n),dtype=np.uint8)
    res=native().spacing_predictions(n,models.ctypes.data,int(fuse),q.ctypes.data,t,m,out.ctypes.data)
    if res:
        raise ValueError('invalid forecast')
    bill['predictions']+=m*n
    bill['prediction_glyphs']+=m*n*t
    return out


def stats_matrix(st,words,ys):
    kind,a,b,c,_,_=st
    xx=np.array([[len(w),sum(t%2 for t in w),unjoin(a,b,c,w,y)] for w,y in zip(words,ys)],dtype=float)
    target=np.array([a,b,0 if kind=='Keep' else -c])/8.
    h=np.linalg.lstsq(xx,ys,rcond=None)[0]
    inv=np.linalg.pinv(xx.T@xx)
    probes=np.array([[n,b,j] for n in (24,48) for b in (0,n) for j in
            (0,(0 if kind=='Keep' else n//2 if kind=='Fuse' else n-1))],dtype=float)
    return target,h,inv,probes


def residuals(st,words,ys,rows):
    target,h,inv,probes=stats_matrix(st,words,ys)
    s=rows@inv
    residual=np.floor(rows@target+.5)-rows@h
    h2=h+s*(residual/(1+(s*rows).sum(axis=1)))[:,None]
    return np.abs((h2-target)@probes.T).max(axis=1)


def emit(ids,b):
    return [int(2*x+(j<b)) for j,x in enumerate(ids)]


def calibration(st,words,ys,edges):
    # Every allowable (n,b,j) can be attained using a diagonal prefix
    # and one incompatible off-diagonal glyph for the remaining slots.
    kind,a,b,c,d,_=st
    patterns={}
    if d:
        u=next(i for i,x in enumerate(d) if x)
        v=next(i for i,x in enumerate(d) if not x and edges[i]//3!=edges[u]%3)
    for n in range(1,17):
        m=0 if kind=='Keep' else n//2 if kind=='Fuse' else n-1
        for j in range(m+1):
            if d:
                t=2*j if kind=='Fuse' else j+1
                ids=[u]*t+[v]*(n-t)
            else:
                ids=[0]*(j+1)+[1-i%2 for i in range(n-j-1)]
            for bold in range(n+1):
                patterns[(n,bold,j)]=ids
    rows=np.asarray(list(patterns),dtype=float)
    loss=residuals(st,words,ys,rows)
    n,bold,j=tuple(map(int,rows[loss.argmin()]))
    line=emit(patterns[n,bold,j],bold)
    if count(kind,edges,line)!=j:
        raise ValueError('calibration construction')
    return line


def design(st,bank,words,ys,diagonal,bill):
    rng=np.random.default_rng(91773+len(words))
    letters=np.array([i for i,d in enumerate(st[4]) if d] if diagonal else list(range(18)),dtype='u1')
    n=len(letters)
    # Several repetition scales make an integer sum more informative than
    # a single isolated comparison. Suppress adjacent self boundaries.
    m=3072 if diagonal else 1536
    idx=rng.integers(n,size=(m,16))
    for j in range(1,16):
        idx[:,j]=(idx[:,j-1]+1+idx[:,j]%(n-1))%n
    for j in range(m//2,m):
        k=3+j%9
        idx[j,k:]=idx[j,np.arange(16-k)%k]
    menu=letters[idx]
    if not diagonal and len(bank)>1024:
        bag=bank[rng.choice(len(bank),1024,replace=False)]
    else:
        bag=bank
    values=forecast(bag,menu,st[0]=='Fuse',bill)
    hist=np.bincount((values+np.arange(m)[:,None]*16).ravel(),minlength=m*16).reshape(m,16)
    h=hist/len(bag)
    utility=-(h*np.log2(np.maximum(h,1e-20))).sum(axis=1)
    k=int(utility.argmax())
    bill.update(menu=m,prospective_models=len(bag),estimated_bits=float(utility[k]))
    if utility[k]<1e-12:
        # A different normalized binding must differ on at least one
        # boundary. Short direct measurements remain legal.
        for u,v in product(letters,repeat=2):
            if diagonal:
                pred={(t[u]==t[v]) for t in bag}
            else:
                pred=set((bag[:,u]%3==bag[:,v]//3).tolist())
            if len(pred)>1:
                return emit((u,v),2)
        raise ValueError('duplicated support')
    cases=np.asarray([[16,b,j] for b in range(17) for j in range(16)],dtype=float)
    loss=residuals(st,words,ys,cases).reshape(17,16)
    bold=int((loss@h[k]).argmin())
    return emit(menu[k],bold)


def medoid(st,bag,words,ys,bill,rng):
    if len(bag)==1:
        return bag[0]
    # Estimate conditional agreement using independent public-law draws.
    # Integers n,b,j are sufficient for the calibrated width calculation.
    _,h,_,_=stats_matrix(st,words,ys)
    kind,a,b,c,_,_=st
    value=np.zeros(len(bag))
    for n in range(24,49):
        m=20
        glyphs=rng.integers(18,size=(m,n))
        for j in range(1,n):
            follow=rng.integers(2,size=m//2)==0
            glyphs[:m//2,j]=np.where(follow,glyphs[:m//2,j-1],glyphs[:m//2,j])
        bold=rng.binomial(n,.5,size=m)
        pred=forecast(bag,glyphs,kind=='Fuse',bill)
        hist=np.bincount((pred+n*np.arange(m)[:,None]).ravel(),minlength=m*n).reshape(m,n)
        reported=(a*n+b*bold[:,None]-c*np.arange(n)+4)//8
        fitted=np.maximum(0,h[0]*n+h[1]*bold[:,None]+h[2]*np.arange(n))
        accepted=np.abs(np.floor(fitted[:,:,None]+.5+1e-9)-reported[:,None,:])<=1
        weights=(accepted*hist[:,None,:]).sum(axis=2)
        value+=weights[np.arange(m)[:,None],pred].sum(axis=0)
    j=int(value.argmax())
    bill.update(simulated_goals=500,scored_models=len(bag),
                in_search_estimate=float(value[j]/(500*len(bag))))
    return bag[j]


def validate(words,replies):
    if len(words)!=len(replies) or not 2<=len(words)<=32:
        raise ValueError('expected 2..32 purchases')
    if (any(not 1<=len(w)<=16 or any(type(t) is not int or not 0<=t<36 for t in w) for w in words)
        or any(type(y) is not int or y==0 or (y>0)!=(replies[0]>0) for y in replies)
        or words[:11]!=BEGIN[:len(words)]):
        raise ValueError('expected marker schedule and signed integer widths')


def compute(words,replies,asking,cache=None):
    validate(words,replies)
    if asking and len(words)==32:
        raise ValueError('action budget')
    bill=Counter()
    if len(words)<11:
        if not asking:
            raise ValueError('need the complete marker schedule')
        return BEGIN[len(words)].copy(),dict(phase='marker')
    ys=list(map(abs,replies))
    states=calibrated(words,ys)
    if not states:
        raise ValueError('inconsistent calibration')
    bill['calibrations']=len(states)
    if len(states)>1 and asking:
        return repeat_question(states,bill),dict(bill,phase='scale')
    st=states[0]
    kind,a,b,c,diag,cross=st
    bill['kind']=kind
    bill['calibration']=[a,b,c]
    bill['calibration_resolved']=len(states)==1
    if not diag:
        if asking:
            bill['round_options']=sum((n+1)*(1 if kind=='Keep' else n) for n in range(1,17))
            return calibration(st,words,ys,DEFAULT),dict(bill,phase='round')
        return (kind,DEFAULT.copy()),dict(bill,phase='control')
    groups,other=anchors(st,words,ys)
    bill['groups']=len(groups)
    bill['pairings_checked']=15
    if asking and len(groups)>1:
        opts=np.maximum(np.asarray(groups),0).astype('u1')
        line=design(st,opts,words,ys,True,bill)
        return line,dict(bill,phase='pair')
    if asking:
        bank=complete(st,groups[0],other,bill,cache)
        if not len(bank):
            raise ValueError('inconsistent paid data')
        if len(bank)==1:
            bill['round_options']=sum((n+1)*(n//2+1 if kind=='Fuse' else n) for n in range(1,17))
            return calibration(st,words,ys,bank[0]),dict(bill,phase='round')
        line=design(st,bank,words,ys,False,bill)
        return line,dict(bill,phase='off')
    rng=np.random.default_rng(204066)
    # Uniform draw from the conditional assignments across pairing choices.
    samples=[]
    prior=[]
    total=0
    for shape in groups:
        stats=Counter()
        bank=complete(st,shape,other,stats)
        bill.update(stats)
        n=len(bank)
        if n==0:
            continue
        prior.append(n)
        total+=n
        samples.append(bank.copy() if n<=1024 else bank[rng.choice(n,1024,replace=False)])
    if not total:
        raise ValueError('inconsistent paid data')
    bill['support_exact']=len(states)==1
    if total<=1024 or len(samples)==1:
        bag=np.concatenate(samples)
    else:
        slices=rng.multinomial(1024,np.array(prior)/total)
        bag=np.concatenate([part[rng.integers(len(part),size=int(k))] for part,k in zip(samples,slices)])
    chosen=medoid(st,bag,words,ys,bill,rng).tolist()
    for w,y in zip(words,ys):
        z=width(a,b,c,len(w),sum(t%2 for t in w),count(kind,chosen,w))
        if z!=y:
            raise ValueError('inconsistent selected model')
    return (kind,chosen),dict(bill,phase='selected')


def measure(words,replies,asking,cache=None):
    t=time.process_time_ns()
    result,bill=compute(words,replies,asking,cache)
    return result,dict(bill,cpu_ns=time.process_time_ns()-t)


def buy_with_stats(words,replies):
    return measure(words,replies,True)


def solve_with_stats(words,replies):
    return measure(words,replies,False)


def solve(words,replies):
    return solve_with_stats(words,replies)[0]


def buy(words,replies):
    return buy_with_stats(words,replies)[0]


class Buyer:
    """One optional per-font cache. Selection is always freshly reconstructed."""
    def __init__(self):
        self.cache={}

    def buy_with_stats(self,words,replies):
        return measure(words,replies,True,self.cache)

    def buy(self,words,replies):
        return self.buy_with_stats(words,replies)[0]
