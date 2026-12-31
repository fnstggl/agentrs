"""Replay conditional candidate slates and the empirical one-graph risk decision."""
from collections import Counter
import ctypes as C
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
from random import Random
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
N=1247400
LAW=('Keep','Clear','Subscribe','Share')


def check(t,note):
    if not t:
        raise ValueError(note)


def digest(q):
    return sha256(json.dumps(q,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


@lru_cache(1)
def native():
    lib=C.CDLL(os.environ['ALIAS_AUDIT_LIB'])
    p,i=C.c_void_p,C.c_int
    lib.inspect.argtypes=[i,p,p,i,i,i,p]
    lib.inspect.restype=None
    lib.reorder.argtypes=[i,p,p]
    lib.reorder.restype=None
    lib.evaluate.argtypes=[i,p,i,p,p]
    return lib


@lru_cache(None)
def partition(flags):
    if not flags:
        return np.zeros((1,0),dtype='u4')
    choices=[]
    i=flags[0]
    for j,k in combinations(flags[1:],2):
        tail=partition(tuple(q for q in flags[1:] if q!=j and q!=k))
        panel=(1<<i)|(1<<j)|(1<<k)
        heads=[panel*4096+(panel^(1<<neg)) for neg in (i,j,k)]
        part=np.empty((3,len(tail),1+tail.shape[1]),dtype='u4')
        part[:,:,0]=np.array(heads)[:,None]
        part[:,:,1:]=tail
        choices.append(part.reshape(3*len(tail),-1))
    return np.concatenate(choices,axis=0)


@lru_cache(1)
def rules():
    a=partition(tuple(range(12)))
    partition.cache_clear()
    check(a.shape==(N,4),'worlds')
    return a


def unpack(row):
    name=LAW[int(row[0])]
    if row[0]<2:
        return [name,[]]
    clauses=[]
    for t in row[2:]:
        if t==1:
            continue
        bits,positive=divmod(int(t),4096)
        u,v=[q for q in range(12) if positive>>q&1]
        z=bits^positive
        check(z.bit_count()==1 and not (positive&z),'signed triple')
        clauses.append([u,v,z.bit_length()-1])
    return [name,sorted(clauses)]


def single(mode,word,fires,sign=0):
    # Use client pointers and sets of names to test the vector interpreter.
    marks=[0]*4
    parent=[None]*4
    groups=[{i} for i in range(4)]
    for op in word[:-1]:
        i=op[0]
        if len(op)==2:
            for q in range(4):
                if q in groups[i] or parent[q]==i:
                    marks[q]=op[1]
            parent[i]=None
        else:
            active=next(fires)
            if mode==1:
                continue
            j=op[1]
            marks[i]=marks[j]
            parent[i]=j if active and mode==2 else None
            groups[i].discard(i)
            groups[i]=groups[j] if active and mode==3 else set()
            groups[i].add(i)
    return sign^marks[word[-1][0]]


def signature(w):
    masks=tuple(t[2] for t in w if len(t)==3)
    if len(masks)>4:
        check(len(masks)==5 and len(w)==6,'five copies')
        return 0,0,0,0,0
    def response(k):
        out=0
        for b in range(1<<len(masks)):
            choices=((b>>t)&1 for t in range(len(masks)))
            out+=single(k,w,choices)<<b
        return out
    return (response(0)&1,response(1)&1,response(2),response(3),*masks)


@lru_cache(64)
def changes(s):
    a=rules()
    masks=np.asarray(s[4:],dtype='u4')
    check(len(masks)<=4 and (masks<4096).all(),'contexts')
    result=np.empty((2,N),dtype='u1')
    native().inspect(N,a.ctypes.data,masks.ctypes.data,len(masks),s[2],s[3],result.ctypes.data)
    return result


def encode(words):
    result=np.zeros((len(words),13,3),dtype='u4')
    for i,line in enumerate(words):
        check(len(line)<=13 and len(line[-1])==1,'history')
        for j,row in enumerate(line):
            result[i,j]=row if len(row)==3 else ([row[0],4,row[1]] if len(row)==2 else [row[0],5,0])
    return result


def predictions(rows,words):
    values=np.ascontiguousarray(rows,dtype='u4')
    data=np.ascontiguousarray(words,dtype='u4')
    check(data.shape==(len(data),13,3) and values.shape==(len(values),6),'input shape')
    reply=np.empty((len(data),len(values)),dtype='u1')
    check(native().evaluate(len(values),values.ctypes.data,len(data),data.ctypes.data,reply.ctypes.data)==0,'response')
    return reply


def histories(seed,n):
    # Independent local simulations only. The public posterior convention
    # repeats one ordinary, one destination edit and one source edit.
    rng=Random(seed)
    def event(must_copy=False):
        copy=must_copy or rng.randrange(2)
        i=rng.randrange(4)
        if copy:
            j=(i+rng.randrange(3)+1)%4
            return [i,j,rng.randrange(4096)]
        return [i,rng.randrange(2)]
    bank=[]
    for h in range(n):
        w=[event() for _ in range(6+rng.randrange(5))]
        if h%3:
            t=event(True)
            q=0 if h%3==1 else 1
            w.extend((t,[t[q],rng.randrange(2)],[t[1-q]]))
        else:
            w.extend((event(),event(),[rng.randrange(4)]))
        bank.append(w)
    return encode(bank)


class Distribution:
    def __init__(self):
        self.misses=np.zeros((2,N),dtype='u1')
        self.controls=[0,0]
        self.depth=0
        self.order=None

    def accept(self,w,y):
        check(len(w)<=6 and y in (0,1) and self.depth<32,'paid prefix')
        s=signature(w)
        for j in (0,1):
            self.controls[j]+=s[j]^y
        self.misses+=changes(s)^y
        self.depth+=1
        self.order=None

    def prepare(self):
        if self.order is not None:
            return
        self.order=np.empty((2,N),dtype='u4')
        groups=[]
        weights=[]
        self.mass=[]
        self.minima=[]
        base=np.ones((4,6),dtype='u4')
        base[:,0]=range(4)
        base[:,1]=0
        for k in range(4):
            if k<2:
                histogram={self.controls[k]:1}
            else:
                a=self.misses[k-2]
                native().reorder(N,a.ctypes.data,self.order[k-2].ctypes.data)
                bins=np.bincount(a,minlength=self.depth+1)
                histogram={e:int(z) for e,z in enumerate(bins) if z}
                pick=min(histogram,key=lambda e:min(e,self.depth-e))
                pos=sum(cnt for e,cnt in histogram.items() if e<pick)
                base[k,2:]=rules()[self.order[k-2,pos]]
            self.minima.append(min(min(histogram),self.depth-max(histogram)))
            subtotal=0
            for sign in (0,1):
                offset=0
                for error,n in histogram.items():
                    correct=error if sign else self.depth-error
                    m=(2*N,N,1,1)[k]*n*15**correct
                    weights.append(m)
                    groups.append((k,sign,offset,n))
                    subtotal+=m
                    offset+=n
            self.mass.append(subtotal)
        self.base=base
        self.groups=np.asarray(groups,dtype=np.int64)
        self.cdf=np.add.accumulate(np.asarray(weights,dtype=np.float64))

    def samples(self,count,gen):
        self.prepare()
        z=np.searchsorted(self.cdf,gen.uniform(size=count)*self.cdf[-1],side='right')
        k,s,o,n=self.groups[np.minimum(z,len(self.cdf)-1)].T
        a=np.ones((count,6),dtype='u4')
        a[:,0],a[:,1]=k,s
        changed=k>=2
        ids=self.order[k[changed]-2,o[changed]+gen.integers(n[changed])]
        a[changed,2:]=rules()[ids]
        return a


def distinct(rows):
    index=list(dict.fromkeys(tuple(map(int,row)) for row in rows))
    return np.array(index,dtype='u4')


def reduced(front):
    alternatives=[]
    for k,sign,*body in front:
        for retain in range(15):
            alternatives.append((k,sign,*(chip if retain>>i&1 else 1 for i,chip in enumerate(body))))
    return distinct(alternatives)


def decision(post,x,y,metrics):
    size=len(y)
    draw=np.random.default_rng(652701+size)
    truth=post.samples(3072,draw)
    raw=post.samples(1280,draw)
    raw[:,1]=0
    bank=distinct([*post.base,*raw])
    simulated=histories(31661+size,1024)
    target=predictions(truth,simulated).sum(axis=1,dtype=np.int64)
    paid=encode(x)
    def assess(models):
        observations=predictions(models,paid)
        wrong=np.count_nonzero(observations!=np.array(y)[:,None],axis=0)
        reversal=(2*wrong>size).astype('u1')
        errors=np.minimum(wrong,size-wrong)
        proposed=predictions(models,simulated)^reversal
        success=np.where(proposed!=0,target[:,None],3072-target[:,None]).sum(axis=0)
        ranking=sorted(range(len(models)),key=lambda j:(-int(success[j]),int(errors[j]),j))
        peak=ranking[0]
        metrics['top_ties']+=int(np.count_nonzero(success==success[peak])>1)
        metrics['head_ties']+=int(np.count_nonzero(2*wrong==size))
        return ranking,(int(success[peak]),int(reversal[peak]),unpack(models[peak]))
    order,full=assess(bank)
    top=[bank[j] for j in order if bank[j,0]>=2][:32]
    variants=reduced(top)
    _,partial=assess(variants)
    best=partial if partial[0]>full[0] else full
    # Deleting early clauses can leave different padding positions for
    # the same surviving program. Also identify empty-rule snapshot aliases.
    effective=set()
    for row in variants:
        key=tuple(int(k) for k in row[2:] if k!=1)
        effective.add((int(row[0]),key) if key else (0,()))
    metrics.update(full_unique=len(bank),partial_padded=len(variants),partial_effective=len(effective),
                   partial_wins=int(partial[0]>full[0]),partial_ties=int(partial[0]==full[0]),
                   partial_slots_colliding=int(len(effective)+1<len(variants)))
    info=dict(draws=3072,proposed=1284,practice=1024,total=3072*1024,unique=len(bank),partial=len(variants),
              program_lines=(len(bank)+len(variants))*(1024+size)+3072*1024,posterior_mass=post.mass,
              hits=best[0],reverse=best[1],best_full=full[2],full_hits=full[0],full_reverse=full[1])
    return best[2],info


def read(folder,group,kind):
    raw=gzip.decompress((folder/f'{group}-{kind}.json.gz').read_bytes())
    data=json.loads(raw)
    check(len(data)==40,'cohort size')
    return data


def grade_decisions(folder):
    totals=Counter()
    by_arm={}
    rows=[]
    for arm in ('fixed','committee','pooled'):
        tapes=read(folder,'tapes',arm)
        fits=read(folder,'fits',arm)
        check(len({(d['g'],d['k']) for d in tapes})==40,'distinct cases')
        for slot,(tape,fit) in enumerate(zip(tapes,fits,strict=True)):
            check(tape['buyer']==fit['buyer']==arm and (tape['g'],tape['k'])==(fit['g'],fit['k']),'join')
            data=tape['data']
            x,y=data['x'],data['y']
            check(len(x)==len(y)==32 and data['hash']==digest([x,y]),'paid receipt')
            post=Distribution()
            for n,(word,v) in enumerate(zip(x,y),1):
                post.accept(word,v)
                if n not in (16,32):
                    continue
                metrics=Counter()
                chosen,work=decision(post,x[:n],y[:n],metrics)
                key=str(n)
                actual=fit['caps'][key]
                check(actual['prefix']==digest([x[:n],y[:n]]),'paid digest')
                models=actual['models']
                check(chosen==models['posterior'] and models['full']==work['best_full'],'risk choices')
                check(set(actual['work'])==set(work)|{'minima','profile','cond_rules','raw_errors','blind'},'bill keys')
                for label,value in work.items():
                    check(actual['work'][label]==value,label)
                expected=post.minima
                check(actual['work']['minima']==expected and actual['work']['profile']==min(expected),'profile minima')
                check(unpack(post.base[expected.index(min(expected))])==models['profile'],'profile program')
                check(actual['work']['cond_rules']==N*n and actual['work']['raw_errors']==2*N*n,'likelihood work')
                if arm=='pooled':
                    check(data['choices'][key]==chosen,'pooled online choice')
                    log=data['work']['decisions'][key]
                    check(log==dict(work,prefix=actual['prefix'],paid=data['prices'][key]),'online decision bill')
                    check(data['events'][n-1]['mode_mass']==post.mass,'online distribution')
                extra=work['hits']-work['full_hits']
                metrics.update(decisions=1,improvement=extra,program_lines=work['program_lines'],
                               full_hits=work['full_hits'],selected_hits=work['hits'])
                totals.update(metrics)
                by_arm.setdefault(arm+'/'+key,Counter()).update(metrics)
                rows.append([arm,slot,n,chosen,work])
    return dict(work=totals,cells=by_arm,receipts=digest(rows))


if __name__=='__main__':
    print(json.dumps(grade_decisions(ROOT),sort_keys=True,separators=(',',':')))
