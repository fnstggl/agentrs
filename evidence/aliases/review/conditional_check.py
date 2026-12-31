"""Independent evaluation of conditional population ceilings, with free sign."""
from collections import Counter
import ctypes as ct
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations,product
from math import log,sqrt,ceil
from pathlib import Path
from random import Random
import json,os

import numpy as np
from aliases.review import alias_expect as dyn,alias_orbit
from aliases.review import pool_audit as a,reference as r

ROOT=Path(r.__file__).resolve().parents[1]
check=r.check
N,M=16384,256
TAGS=('live','linear','aggregate','expansion')
EPS=sqrt(log(48/.05)/8/N)+1.e-6


@lru_cache(1)
def native():
    lib=ct.CDLL(os.environ['ALIAS_AUDIT_LIB'])
    p,i=ct.c_void_p,ct.c_int
    lib.replay.argtypes=[i,i,i,p,p,p,p]
    lib.action.argtypes=[i,i,p,p,p]
    return lib


def spectral():
    p=Q(1695,4096)
    law='Share'
    joint={(i,j):4096*(p if i else 1-p)*(p if j else 1-p)
           for i,j in product((0,1),repeat=2)}
    state=dyn.start(law)
    paths={(state,state):[1,0,0,0,0]}
    random=[]
    targets=[]
    for n in range(1,13):
        paths=dyn.push(law,law,paths,joint)
        check(sum(z[0] for z in paths.values())==dyn.D**n,'probability mass')
        if 6<=n<=10:
            targets.extend(dyn.endings(law,law,paths,joint,n))
        if 8<=n:
            random.append(Q(sum(sum(z[1:]) for z in paths.values()),8*dyn.D**n))
    independent=(42*sum(random)+43*sum(targets))/(5*128)
    hist,_=alias_orbit.orbit()
    delta=Q(max(hist),4096)
    maximum=max(Q(1),delta/(2*p*(1-p)))
    diameter=independent*maximum
    q={k:Q(*dyn.exact(k)['clean_errors']) for k in dyn.KINDS}
    check(Q(1,2)-diameter>q['Share'] and 3*q['Subscribe']<Q(1,2),'radius slack')
    proof=dict(delta=float(delta),factor=float(maximum),q={k:float(v) for k,v in q.items()},
               independently_gated=[independent.numerator,independent.denominator],
               mismatch=float(independent),diameter=float(diameter))
    return proof


def histories(seed):
    # Recreate random words inline as fixed-width records.
    rng=Random(seed)
    def copy():
        i,j=rng.sample(range(4),2)
        ctx=rng.randrange(4096)
        return 16*(ctx+1)+4*i+j
    def event():
        if rng.getrandbits(1):
            return copy()
        return 2*rng.randrange(4)+rng.getrandbits(1)
    values=[]
    for h in range(N):
        line=[event() for _ in range(rng.randrange(6,11))]
        q=rng.randrange(128)
        if q>=42:
            link=copy()
            ends=(link//4%4,link%4)
            line.extend([link,2*ends[q%2]+rng.getrandbits(1),8+ends[1-q%2]])
        else:
            line.extend([event(),event(),8+rng.randrange(4)])
        values.append(line+[0]*(13-len(line)))
    return np.asarray(values,dtype='u4')


def complete_bins(counts,orientation):
    exact=[int(n)*15**(e if orientation else 16-e) for e,n in enumerate(counts)]
    raw=np.array(exact,dtype='f8')
    threshold=np.cumsum(raw/raw.sum())
    threshold/=threshold[-1]
    # NumPy uses 53-bit uniform variates and right-sided inverse CDF.
    grid=1<<53
    high=[0]+[ceil(float(z)*grid) for z in threshold]
    tv=sum(abs(Q(b-a,grid)-Q(v,sum(exact))) for a,b,v in zip(high,high[1:],exact))/2
    check(high[-1]==grid and tv<Q(1,10**6),'categorical precision')
    return threshold,tv


def sample_ids(post,law,sign,seed):
    pos=law-2
    counts=np.bincount(post.misses[pos],minlength=17)
    cdf,tv=complete_bins(counts,sign)
    rng=np.random.default_rng(seed)
    index=np.searchsorted(cdf,rng.random((N,M)),side='right')
    positions=np.cumsum(np.r_[0,counts[:-1]])[index]+rng.integers(counts[index])
    ids=post.order[pos,positions]
    return counts,ids,float(tv)


def count_ones(kind,ids,words):
    bank=a.rules()
    check(ids.shape==(len(words),M) and words.shape==(len(words),13),'shapes')
    for values in (bank,ids,words):
        check(values.dtype==np.uint32 and values.flags.c_contiguous,'array layout')
    out=np.empty(len(words),dtype='u4')
    code=native().replay(kind,len(words),M,bank.ctypes.data,ids.ctypes.data,words.ctypes.data,out.ctypes.data)
    check(not code,'conditional displays')
    return out


def action(kind,words,gate):
    gate=np.ascontiguousarray(gate,dtype='u1')
    check(gate.shape==(4096,) and words.shape==(len(words),13) and
          words.dtype==np.uint32 and words.flags.c_contiguous,'gated shapes')
    result=np.empty(len(words),dtype='u1')
    check(not native().action(kind,len(words),words.ctypes.data,gate.ctypes.data,result.ctypes.data),'gated program')
    return result


@lru_cache(1)
def features():
    s=2*((np.arange(4096)[:,None]>>np.arange(12))&1)-1
    return np.column_stack((np.ones(len(s),dtype='i8'),s,
                            *[s[:,i]*s[:,j] for i,j in combinations(range(12),2)]))


def ideal(group):
    g=Random(group)
    order=list(range(12))
    g.shuffle(order)
    sign=g.getrandbits(1)
    bits=features()[:,1:13]>0
    trigger=np.zeros(len(bits),bool)
    for i,j,k in zip(order[0::3],order[1::3],order[2::3]):
        trigger |= bits[:,i]&bits[:,j]&~bits[:,k]
    check(trigger.sum()==1695,'population gate')
    coefficients=np.rint((2*trigger.astype(int)-1)@features()*320/4096).astype(int)
    return sign,trigger,(features()@coefficients)>0


def unpack(row):
    words=[]
    for z in row.tolist():
        if z<8:
            words.append([z//2,z%2])
        elif z<12:
            return words+[[z-8]]
        else:
            words.append([z//4%4,z%4,z//16-1])
    raise ValueError('inspect')


def trial(record,position,tape,export,fits,q):
    check(position==record['seed'] and (record['g'],record['k'])==(tape['g'],tape['k']),'case index')
    for entry in (tape,export,fits):
        check(all(entry[h]==record[h] for h in ('buyer','g','k')),'matched receipt')
    sign,trigger,oracle=ideal(record['g'])
    law=record['k']
    kind=a.LAW.index(law)
    cond=a.Distribution()
    x,y=tape['data']['x'][:16],tape['data']['y'][:16]
    for w,b in zip(x,y,strict=True):
        cond.accept(w,b)
    cond.prepare()
    counts,ids,tv=sample_ids(cond,kind,sign,870001+position)
    check(counts.tolist()==record['h'] and r.sha(ids.tobytes())==record['draws'],'conditional draws')
    words=histories(550000+position)
    check(r.sha(words.tobytes())==record['words'],'auxiliary histories')
    ones=count_ones(kind,ids,words)
    check(r.sha(ones.tobytes())==record['ones'],'all row counts')
    minority=int(np.minimum(ones,M-ones).sum())
    check(minority==record['minority'],'minority count')
    bound=max(0.,minority/(N*M)-EPS)
    check(abs(1.-min(bound,.5-2*q[law])-record['upper'])<1e-14,'old geometric bound')
    diff=int(np.count_nonzero(action(kind,words,trigger)!=action(kind,words,oracle)))
    check(diff==record['oracle_compression'],'known projection')
    spec=export['caps']['16']
    check(spec['prefix']==r.sha([x,y]),'prefix')
    loss={}
    subset=[0,19,N-1]
    for name in TAGS:
        gate=features()@np.asarray(spec['coeff'][name])>0
        mode=a.LAW.index(spec['mode'])
        result=action(mode,words,gate)
        raw=spec['raw'][name].encode()
        vm=r.Machine(raw)
        prediction=fits['arms'][name]['16']
        head=r.reversal(vm.run(x),y)
        check(head==prediction['head'] and r.sha(raw)==prediction['hash'],'orientation lock')
        check(result[subset].tolist()==vm.run([unpack(words[j]) for j in subset]),'execution check')
        loss[name]=int(np.where(result^head^sign,M-ones,ones).sum())
    check(loss==record['loss'],'all model scores')
    return tv,1.-bound


def review():
    proof=spectral()
    total=Counter()
    summaries={}
    improved=[]
    for b,buyer in enumerate(('fixed','committee','pooled')):
        report=json.loads((ROOT/f'limits-{buyer}.json').read_bytes())
        check((report['n'],report['m'],len(report['rows']))==(N,M,16) and report['epsilon']==EPS,'size')
        data=[a.read(ROOT,key,buyer) for key in ('tapes','emitted','written')]
        for j,record in enumerate(report['rows']):
            group=j//2
            i=5*group+3+j%2
            law=dyn.KINDS[j%2]
            check(record['k']==law and record['buyer']==buyer,'arms')
            tv,enhanced=trial(record,i+100*b,*(t[i] for t in data),proof['q'])
            total['tv_max']=max(total['tv_max'],tv)
            total['peak_kib']=max(total['peak_kib'],record['cost']['kib'])
            total.update(prefixes=1,groups=N,terminal_evaluations=N*M,charged_rules=16*a.N,
                         fitted_histories=N*4,compression_histories=N*2,
                         cpu=record['cost']['cpu'],summed_wall=record['cost']['wall'])
            key=buyer+'/'+law
            bucket=summaries.setdefault(key,dict(initial=[],improved=[]))
            bucket['initial'].append(record['upper'])
            bucket['improved'].append(enhanced)
            if record['upper']>enhanced+1e-14:
                improved.append(record['seed'])
    for bucket in summaries.values():
        for k in ('initial','improved'):
            bucket[k+'_mean']=sum(bucket[k])/8
            bucket[k+'_below90']=sum(v<.9 for v in bucket[k])
    return dict(proof=proof,cost=total,bounds=summaries,changed=improved,epsilon=EPS)


if __name__=='__main__':
    print(r.canonical(review()).decode())
