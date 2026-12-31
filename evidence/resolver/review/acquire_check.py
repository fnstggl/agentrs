"""Separate review of question utility, signed probabilities and purchase order."""
from collections import Counter
from functools import lru_cache
from random import Random
import ctypes as ct
import os
import gzip
import json
import sys
import numpy as np
if __package__:
    from . import held_check as h
else:
    import held_check as h
from aliases.review.reference import check,sha,canonical
TAGS=['earned','neutral','scrambled']


@lru_cache(1)
def native():
    f=ct.CDLL(os.environ['VERIFY_CROSS_LIB']).route_pair
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*2
    f.restype=ct.c_int
    return f


def pair(n,bad,r=12):
    k=len(bad)//r
    check(bad.shape==(r*k,) and bad.dtype==np.uint32 and bad.flags.c_contiguous,'mask layout')
    out=np.empty((r,k,k))
    check(native()(n,r,k,bad.ctypes.data,out.ctypes.data)==0,'route pair integration')
    return out


def menu(n):
    rng=Random(754829+n)
    words=[[2*j+b for b in bits] for bits in [(1,),(0,1),(1,0)] for j in range(10)]
    for j in range(226):
        if j<74:
            w=[rng.randrange(20) for _ in range(rng.randint(2,8))]
        elif j<150:
            w=[2*a+rng.randrange(2) for a in rng.sample(range(10),8)]
        else:
            ids=rng.sample(range(10),rng.randint(2,4))
            w=[2*rng.choice(ids)+rng.randrange(2) for _ in range(8)]
        words.append(w)
    return words


def prepare():
    rng=Random(6810517)
    horizon=[[rng.randrange(20) for _ in range(rng.randint(12,18))] for _ in range(128)]
    future=np.array([h.decode(tuple(w)) for w in horizon],dtype=float)
    tables=[]
    for n in range(1,32):
        words=menu(n)
        f=np.array([h.decode(tuple(w)) for w in words],dtype=float)
        tables.append((words,f,sha(words),sha(f.tobytes())))
    return sha(horizon),future,tables


def gain(prefix,success,baseline,prior,query,future):
    errors=success^np.uint32((1<<prefix)-1)
    joint=pair(prefix,errors)
    # For the deterministic single-route component only the diagonal survives.
    fixed=(errors.reshape(12,120)==0)/120.
    v=np.column_stack((np.full(3,baseline)*prior[:,0],
            (prior[:,1::2,None]*fixed+prior[:,2::2,None]*joint.sum(2)).reshape(3,-1)))
    evidence=v.sum(1)
    check(evidence.min()>0,'zero support')
    prob=v/evidence[:,None]
    scores=prob@query.T
    mean=prob@future.T
    # Map the weighted matrix of future votes into query coefficients.
    f=future[:,1:].T.reshape(12,120,-1)
    qg=joint@f
    weighted=(prior[:,2::2,None,None]*qg+prior[:,1::2,None,None]*(fixed[:,:,None]*f))
    coeff=np.concatenate([prior[:,0,None,None]*baseline*future[:,0],
                           weighted.reshape(3,h.N-1,-1)],axis=1)
    centered=coeff/evidence[:,None,None]-prob[:,:,None]*mean[:,None,:]
    cov=query@centered
    den=scores*(1.-scores)
    utility=np.zeros_like(scores)
    good=den>1.e-14
    utility[good]=np.sum(cov[good]**2,axis=1)/(future.shape[0]*den[good])
    return evidence,scores,utility


def choices(gains):
    return [sorted(range(256),key=lambda i:-row[i])[:2] for row in np.round(gains,12).tolist()]


def test_case(row,tag,prior,prepared,all_positions):
    horizon,future,tables=prepared
    x,y=h.prices(row)
    d=row['data']
    work=d['work']
    ev=d['events']
    check(ev[0]==dict(n=0,orient=True,forecast=.5) and len(ev)==32,'opening')
    h.p.admissible(row['cost'])
    check(row['cost']['cpu']<15 and row['cost']['kib']<=4194304,'measured resources')
    ok=np.ones(h.N-1,dtype='u4')
    plain=1
    count=Counter()
    errors=[0.]*3
    for n,(words,f,menu_hash,voting) in enumerate(tables,1):
        event=ev[n]
        check([event[k] for k in ('n','menu','voting','prior')]==
              [n,menu_hash,voting,sha(ok.tobytes())],'prefix')
        gain_table=np.array(event['gain'])
        probabilities=np.array(event['forecast'])
        check(gain_table.shape==probabilities.shape==(3,256) and np.isfinite(gain_table).all()
              and gain_table.min()>=0 and probabilities.min()>=-1.e-12
              and probabilities.max()<=1+1.e-12,'logged ranges')
        order=choices(gain_table)
        idx=order[TAGS.index(tag)][0]
        check(event['choice']==order and event['index']==idx and words[idx]==x[n],'chosen action')
        count.update(events=1,ranked=3*len(words),diff_neutral=int(order[0][0]!=order[1][0]),
                     diff_scrambled=int(order[0][0]!=order[2][0]))
        if all_positions or n in (1,7,15,16,24,31):
            law,prob,utility=gain(n,ok,plain,prior,f,future)
            if y[0]:
                prob=1-prob
            for j,(actual,logged) in enumerate(((law,event['evidence']),(prob,probabilities),
                                                (utility,gain_table))):
                h.close(actual,logged,'posterior')
                errors[j]=max(errors[j],float(np.max(abs(actual-logged))))
            other=choices(utility)
            count.update(independent=1,independent_forecasts=3*len(words),
                         tie_flips=int(other!=order))
            if other!=order:
                for i,a in enumerate(order):
                    for j,k in enumerate(a):
                        check(abs(utility[i,k]-utility[i,other[i][j]])<=1.1e-12,'tie boundary')
        hits=f[idx]==(y[n]^y[0])
        plain&=int(hits[0])
        ok[hits[1:]]|=np.uint32(1<<n)
    reps=31-len(set(map(tuple,x[1:])))
    check(work==dict(tag=tag,arms=TAGS,prior=prior.tolist(),horizon=horizon,
                     readings=32,proposals=31*256,ranked=31*768,
                     evaluations=(31*256+128)*h.N,cross=31*256*128*25,
                     triples=31*12*122*121*120//6,final=sha(ok.tobytes()),
                     plain=plain,repeats=reps),'bills and assignments')
    count.update(trajectories=1,repeats=reps)
    return count,errors


def run(all_positions=False,tags=TAGS):
    prepared=prepare()
    training=json.loads((h.p.ROOT/'learning.json').read_bytes())
    result={}
    for tag in tags:
        path=h.p.ROOT/f'tapes-{tag}.json.gz'
        with gzip.open(path,'rt') as file:
            rows=json.load(file)
        check([(z['g'],z['k']) for z in rows]==h.CASES,'membership')
        count=Counter()
        errors=[0.]*3
        for i,row in enumerate(rows):
            p=h.weights(training,(row['g']-593400)%4)[[0,2,3]]
            tests,deviation=test_case(row,tag,p,prepared,all_positions or i<5)
            count.update(tests)
            errors=list(map(max,errors,deviation))
        result[tag]=dict(source=sha(path.read_bytes()),checked=count,
                         max_abs_error=dict(zip(('evidence','probability','gain'),errors)))
        del rows
    return result


if __name__=='__main__':
    print(canonical(run('--all' in sys.argv)).decode())
