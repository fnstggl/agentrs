"""Conditional two-clause audit and independent reconstruction of Adam updates."""
from collections import Counter
from pathlib import Path
from random import Random
import ctypes as ct
import hashlib
import json
import math
import sys
import numpy as np


def check(x,msg):
    if not x:
        raise ValueError(msg)


def canonical(x):
    return json.dumps(x,allow_nan=False,sort_keys=True,separators=(',',':')).encode()


def digest(x):
    return hashlib.sha256(x if isinstance(x,bytes) else canonical(x)).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def file_hash(p):
    return digest(Path(p).read_bytes())


def reader(path):
    f=ct.CDLL(str(Path(path).resolve())).outlook_check
    f.argtypes=[ct.c_int]+[ct.c_void_p]*6
    f.restype=ct.c_int
    return f


ZERO='''peak_per_mode splits pruned unions approvals eligibilities joint_word_positions
action_box_pairs metadata_goals terminal_evaluations deliveries proposals duplicates
incompatible ranked refinements selected_id_hits check_draws check_goals check_id_hits'''.split()
FILES='''receiver/mass.cpp receiver/mass.py receiver/disagree.py receiver/marginal.md
receiver/review/solver.cpp receiver/review/solver.py receiver/lessons.py'''.split()


def forecast(fn,i,codes,chosen):
    # Only the selected side, its opening and the public schedule are inputs.
    check(len(codes)==len(set(codes))==30 and all(type(c) is int and 0<=c<8448 for c in codes),
          'schedule')
    check(len(chosen)==16 and set(chosen)<={0,1} and chosen[0]==chosen[1],'calibration')
    q=np.array(codes,np.int32)
    bits=np.array([int(v==chosen[0]) for v in chosen[2:]],np.int32)
    counts=np.zeros(6,np.int32)
    picks=np.empty((64,3),np.int32)
    d=np.empty((64,8),np.int32)
    out=np.empty((64,16),np.uint8)
    result=fn(18996350+i,*(v.ctypes.data for v in (q,bits,counts,picks,d,out)))
    check(result==0,'independent support or draws')
    a,b,k,words,n,rng=map(int,counts)
    cost=dict.fromkeys(ZERO,0)
    cost.update(context_bits=64*8*256,random_contexts=256,fork_evaluations=512*64,
                draws=64,rectangles=k,count=a+b,latch=a,recheck=b,
                conditioning_word_positions=words,paid_check_steps=n,rng_calls=rng)
    lock=dict(i=i,draw=digest(picks.astype('<i4').tobytes()),cost=cost,
              features=digest(d.astype('<i4').tobytes()),predictions=digest(out.tobytes()),
              tests=64*16)
    lock['before']=digest(lock)
    return lock,picks,d,out


def target(bits,opening,forecasts):
    check(len(bits)==16 and set(bits)<={0,1},'future')
    y=np.equal(bits,opening)
    return (forecasts!=y).sum(1)


def orientation(i,row):
    # Retrospective port check, separate from the forecast and loss.
    rng=Random(18496350+i)
    def guard():
        features=rng.sample(range(8),4)
        pattern=[rng.randrange(2) for _ in features]
        def evaluate(x):
            tags=(x>>4&1,x>>3&1,x>>2&1,x>>7&1,x>>1&1,x>>6&1,x&1,x>>5&1)
            return ((tags[features[0]]==pattern[0] and tags[features[1]]==pattern[1]) or
                    (tags[features[2]]==pattern[2] and tags[features[3]]==pattern[3]))
        return evaluate
    a,d=guard(),guard()
    sign=rng.randrange(2)
    order=rng.sample(['latch','recheck'],2)
    answers=[[],[]]
    for c in row['codes']:
        x=c if c<256 else (c-256)//32
        z=(x&224)+(c%32)
        swapped=(z&7)*32+(z&24)+(z>>5)
        for j,kind in enumerate(order):
            if c<256:
                bit=a(x)
            elif a(x):
                bit=not a(swapped)
            else:
                bit=d(x) and a(z) and (kind=='latch' or d(z))
            answers[j].append(int(bit)^sign)
    for j in range(2):
        check([1-sign,1-sign]+answers[j]==row['observed'][j]+row['future'][j],
              'port replay')
    return sign,order[i%2]


def source(root):
    practice,folder=root/'practice',root/'outlook'
    paid=read(practice/'index')
    index=read(folder/'index')
    check(len(paid)==len(index)==500,'data lengths')
    key=read(folder/'key')
    check(key==dict(paid=digest(paid),sources={p:file_hash(p) for p in FILES}),'sources')
    return key,paid,index


def examples(fn,root,paid,index):
    columns=Counter()
    stats=Counter()
    classes=Counter()
    mass=[]
    digest_stream=hashlib.sha256()
    result=np.empty((500,20,64,9),dtype='<i4')
    cpu=0.
    for j in range(500):
        rows=read(root/'practice'/f'{j}.json')[0]
        data,timing=read(root/'outlook'/f'{j}.json')
        check(len(rows)==len(data['rows'])==20 and digest(rows)==paid[j] and digest(data)==index[j],
              f'index block {j}')
        check(min(timing['time'])>=0 and timing['peak']>0,'outlook timer')
        cpu+=timing['time'][0]
        for k,(example,stored) in enumerate(zip(rows,data['rows'],strict=True)):
            i=20*j+k
            check(example['i']==i and example['commit']==digest([example['codes'],example['observed']]),
                  f'prefix {i}')
            side=i%2
            y=example['observed'][side]
            lock,picks,d,pred=forecast(fn,i,example['codes'],y)
            check(lock=={k:v for k,v in stored.items() if k!='errors'},f'pre-reward {i}')
            err=target(example['future'][side],y[0],pred)
            check(err.tolist()==stored['errors'],f'errors {i}')
            result[j,k,:,:8]=d
            result[j,k,:,8]=err
            stats.update({name:v for name,v in lock['cost'].items() if v})
            mass.append(lock['cost']['count'])
            sign,mode=orientation(i,example)
            check(sign==1-y[0] and mode in ('latch','recheck'),'sign draw')
            classes[f'{mode}_{sign}']+=1
            duplicate=64-len(set(map(tuple,picks)))
            columns.update(duplicates=duplicate,episodes_repeated=int(duplicate>0),
                           side1=side,errors=int(err.sum()),zero_errors=int((err==0).sum()),
                           single_mode=int(not min(lock['cost']['latch'],lock['cost']['recheck'])))
        raw=result[j].tobytes()
        check(digest(raw)==data['arrays'],'array commitment')
        p=root/'outlook'/f'{j}.raw'
        if p.exists():
            check(p.read_bytes()==raw,'raw bytes')
        digest_stream.update(raw)
    return result,dict(cost=stats,signs=classes,episodes=columns,arrays=digest_stream.hexdigest(),
                       support_range=[min(mass),float(np.median(mass)),max(mass)],cpu=cpu)



def softmax(theta):
    denom=math.fsum(map(math.exp,theta))
    return np.array([math.exp(v)/denom for v in theta])


def evaluate(z,theta,denom,shift):
    W=softmax(theta)
    X=z[:,:,:8].astype(float)/(256*denom)
    y=z[(np.arange(20)+shift)%20,:,8]/16
    # Center only the residual. Since it sums to zero in each group,
    # dL/dW can be evaluated from the original uncentered distances.
    resid=np.einsum('ijk,k->ij',X,W)-y
    resid-=resid.mean(axis=1)[:,None]
    g=np.einsum('ijk,ij->k',X,resid)/resid.size
    J=np.diag(W)-np.outer(W,W)
    return float(np.vdot(resid,resid)/(2*resid.size)),J@g


def audit_training(root,tag,denom,blocks,key,index):
    path=root/(('cost63-' if denom==63 else 'cost-')+tag)
    expected=dict(prior=key,code=file_hash('receiver/weigh.py'),data=digest(index),shifted=tag=='shuffled')
    if denom==63:
        expected['others']=file_hash('receiver/others.py')
    check(read(path/'lock')==expected,'weight sources')
    rows=read(path/'steps.json')
    check(len(rows)==500,'trajectory length')
    theta,m,v=np.zeros((3,8))
    shift=10 if tag=='shuffled' else 0
    trace=[]
    cpu=0.
    for j,(z,row) in enumerate(zip(blocks,rows,strict=True),start=1):
        loss,grad=evaluate(z,theta,denom,shift)
        if j in (1,5,50,500):
            steps=np.eye(8)*1.e-5
            numerical=np.array([(evaluate(z,theta+e,denom,shift)[0]-evaluate(z,theta-e,denom,shift)[0])
                                /2.e-5 for e in steps])
            check(np.max(np.abs(numerical-grad))<1e-10,'gradient perturbation')
        m+=.1*(grad-m)
        v+=.001*(grad**2-v)
        rate=.03*math.sqrt(1.-.999**j)/(1.-.9**j)
        theta-=rate*m/(np.sqrt(v)+1.e-8*math.sqrt(1.-.999**j))
        trace.append({k:row[k] for k in ('step','loss','grad','theta','weights')})
        observed=np.r_[row['loss'],row['grad'],row['theta'],row['weights']]
        wanted=np.r_[loss,grad,theta,softmax(theta)]
        check(row['step']==j and np.max(np.abs(observed-wanted))<1e-11,
              f'update {j}, {denom}, {tag}')
        check(min(row['read']+row['update'])>=0 and row['peak']>0,'step bill')
        cpu+=row['read'][0]+row['update'][0]
        if j==5 and tag=='parity':
            theta,m,v=np.array(json.loads(canonical([s.tolist() for s in (theta,m,v)])))
    ck=path/'checkpoint'
    if ck.exists():
        state=read(ck)
        check(state['steps']==rows and state['lock']==expected and
              np.max(np.abs(state['state']-np.array([theta,m,v])))<1e-11,'final moments')
    return dict(trace=digest(trace),weights=rows[-1]['weights'],cpu=cpu,
                loss=math.fsum(step['loss'] for step in rows)/len(rows))


def run(root,library):
    key,paid,index=source(root)
    blocks,data=examples(reader(library),root,paid,index)
    fits={}
    delta={}
    for denom in (64,63):
        names=('live','shuffled','parity')
        fits[denom]={tag:audit_training(root,tag,denom,blocks,key,index) for tag in names}
        check(fits[denom]['live']['trace']==fits[denom]['parity']['trace'],'trajectory parity')
    for name in ('live','shuffled'):
        change=np.subtract(fits[63][name]['weights'],fits[64][name]['weights'])
        delta[name]=dict(half_l1=float(np.abs(change).sum()/2),largest=float(np.abs(change).max()))
    return dict(outlook=data,training=fits,normalization_effect=delta)


if __name__=='__main__':
    print(canonical(run(Path(sys.argv[1]),sys.argv[2])).decode())
