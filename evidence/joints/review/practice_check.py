"""Independent direct reader for the two-mount learning records."""
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys
import numpy as np

HISTORIES=8
LABELS=('uniform','early','late','early_shuffled','late_shuffled')
NAMES=((0,False),(100,False),(1000,False),(100,True),(1000,True))


def require(test,why):
    if not test:
        raise ValueError(why)


def shift(mask,offset):
    return sum((mask>>(j^offset)&1)<<j for j in range(4))


def orbits():
    group=tuple(tuple(shift(m,k) for m in range(16)) for k in range(4))
    for a,b in product(range(4),repeat=2):
        require(tuple(group[a][group[b][m]] for m in range(16))==group[a^b],
                'translation subgroup closure')
    classes=sorted(set(tuple(sorted(set(g[m] for g in group))) for m in range(16)))
    require(sorted(sum(classes,()))==list(range(16)), 'partition')
    require([min(v) for v in classes]==[0,1,3,5,6,7,15], 'orbit order')
    fixed=[sum(i==j for i,j in enumerate(row)) for row in group]
    require(sum(fixed)==4*len(classes), 'Burnside')
    sizes=[]
    for cls in classes:
        for seed in cls:
            freq=Counter(shift(seed,g) for g in range(4))
            require(set(freq)==set(cls) and len(set(freq.values()))==1,'stabilizer')
        draws=Counter(product((shift(cls[0],g) for g in range(4)),repeat=5))
        require(set(draws)==set(product(cls,repeat=5)) and len(set(draws.values()))==1,
                'independent orientation multiplicity')
        sizes.append(len(draws))
    return classes,dict(orbits=classes,fixed=fixed,lifts=sizes,distinct=sum(sizes))


CLASSES,GROUP=orbits()


def practice(h):
    # Reconstruct the allowed synthetic checks. No hidden part feeds estimation.
    source=Random(912000+h)
    coin=Random(932000+h)
    log=[]
    frequencies=Counter()
    rates=Counter()
    for _ in range(1000):
        integer=source.randrange(5)
        if integer<2:
            phase=source.getrandbits(1)
            table=[int((u^v)==phase) for u,v in product(range(2),repeat=2)]
        elif integer<4:
            forbidden=source.randrange(4)
            table=[int(p!=forbidden) for p in range(4)]
        else:
            mask=source.randrange(16)
            table=[mask>>p&1 for p in range(4)]
        f=source.choice([1,3,5])
        m=source.choice([1,3,5])
        reverse=source.getrandbits(1)
        rates[f'{f},{m},{reverse}']+=1
        frequencies[integer]+=1
        y=[]
        for ok in [1,0]+2*table:
            numerator=20-m if ok else f
            if reverse:numerator=20-numerator
            y.append(int(coin.random()<numerator/20))
        log.append(y)
    return log,dict(source=[frequencies[i] for i in range(5)],rates=dict(sorted(rates.items())))


def questions(x):
    require(type(x)==list and len(x)==10 and x[:2]==[[],[0,1]],'calibration')
    for i,w in enumerate(x):
        require(type(w)==list and all(type(t)==int for t in w),'token encoding')
        if i>=2:
            u,v=divmod((i-2)%4,2)
            require(sorted(w)==[u,2+v,9],'two-mount sweep')
    tokens=sum(map(len,x))
    fields=sum(2+(t>=8) for w in x for t in w)
    actions=tokens+2*len(x)
    require((tokens,fields,actions)==(26,60,46),'accounting')
    return dict(tokens=tokens,fields=fields,actions=actions)


def validate(record,h):
    require(record['h']==h and type(record['h'])==int,'history')
    work=questions(record['x'])
    y=record['y']
    require(type(y)==list and len(y)==1000 and all(type(w)==list and len(w)==10 and
        all(type(b)==int and b in (0,1) for b in w) for w in y),'binary transcript')
    expected,metadata=practice(h)
    require(y==expected,'response replay')
    return dict(**work,**metadata)


def responses(n):
    return ((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(np.int64)


def likelihood(openers=True,sweeps=2):
    # Integer numerator explicitly integrates over every mask and sensor row.
    n=2*int(openers)+4*sweeps
    y=responses(n)
    joint=np.zeros((len(y),7),np.int64)
    for j,cls in enumerate(CLASSES):
        for mask,f,m,flip in product(cls,(1,3,5),(1,3,5),range(2)):
            good=([True,False] if openers else [])+[mask>>p&1 for p in range(4)]*sweeps
            rates=np.array([20-m if ok else f for ok in good])
            if flip:rates=20-rates
            events=np.where(y,rates,20-rates)
            joint[:,j]+=np.prod(events,axis=1,dtype=np.int64)
        joint[:,j]*=4//len(cls)
    den=72*20**n
    require(np.all(joint.sum(axis=0)==den),'probability normalization')
    require(np.all(joint>0),'unreachable response')
    require(np.array_equal(joint,joint[::-1]),'display symmetry')
    return joint,den


def shuffle(y,h):
    rng=Random(952000+h)
    transformed=[]
    for row in y:
        tail=row[2:]
        rng.shuffle(tail)
        transformed.append(row[:2]+tail)
    require(all((before[:2],sum(before))==(after[:2],sum(after))
                for before,after in zip(y,transformed)),'scramble')
    return transformed


def codes(y):
    return np.array([sum(b<<i for i,b in enumerate(row)) for row in y],dtype=int)


def estimates(M):
    # Aggregate repeated response vectors independently of input order.
    unique,count=np.unique(M,axis=0,return_counts=True)
    prob=np.full(7,1/7)
    traj=[]
    for step in range(41):
        hits=unique@prob
        ll=float(count@np.log(hits))
        obj=ll+float(np.log(prob).sum())
        traj.append(dict(step=step,p=prob.tolist(),ll=ll,penalized=obj))
        if step<40:
            report=(count[:,None]*(unique*prob)/hits[:,None]).sum(axis=0)
            prob=(1+report)/(len(M)+7)
        require(np.min(prob)>0 and abs(prob.sum()-1)<2e-13,'pseudocount')
    require(min(np.diff([r['penalized'] for r in traj]))>=-1.e-10,'EM objective')
    return traj


def fit(y,h,L):
    ids=codes(y)
    scrambled=codes(shuffle(y,h))
    live=L[ids]
    control=L[scrambled]
    out={}
    for key,(n,null) in zip(LABELS,NAMES):
        M=(control if null else live)[:n]
        traj=estimates(M)
        out[key]=(traj,M)
    return out


def check_fit(o,h,results):
    require(o['h']==h and set(o['priors'])==set(LABELS),'fit mapping')
    maxerr=0.
    for name,(traj,M) in results.items():
        got=np.asarray(o['priors'][name],float)
        expected=np.array(traj[-1]['p'])
        require(got.shape==(7,) and np.isfinite(got).all() and (got>0).all() and
                abs(got.sum()-1)<1.e-12,'shape prior')
        error=float(abs(got-expected).max())
        require(error<2.e-12,'fit discrepancy '+name)
        maxerr=max(maxerr,error)
    return maxerr


def exact_rank(a):
    # Empty calibration creates exact column aliases. Establish residual rank
    # by rational elimination over representative response-row vectors.
    basis={}
    for row in np.unique(a,axis=0):
        r=list(map(lambda x:Fraction(int(x)),row))
        for j,v in sorted(basis.items()):
            s=r[j]
            if s:r=[a-s*b for a,b in zip(r,v)]
        if any(r):
            j=next(i for i,x in enumerate(r) if x)
            basis[j]=[x/r[j] for x in r]
        if len(basis)==a.shape[1]:break
    return len(basis)


def sensitivity(joint,den):
    short=likelihood(True,1)[0]
    blank=likelihood(False,2)[0]
    # The same expression under infinite uniform scrambling of all eight
    # answer positions is sufficient given (calibration, count of ones).
    a=responses(10)
    compact=np.zeros((36,7),np.int64)
    np.add.at(compact,a[:,0]+2*a[:,1]+4*a[:,2:].sum(axis=1),joint)
    keys={'double':joint,'single':short,'no_calibration':blank,'tail_count':compact}
    ranks={k:exact_rank(v) for k,v in keys.items()}
    ties={k:[[i,j] for i in range(7) for j in range(i) if np.array_equal(v[:,i],v[:,j])]
          for k,v in keys.items()}
    tv=[[float(np.abs(joint[:,i]-joint[:,j]).sum()/(2*den)) for j in range(7)]
        for i in range(7)]
    for offset in range(4):
        perm=[0,1]+[k+(i^offset) for k in [2,6] for i in range(4)]
        require(np.array_equal(joint[codes(a[:,perm])],joint),'position reversal')
    # Exchanging the two mounts swaps unary-endpoint shapes 3 and 5.
    perm=[0,1,2,4,3,5,6,8,7,9]
    require(np.array_equal(joint[codes(a[:,perm])],joint[:,[0,1,3,2,4,5,6]]),'transpose')
    return dict(rank=ranks,ties=ties,tv=tv)


def digest(record):
    return sha256(json.dumps(record,sort_keys=True,separators=(',',':'),
                             allow_nan=False).encode()).hexdigest()


def wire_likelihood():
    # Serialization compatibility only. Reproduce binary64 sensor order,
    # separate means over noise options and within-shape orientation.
    z=np.array([[1,0]+[int(m>>i&1) for i in range(4)]*2 for m in range(16)])
    sensors=np.array([((20-f,m) if s else (f,20-m))
             for s,f,m in product(range(2),(1,3,5),(1,3,5))],float)/20
    out=np.ones((1024,len(sensors),16))
    for b in range(10):
        p=sensors[:,z[:,b]]
        out*=np.where((np.arange(1024)>>b&1)[:,None,None],p,1-p)
    aggregate=out.mean(axis=1)
    return np.column_stack([aggregate[:,g].mean(axis=1) for g in CLASSES])


def check_steps(record,learnt,result,Lbinary):
    h=record['h']
    require(digest(record)==learnt['source'],'practice source')
    require(learnt['groups']==list(map(list,CLASSES)),'shape order')
    require(set(learnt['details'])==set(LABELS[1:]),'trajectories')
    err=[0.,0.,0.]
    minimum=1.e6
    logp_down=0
    for k,(n,mixed) in zip(LABELS[1:],NAMES[1:]):
        v=learnt['details'][k]
        trail,_=result[k]
        rows=shuffle(record['y'],h) if mixed else record['y']
        indices=codes(rows[:n])
        require(v['commit']==sha256(Lbinary[indices].tobytes()).hexdigest(),'likelihood bytes')
        require(v['n']==n and len(v['steps'])==40,'training steps')
        for actual,pred in zip(v['steps'],trail[:40]):
            w=np.array(actual['w'])
            require(w.shape==(7,) and np.isfinite(w).all(),'weights')
            delta=[abs(w-np.array(pred['p'])).max(),abs(actual['logp']-pred['ll']),
                   abs(actual['objective']-pred['penalized'])]
            require(np.isfinite(delta).all(),'trajectory finite')
            err=[max(a,float(b)) for a,b in zip(err,delta)]
        minimum=min(minimum,float(min(np.diff([w['penalized'] for w in trail]))))
        logp_down+=int(sum(np.diff([w['ll'] for w in trail]) < -1.e-10))
    require(err[0]<2.e-12 and max(err[1:])<1.e-9,'trajectory reconstruction')
    return err,minimum,logp_down


def cost(receipt):
    for k in ['kib','cpu','wall']:
        t=receipt[k]
        require(type(t) in (int,float) and np.isfinite(t) and t>=0.,'cost')
    return receipt['cpu']


def load(root):
    return (json.loads(gzip.decompress((root/'practice.json.gz').read_bytes())),
            json.loads((root/'learning.json').read_bytes()))


def read(root):
    records,learning=load(root)
    require(len(records)==len(learning)==HISTORIES,'roster')
    joint,den=likelihood()
    L=joint/den
    compatible=wire_likelihood()
    discrepancy=float(abs(L-compatible).max())
    require(discrepancy<1.e-15,'serializer compatibility')
    rows=[]
    work=Counter()
    rates=Counter()
    posterior={}
    fit_errors=[]
    cpu=[0.,0.]
    min_objective=1.e6
    decreases=0
    predictive=[]
    for h,(record,weight) in enumerate(zip(records,learning)):
        charge=validate(record,h)
        rates.update(charge['rates'])
        require(record['x'][2:]==[[i,2+j,9] for i,j in product(range(2),repeat=2)]*2,
                'canonical question order')
        bill=dict(requests=10000,resets=10000,
                  **{k:1000*charge[k] for k in ('fields','actions','tokens')})
        require(record['bill']==bill,'practice count')
        work.update(bill)
        cpu[0]+=cost(record['cost'])
        cpu[1]+=cost(weight['cost'])
        result=fit(record['y'],h,L)
        err=check_fit(weight,h,result)
        trajectory,minimum,down=check_steps(record,weight,result,compatible)
        fit_errors.append([err]+trajectory)
        min_objective=min(min_objective,minimum)
        decreases+=down
        live=result['late'][1]
        row={}
        quality=[]
        for name in LABELS:
            state=result[name][0][-1]
            p=np.array(state['p'])
            idx=np.argsort(-p,kind='stable')
            pair=idx[:2].tolist()
            row[name]=pair
            posterior.setdefault(name,[]).append(p.tolist())
            if name in ('uniform','early','early_shuffled'):
                quality.append(float(np.log(live[100:]@p).mean()))
        rows.append(dict(h=h,leading=row))
        predictive.append(quality)
    comparison=np.array(predictive)
    return dict(practice_sha256=sha256((root/'practice.json.gz').read_bytes()).hexdigest(),
            learning_sha256=sha256((root/'learning.json').read_bytes()).hexdigest(),
            observations=work,rate_frequencies=dict(sorted(rates.items())),
            practice_and_training_cpu=cpu,grammar=GROUP,
            likelihood_denominator=den,serialization_max_error=discrepancy,
            commitment_count=len(rows)*4,trajectory_points=len(rows)*40*4,
            fit_errors=dict(zip(('final','step','logp','penalized'),np.max(fit_errors,axis=0).tolist())),
            min_penalized_step=min_objective,raw_logp_decreases=decreases,
            model_sensitivity=sensitivity(joint,den),leading_pairs=rows,
            average_mass={k:np.mean(p,axis=0).tolist() for k,p in posterior.items()},
            practice_suffix=dict(order=['uniform','early','early_shuffled'],
                    count_per_history=900,mean_logp=comparison.mean(0).tolist(),
                    early_beats_uniform=int(sum(comparison[:,1]>comparison[:,0])),
                    early_beats_shuffled=int(sum(comparison[:,1]>comparison[:,2]))))


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
    print(json.dumps(read(root),indent=2,allow_nan=False))
