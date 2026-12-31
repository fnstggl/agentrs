"""Independent score and accounting checks for the conventional prefix searches."""
from collections import Counter
from itertools import product
from pathlib import Path
import sys
import numpy as np

if __package__:
    from . import check_tariff as t
else:
    import check_tariff as t

check=t.check
c=t.c
NAMES=('single','random','coordinate','joint')


def slate():
    # MT19937 raw words, rejection before truncating to 40,950 options.
    # libstdc++ with 32-bit engine, 32-bit target.
    n=40950
    v=np.random.RandomState(48282).randint(2**32,size=100000,dtype=np.uint64)*n
    a=(v[(v%(1<<32))>=2**32%n]>>32)
    a=a[:3*(len(a)//3)].reshape(-1,3)
    keep=(np.diff(np.sort(a,axis=1),axis=1)>0).all(1)
    out=a[keep][:32768].astype(np.intp)
    check(out.shape==(32768,3) and out[0].tolist()==[15060,21191,24043],'random stream')
    return out


def library():
    bank=[]
    static=[c.BASE]
    for z in product(range(3),repeat=10):
        if min(z.count(i) for i in range(3))>=2:
            bank.append(z)
        if (z.count(0),z.count(1),z.count(2))==(4,3,3) and z.index(1)<z.index(2):
            static.append(z)
    check(len(bank)==40950 and len(static)==2101,'counts')
    return np.asarray(bank,np.int8)-1,np.asarray(static,np.int8)


def objective(y,x):
    a=np.asarray(y,dtype=np.float64)*(1 if y[0]>=0 else -1)
    prior=np.array([10.,3.5,3.5,3.5])
    r=3/64
    d=np.ones((len(x),len(y),4))
    d[:,:,1:]=x
    h=d.transpose(0,2,1)
    beta=np.linalg.solve(h@d+r*np.eye(4),((h@a)+r*prior)[...,None])[...,0]
    e=(d@beta[...,None])[...,0]-a
    shift=abs(beta-prior)
    return (e**2).sum(1)+r*(shift**2).sum(1)+9*(np.maximum(0,shift-2)**2).sum(1)


def work(z):
    w=z['work']
    check(len(w)==11 and all(type(i) is int and i>=0 for i in w),'counters')
    check(w[:4]==[1,0,32767,0] and w[4]%(40950*3)==0 and
          10<=w[4]//(40950*3)<=30 and 40950*w[5]==2*w[4],'sweeps')
    check(w[6]+w[9]==27*40000 and w[7]<=w[6] and w[8]>=1 and w[10]==40000,'jobs')
    check(len(z['scores'])==len(z['ids'])==4 and sorted(z['scores'],reverse=True)==z['scores'],
          'elite scores')
    return w[4]-w[5],w[6]-w[7]


def design(x,parts,patterns):
    jobs=np.asarray([[row.count(j) for j in range(10)] for row in x],np.int8)
    fixed=jobs@(parts[:,:,None]==np.arange(3)).astype(np.int8)
    return fixed,t.dictionary(x,patterns)


def run(folder,buyer,lib,draws):
    patterns,parts=lib
    fixed_lookup={tuple(z):i for i,z in enumerate(parts[1:],1)}
    counters=Counter()
    gap=0.
    def close(a,b):
        nonlocal gap
        check(abs(a-b)<=1e-7+1e-8*abs(b),'objective mismatch')
        gap=max(gap,float(abs(a-b)))
    last=None
    for tape,fit in zip(t.archive(folder,'tapes',buyer),t.archive(folder,'search',buyer),strict=True):
        x,readings=t.evidence(tape)
        if last!=x:
            fixed,tables=design(x,parts,patterns)
            last=x
        for n in (16,32):
            y=readings[:n]
            part=fit['caps'][str(n)]
            m=part['models']
            v=part['bill']
            check(v['simulated']==2*40950*n and v['static']==2101 and v['seed']==48282,'bill')
            f=objective(y,fixed[:,:n])
            i=fixed_lookup[tuple(m['static']['recipe'])]
            check(m['base']['kind']=='Original' and m['base']['recipe']==c.BASE and
                  m['static']['kind']=='Rebind','baselines')
            close(m['base']['loss'],f[0])
            close(m['static']['loss'],f[i])
            close(f[i],min(f[1:]))
            counters.update(fits=1,static=len(f),dictionary=v['simulated'])
            winners={}
            for law,cols in zip(c.LAWS[3:],tables):
                stats=v[law]
                sweeps,moves=work(stats)
                ids=np.asarray(stats['ids'])
                check(ids.shape==(4,3) and np.all((ids>=0)&(ids<40950)) and
                      all(len(set(q))==3 for q in ids),'eligible triples')
                selected=objective(y,cols[:n].T[ids].transpose(0,2,1))
                for j,(score,loss) in enumerate(zip(selected,stats['scores'])):
                    close(score,loss)
                    s=NAMES[j]
                    if s not in winners or loss<winners[s][0]:
                        winners[s]=(loss,law,patterns[ids[j]].tolist())
                check(np.array_equal(ids[0],draws[0]) and np.any((ids[1]==draws).all(1)),'random candidate')
                best=min(np.min(objective(y,cols[:n].T[z].transpose(0,2,1))) for z in np.split(draws,8))
                close(best,selected[1])
                counters.update(retained=4,random=len(draws),sweep_scores=sweeps,job_scores=moves)
            for s,(loss,law,recipe) in winners.items():
                check((m[s]['loss'],m[s]['kind'],m[s]['recipe'])==(loss,law,recipe),'law winner')
            pick='base' if m['base']['loss']<=(2.5 if n==16 else 4) else (
                'static' if m['static']['loss']<m['joint']['loss'] else 'joint')
            check(pick==v['choice'] and m[pick]==m['protected'],'protected')
            counters['protected_'+pick]+=1
    return dict(max_error=gap,counters=counters)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('changeover')
    lib,draws=library(),slate()
    print(c.canonical({b:run(folder,b,lib,draws) for b in sys.argv[2:] or t.BUYERS}).decode())
