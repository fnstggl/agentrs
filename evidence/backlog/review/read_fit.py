"""Alternative public-prefix reconstruction of structural gains and log likelihood."""
import argparse
from collections import Counter
from functools import lru_cache
from math import log
from fractions import Fraction
from pathlib import Path
import numpy as np
if __package__:
    from . import read_math as m
else:
    import read_math as m
check=m.check
GRID=np.array([-2,-1,1,2],dtype='i2')
LOG=np.log(np.arange(2,19)/20.)
METHODS='library random ridge climb level prior refined'.split()


def design(x,y,writes,readout,features=14):
    """Propagate coefficients, one basis vector for each possible address."""
    x,y=np.asarray(x),np.asarray(y)
    state=np.zeros((len(x),5,features),dtype='i2')
    design=np.empty((*x.shape,features),dtype='i2')
    I=np.eye(features,dtype='i2')
    for i,(token,reply) in enumerate(zip(x.T,y.T,strict=True)):
        polarity=token%2*2-1
        design[:,i]=np.einsum('nkj,k->nj',state[:,2:],readout)*polarity[:,None]
        state[:,1]=I[token//2]*polarity[:,None]
        for condition,table in zip((reply<0,reply>0),writes,strict=True):
            state[condition,2:]=state[condition][:,table]
    return design.reshape(-1,features)


def control(x,y):
    j=(x//2).ravel()
    d=(x%2*2-1).ravel()
    def summary(key):
        levels=np.where((j==key)&(key!=0),-5,5)*d
        return max(m.products(levels,y))
    numerators=list(map(summary,range(14)))
    key=numerators.index(max(numerators))
    return [key,[],[],[]],numerators[key]


def lprob(v,size):
    return log(v)-size*log(20)


def rational(X,y,d,factor):
    """Positive definite ridge systems. Eliminate integers before back substitution."""
    Q=8*(X.astype(int).T@X)+np.diag(np.rint(8*d).astype(int))
    a=np.c_[Q,8*factor*(X.astype(int).T@y)].tolist()
    n=len(a)
    prev=1
    for k in range(n-1):
        p=a[k][k]
        for i in range(k+1,n):
            if a[i][k]==0 and p==prev:
                continue
            for j in range(k+1,n+1):
                a[i][j]=(a[i][j]*p-a[i][k]*a[k][j])//prev
        prev=p
    exact=[Fraction(0)]*n
    for i in reversed(range(n)):
        exact[i]=(a[i][-1]-sum((a[i][j]*exact[j] for j in range(i+1,n)),Fraction(0)))/a[i][i]
    return np.array(list(map(float,exact)))


def compare_zero(M,y,penalty,factor):
    diag=np.full(M.shape[1],float(penalty))
    diag[1]*=.625
    a=rational(M,y,diag,factor)
    a[0]=0.
    b=rational(M[:,1:],y,diag[1:],factor)
    return int(np.any(rounded(a)[1:]!=rounded(b)))


def project(x,y,factor,penalty,constrain=False):
    d=np.full(x.shape[1],float(penalty))
    d[1]*=.625
    data=np.vstack([x,np.diag(np.sqrt(d))])
    rhs=np.r_[y*factor,np.zeros(len(d))]
    if constrain:
        return np.r_[0.,np.linalg.lstsq(data[:,1:],rhs,rcond=None)[0]]
    v=np.linalg.lstsq(data,rhs,rcond=None)[0]
    # Identify discontinuities including zero and half-integer quantizers.
    # Resolve numerically coincident cutoffs with the original normal equations.
    near=np.abs(2*v[1:]-np.rint(2*v[1:]))<1e-10
    if near.any():
        a=x.astype(float)
        u=np.linalg.solve(a.T@a+np.diag(d),factor*(a.T@y))
        check(np.max(abs(u-v))<1e-9,'ill-conditioned regression')
        v[1:][near]=u[1:][near]
    v[0]=0
    return v


def rounded(v):
    return np.minimum(np.maximum(np.around(v),-2),2).astype(int)


@lru_cache(maxsize=3)
def catalog(seed):
    index=m.rng(seed).integers(4,size=(2048,14))
    bank=GRID[index]
    bank[:,:2]=[0,2]
    return bank


def library(M,y,seed,stats):
    # Group identical signed observations to avoid materializing all outcomes.
    p=catalog(seed)
    unique,counts=np.unique(M*y[:,None],axis=0,return_counts=True)
    f=p.astype(float)@unique.T.astype(float)
    vals=LOG[8+f.astype(int)]@counts
    mirror=LOG[8-f.astype(int)]@counts
    ll=np.maximum(vals,mirror)
    ids=np.flatnonzero(ll>=ll.max()-1e-9)
    stats['catalog_candidates']+=len(p)
    if len(ids)>1:
        stats['catalog_ties']+=1
        # Exact numerator also verifies equality across any float reduction ties.
        num=[max(m.products(M@p[j],y)) for j in ids]
        dense=p[ids]@M.T*y
        vv=np.maximum(LOG[8+dense].sum(1),LOG[8-dense].sum(1))
        i=int(vv.argmax())
        check(num[i]==max(num),'catalog near tie')
        return p[ids[i]]
    return p[ids[0]]


def climb(M,y,start,stats):
    p=np.array([min(GRID,key=lambda a:abs(z-a)) for z in start],dtype=int)
    p[0]=0
    p[1]=2 if start[1]>=0 else -2
    trials=0
    for _ in range(10):
        changed=False
        for j in range(1,14):
            values=GRID[::3] if j==1 else GRID
            trial=np.tile(p,(len(values),1))
            trial[:,j]=values
            forecasts=trial@M.T*y
            # Compare likelihood numerators exactly. Only a tie may need
            # the optimizer's floating reduction convention.
            nums=[m.products(v,1)[0] for v in forecasts]
            best=max(nums)
            if nums.count(best)>1:
                stats['coordinate_ties']+=1
                winner=int(LOG[8+forecasts].sum(1).argmax())
                check(nums[winner]==best,'float tie')
            else:
                winner=nums.index(best)
            changed|=(p[j]!=values[winner])
            p[j]=values[winner]
            trials+=len(values)
        if not changed:
            break
    stats['coordinate_trials']+=trials
    return p,trials


def verify(tape,base,scale,n,stats):
    x,y=(np.asarray(tape[k][:n]) for k in ('x','y'))
    b=y.ravel()
    arms={k.removesuffix('-cold'):v for rec in (base,scale) for k,v in rec['arms'].items()
          if k.endswith('-cold')==(n==32)}
    key,numer=control(x,b)
    ll=lprob(numer,b.size)
    for name,spec in [('old',[0,[],[],[]]),('zero',m.ZERO),('keys',key)]:
        check(spec==arms[name]['spec'],'static choice')
    check(abs(ll-arms['keys']['work']['ll'])<1e-9,'static likelihood')
    designs=[design(x,y,w,m.READ) for w in (m.HOLD,m.UNDO)]
    check(all(np.all(np.abs(a).sum(1)<=4) for a in designs),'design')
    stats.update(fits=1)
    for name in METHODS:
        entry=arms[name]
        z=entry['work']
        if name in ('library','random','ridge','climb'):
            check(z['control']==key[0] and abs(z['start']-ll)<1e-9,'initial')
        trials=0
        sel=[(key,numer)]
        for M,w,(spec,score) in zip(designs,(m.HOLD,m.UNDO),z['entries'],strict=True):
            if name in ('library','random'):
                seed=425951 if name=='library' else 980992+n
                fit=library(M,b,seed,stats)
                trials+=2048
            else:
                factor=5 if name in ('ridge','climb') else 10
                penalty=40 if name in ('prior','refined') else 10
                start=project(M,b,factor,penalty)
                if name in ('climb','refined'):
                    fit,cost=climb(M,b,start,stats)
                    trials+=cost
                else:
                    fit=rounded(start)
                    trials+=1
                    changed=compare_zero(M,b,penalty,factor)
                    stats['altered_'+name]+=changed
                    if tape['k'] in ('Hold','Undo'):
                        stats['structural_altered_'+name]+=changed
            check(spec==[-1,fit.tolist(),w,m.READ],('suggestion',name,spec[1],fit))
            levels=M@fit
            check(np.array_equal(levels,m.trajectory(spec,x,y).ravel()),'matrix')
            val=max(m.products(levels,b))
            check(abs(lprob(val,b.size)-score)<1e-9,'likelihood')
            sel.append((spec,val))
        check(trials==z['trials'],'trials')
        best=max(z[1] for z in sel)
        options=[s for s,v in sel if v==best]
        check(entry['spec'] in options,('selection',name))
        if len(options)>1:
            stats['terminal_ties']+=1
            # Strict improvement is the documented incumbent convention.
            levels=m.trajectory(key,x,y).ravel()*b
            start=max(LOG[8+levels].sum(),LOG[8-levels].sum())
            at=int(np.argmax([start,*[v for s,v in z['entries']]]))
            check(entry['spec']==sel[at][0],'incumbent')
        stats.update(structural_candidates=2)


def run(root,buyers):
    report={}
    for name in buyers:
        files=[m.read(root,k+'-'+name) for k in ('buy','base','scale')]
        cnt=Counter()
        for tape,base,scale in zip(*files,strict=True):
            for n in (16,32):
                try:
                    verify(tape,base,scale,n,cnt)
                except Exception as error:
                    raise ValueError((name,tape['g'],tape['k'],n)) from error
        report[name]=cnt
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--buyers',nargs='+',default=m.BUYERS)
    args=p.parse_args()
    print(m.pack(run(args.root,args.buyers)).decode())
