"""Independent deployment, paid gain evidence and admission on the five tapes."""
from collections import Counter,defaultdict
from math import log,exp,floor,copysign
from pathlib import Path
import argparse
import numpy as np
from backlog.review import read_math as m,read_fit as f,read_deploy as d,read_model as r

check=m.check
METHODS='live identity initial n100 n1000 repeated scramble blind guard integral paired draw'.split()
TWO=[r.DENIAL.index(tuple(u[0])) for u in (m.HOLD,m.UNDO)]
STAGES=('initial','held','fresh')


def fixed(x,y):
    direct,p=f.control(x,y.ravel())
    return direct,log(p)-y.size*log(10)


def condition(X,seed,cnt):
    """X contains signed contributions including each observed reply."""
    base=X@seed
    alt=base[:,None,None]+X[:,1:,None]*(f.GRID[None,None,:]-seed[None,1:,None])
    score=np.log1p(alt.astype(float)*.1).sum(axis=0)
    score[0,1:3]=-np.inf
    normal=np.logaddexp.reduce(score,axis=1)
    integrated=(normal-np.log([2]+[4]*12)).sum()-12*np.log1p(base*.1).sum()
    value=np.exp(score-normal[:,None])@f.GRID
    chosen=np.rint(value)
    for j in np.flatnonzero(np.abs(abs(value)%1-.5)<=1e-10):
        # Re-evaluate boundary cases with the declared scalar arithmetic.
        lp=[0.]*4
        for row in alt[:,j][X[:,j+1]!=0]:
            for k,h in enumerate(row):
                lp[k]+=log(1.+.1*int(h))
        mass=[exp(q) if j or k in (0,3) else 0. for k,q in enumerate(lp)]
        z=((mass[0]+mass[1])+mass[2])+mass[3]
        a,b,c,d=(q/z for q in mass)
        u=2*(d-a)+(c-b)
        check(abs(value[j]-u)<1e-10,'boundary estimate')
        chosen[j]=copysign(floor(abs(u)+.5),u)
        cnt['boundary_replays']+=1
    return float(integrated),np.r_[0,chosen].astype('<i4')


def evidence(x,y,bank,cnt):
    weights=np.empty((18,14),dtype='<i4')
    logs=[]
    for j in range(18):
        spec=r.parse(bank,j)
        A=f.design(x,y,*spec[2:])
        X=A*y.ravel()[:,None]
        seed=np.asarray(spec[1])
        levels=X@seed
        mass=max(np.log1p(sign*levels*.1).sum() for sign in (1,-1))
        check(abs(mass/y.size-bank[j,14])<1e-11,'raw likelihood')
        score,weights[j]=condition(X,seed,cnt)
        logs.append(score)
    return np.array(logs),weights


def measured(weights,route,want_fixed,is_fixed):
    if is_fixed:
        return want_fixed
    return r.parse(weights,route)


def decision(work,tag,n,values,weights,direct,base,bypass):
    s=np.asarray(work['scores'])
    check(s.shape==(18,) and np.isfinite(s).all() and work['index']==int(np.argmax(s)),'rank')
    check(work['weights']==m.sig(weights.tobytes()) and work['control']==direct[0] and
          abs(work['baseline']-base/(12*n))<1e-11 and work['bypass']==bypass,'admission')
    check(np.allclose(work['integral'],values,atol=5e-10,rtol=0),'coordinate likelihoods')
    if tag in ('integral','paired','draw'):
        goal=values.copy()
        if tag=='paired':
            goal[[j for j in range(18) if j not in TWO]]=-1e6
        elif tag=='draw':
            goal=m.rng([129074,n]).random(18)
        check(np.allclose(s,goal,atol=5e-10,rtol=0) and work['prior'] is None,'fixed ranking')
    else:
        check(abs(np.exp(s).sum()-1)<1e-11 and len(bytes.fromhex(work['prior']))==32,
              'pretrained probabilities')
        if tag=='initial':
            check(np.allclose(s-s.max(),values-values.max(),atol=5e-10,rtol=0),'initial')
    return measured(weights,work['index'],direct,bypass)


def audit(tape,old,release,grade,cnt,choices,totals):
    check(tape['sha']==old['sha']==release['sha']==grade['sha'],'tape')
    arms=release['arms']
    check(set(arms)=={k+s for k in METHODS for s in ('','-cold')},'methods')
    cls='dynamic' if tape['k'] in m.LAWS[-2:] else 'direct'
    for n,suffix in ((16,''),(32,'-cold')):
        x,y=(np.array(tape[v][:n]) for v in ('x','y'))
        bank=np.array(old['banks'][str(n)],dtype='<f8')
        direct,base=fixed(x,y)
        integrated,weights=evidence(x,y,bank,cnt)
        gate=base>integrated.max()
        regular=base>bank[:,14].max()*x.size
        check(min(abs(base-integrated.max()),abs(base-bank[:,14].max()*x.size))>1e-9,
              'unresolved threshold')
        one=arms['live'+suffix]
        two=arms['identity'+suffix]
        check(all(v==two[k] for k,v in one.items() if k!='cost'),'byte repeat')
        shared=one['work']
        check(shared['bank']==m.sig(bank.tobytes()) and shared['bank']==
               old['arms']['live'+suffix]['work']['bank'],'retained proposals')
        for name in METHODS:
            a=arms[name+suffix]
            w=a['work']
            check(all(w[k]==shared[k] for k in ('extra','bank','weights','integral')),'common gains')
            if name=='guard':
                check(all(w[k]==shared[k] for k in shared if k!='bypass'),'guard mechanism')
            spec=decision(w,name,n,integrated,weights,direct,base,gate if name=='guard' else regular)
            z=r.bytecode(spec)
            check(all(z[k]==a[k] for k in d.BRIEF),'program')
        choices[cls+'/'+str(n)].update(cases=1,live=int(regular),guard=int(gate),
              into_direct=int(gate and not regular),out_of_direct=int(regular and not gate))
        cnt.update(profiles=18,prefixes=1)
    result=d.unit(tape,release,grade,'mix',cnt)
    for stage in STAGES:
        check(result['live',stage]==result['identity',stage],'repeat grade')
        for name in METHODS:
            row=result[name,stage]
            totals[cls+'/'+stage+'/'+name].update(cases=1,ae=row[0],reached=row[6],exact=row[-1])


def run(root,buyers):
    totals=defaultdict(Counter)
    choices=defaultdict(Counter)
    bills={}
    for b in buyers:
        blocks=[m.read(root,stem+'-'+b) for stem in ('buy','learned','mix','grade-mix')]
        c=Counter()
        for t,old,release,grade in zip(*blocks,strict=True):
            try:
                audit(t,old,release,grade,c,choices,totals)
            except Exception as e:
                raise ValueError((b,t['g'],t['k'])) from e
        bills[b]=c
    return dict(bills=bills,admission=choices,results=totals)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--buyers',nargs='+',default=m.BUYERS)
    args=ap.parse_args()
    print(m.pack(run(args.root,args.buyers)).decode())
