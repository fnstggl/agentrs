"""Finite goal Gram by counting format sequences. Check both posterior projections."""
from collections import Counter
from functools import lru_cache
from math import comb
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import belief_read as b
else:
    import belief_read as b
m=b.m
check=m.check
INDEX=b.INDEX
D=2048
SIZE=np.array([(i%1024).bit_count() for i in range(D)])


def product_count(a,c,j,mixed,lengths=range(12,19),alphabet=10):
    # Counts of format sequences. S is a subset of both-selected
    # where the two procedures still return the same individual flag.
    none,left,right,both,same=1,0,0,0,0
    top=max(lengths)
    total=0
    for i in range(1,top+1):
        same=(alphabet-int(mixed))*same+j*none
        both=alphabet*both+c*left+a*right+j*none
        left=(alphabet-c)*left+(a-j)*none
        right=(alphabet-a)*right+(c-j)*none
        none=(alphabet-a-c+j)*none
        check(none+left+right+both==alphabet**i and same<=both,'partition')
        if i in lengths:
            total+=(both+same)*alphabet**(top-i)
    return total,4*alphabet**top*len(lengths)


@lru_cache(None)
def geometry():
    k=np.zeros((2,11,11,11))
    for a in range(11):
        for c in range(11):
            for j in range(max(0,a+c-10),min(a,c)+1):
                for mixed in (0,1):
                    num,den=product_count(a,c,j,mixed)
                    k[mixed,a,c,j]=num/den
    masks=np.arange(1024)
    shape=(SIZE[masks,None],SIZE[None,masks],SIZE[masks[:,None]&masks])
    a=k[0][shape]
    b=k[1][shape]
    kernel=np.block([[a,b],[b,a]])
    return kernel,kernel[:,INDEX].copy(),kernel[np.ix_(INDEX,INDEX)]


def encode(rule):
    kind,s=rule
    if kind=='Plain':
        return 1023
    return sum(1<<j for j in s)+(1024 if kind=='Revise' else 0)


def ids(record):
    return [encode(rule) for rule in record['rules']]


def close(x,y):
    check(np.max(abs(np.array(x)-y))<1e-11,'rounding')


def risks(c):
    g,transfer,base=geometry()
    mass=c.sum(1)
    h=transfer@mass
    norm=mass@h[INDEX]
    variance=float((c*base).sum()-norm)
    check(variance>-1e-11,'variance')
    def excess(ids):
        return float(sum(sum(g[i,j] for j in ids)-12*h[i] for i in ids)/36+norm)
    # The expression above uses one self term and all cross terms per row.
    return h,variance,excess


def random_choice(x,y):
    n=len(x)
    mask=b.votes(x)!=((np.array(y)^y[0])[:,None])
    sample=np.random.default_rng(940011+n).integers(120,size=(2,2048,3))
    sample[0]+=1
    sample[1]+=121
    proposals=sample.reshape(-1,3)
    totals=np.sum(mask[:,proposals],axis=2)
    errors=(totals*totals).sum(0)
    i=int(errors.argmin())
    return INDEX[proposals[i]].tolist()*2,dict(tries=4096,errors=int(errors[i]),index=i)


def marginal_plateau(choice,alternatives):
    check(alternatives[choice]<=min(alternatives)+1e-11,'choice')
    return int(int(np.argmin(alternatives))!=choice)



@lru_cache(None)
def rounded():
    # Secondary replay with the specified binary64 summation order for
    # deterministic tie breaking. The main check uses integer counts.
    tab=np.zeros((2,11,11,11))
    for a in range(11):
        for c in range(11):
            for j in range(max(0,a+c-10),min(a,c)+1):
                u=a+c-j
                if not u:
                    continue
                d=1-u/10
                tot=[0.,0.]
                for n in range(12,19):
                    shared=1-(1-a/10)**n-(1-c/10)**n+d**n
                    common=j/u*(1-d**n)
                    different=sum(j/10*d**i*.9**(n-1-i) for i in range(n))
                    for r,z in enumerate((common,different)):
                        tot[r]+=(shared+z)/4
                tab[:,a,c,j]=np.array(tot)/7
    masks=np.arange(1024)
    shape=(SIZE[masks,None],SIZE[None,masks],SIZE[masks[:,None]&masks])
    a=tab[0][shape]
    c=tab[1][shape]
    out=np.block([[a,c],[c,a]])
    check(np.max(abs(out-geometry()[0]))<5e-16,'Gram formula')
    return out


def coordinate(start,g,h):
    v=list(start)
    for j in range(10):
        before=v.copy()
        for i in range(6):
            r=g.diagonal()+2*g[[v[q] for q in range(6) if q!=i]].sum(0)-12*h
            new=int(r.argmin())
            if r[new]<r[v[i]]-1e-12:
                v[i]=new
        if v==before:
            break
    return v,(j+1)*6*D

def validate_search(x,y,c,info,part,h,variance,excess):
    cost=part['bill']
    check(cost['prior']==info,'exact posterior')
    close(cost['marginal'],c.sum(1))
    g,_,_=geometry()
    vote=b.votes(x)
    obs=np.array(y)^y[0]
    static=int(INDEX[np.argmin((vote[:,:121]!=obs[:,None]).sum(0))])
    rnd,bill=random_choice(x,y)
    check(bill==cost['random'],'random')
    ir=cost['projection']
    answers={k:ids(z) for k,z in part['models'].items()}
    check(set(answers)==set(ir['loss']) and ir['static']==121 and ir['greedy']==6*D,'charges')
    check(answers['static']==[static]*6 and answers['base']==[1023]*6 and
          answers['random']==rnd and answers['map']==INDEX[info['best']].tolist()*2,'deterministic')
    fixed=answers['fixed']
    check(fixed==[fixed[0]]*6 and fixed[0] in INDEX[:121],'restriction')
    ties=marginal_plateau(int(np.flatnonzero(INDEX[:121]==fixed[0])[0]),
                         (g.diagonal()-2*h)[INDEX[:121]])
    for key,v in answers.items():
        close(excess(v),ir['loss'][key])
    close(variance,ir['variance'])
    line=g.diagonal().copy()
    for j,i in enumerate(answers['greedy'],1):
        line-=2*h
        ties+=marginal_plateau(i,line)
        line+=2*g[i]
    # Compare each rounded path with the exact-count Gram initialization.
    numeric=rounded()
    p=c.sum(1)@numeric[INDEX]
    check(int(INDEX[:121][np.argmin(numeric.diagonal()[INDEX[:121]]-2*p[INDEX[:121]])])
          ==fixed[0],'rounded fixed')
    prefix=[]
    for j in range(1,7):
        next_=numeric.diagonal()+2*numeric[prefix].sum(0)-2*j*p
        prefix.append(int(next_.argmin()))
    check(prefix==answers['greedy'],'rounded greedy')
    stop=Counter()
    alt=[]
    for key,trajectory in zip(('greedy','map','fixed','random'),ir['rounds'],strict=True):
        v,work=coordinate(answers[key],g,h)
        alt.append(excess(v))
        stored,attempts=coordinate(answers[key],numeric,p)
        check(stored==trajectory['v'] and attempts==trajectory['scored'],'binary64 trace')
        saved=trajectory['v']
        close(excess(saved),trajectory['error'])
        check(trajectory['scored']%12288==0 and 1<=trajectory['scored']//12288<=10,'rounds')
        stop['alternative_terminal']+=int(v!=saved)
        stop['alternative_work']+=int(work!=trajectory['scored'])
        stop['alternative_risk']+=int(abs(excess(v)-excess(saved))>=1e-10)
    best=min(ir['rounds'],key=lambda z:z['error'])
    check(best['v']==answers['project'],'winner')
    stop.update(tied_argmin=ties,traces=4,winner_risk=int(abs(min(alt)-best['error'])>1e-10))
    return stop


def validate_challenge(x,c,info,part,h,variance,excess):
    t=part['bill']
    n=len(x)
    v=ids(part['models']['challenge'])
    close(variance,t['ideal_mse'])
    close(excess(v),t['excess'])
    close(info['mass'],[t['posterior'][q] for q in ('constant','single','choose','revise')])
    check(t['fields']==2*sum(map(len,x)) and t['resets']==t['readings']==n and
          t['actions']==n*2+t['fields']//2 and t['ordered_triples']==(n-1)*2*120**3 and
          t['updates']==n-1 and t['deterministic']==121*(n-1) and t['contracted']==2*120**3 and
          t['marginalizations']==1 and t['seeding']==6*D+42 and t['starts']==8 and
          t['bound_setup']==22*D and 8<=t['sweeps']<=48 and
          t['coordinate_candidates']%(6*D)==0 and 8<=t['coordinate_candidates']//(6*D)<=40 and
          t['pair_direct']+t['pair_pruned']==t['pair_candidates']==15*comb(D+1,2)*t['sweeps'] and
          0<=t['changes']<=15*t['sweeps'],'challenge bill')
    return int(t['converged'])


def study(root,core,buyer):
    tapes=m.archive(root,'tapes',buyer)
    search=m.archive(root,'search',buyer)
    other=m.archive(root,'challenge',buyer)
    results=Counter()
    observations=[]
    for row,run,fit in zip(tapes,search,other,strict=True):
        x,y=m.history(row,buyer)
        w=m.goals(row['g'])
        truth=np.array(m.truth(row['g'],row['k'],w))/6
        z=b.votes(w).astype(float)
        for n in (16,32):
            c,info=b.posterior(core,x[:n],y[:n])
            h,var,excess=risks(c)
            a=run['caps'][str(n)]
            bfit=fit['caps'][str(n)]
            results.update(validate_search(x[:n],y[:n],c,info,a,h,var,excess))
            results.update(converged=validate_challenge(x[:n],c,info,bfit,h,var,excess),fits=1)
            # Diagnostic only. The forecast integrates the finite posterior.
            p=z@c.sum(1)
            expected=float(np.mean((z@c*z).sum(1)-p**2))
            loss=float(np.mean(((1-p if y[0] else p)-truth)**2))
            terms={q:ids(v) for q,v in (a['models']|bfit['models']).items()}
            if row['k'] in m.LAWS[3:]:
                observations.append(dict(g=row['g'],law=row['k'],n=n,tag=info['signature'],
                  surviving=sum(info['positive']),peak=info['peak'],risk=var,conditional=expected,
                  realized=loss,excess={q:excess(terms[q]) for q in ('greedy','project','challenge')}))
    summary={}
    for k in m.LAWS[3:]:
        summary[k]={}
        for n in (16,32):
            rows=[q for q in observations if (q['law'],q['n'])==(k,n)]
            summary[k][n]={a:sum(r[a] for r in rows)/8 for a in ('risk','conditional','realized','peak')}
            summary[k][n]['support']=[min(r['surviving'] for r in rows),max(r['surviving'] for r in rows)]
            summary[k][n]['excess']={a:sum(r['excess'][a] for r in rows)/8 for a in rows[0]['excess']}
    return dict(archives=list(map(m.sha,(tapes,search,other))),checks=results,summary=summary,
                observations=observations)


if __name__=='__main__':
    root=Path(sys.argv[2]) if len(sys.argv)>2 else Path('resolver')
    core=b.library(sys.argv[1])
    print(m.canonical({q:study(root,core,q) for q in (*m.MAIN,'challenge')}).decode())
