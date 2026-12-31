"""Independent triangular second-moment basis and conditional variance offers."""
from functools import lru_cache
from math import sqrt
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import check_traces as t
else:
    import check_traces as t

check=t.check
DYNAMIC=t.LAWS[3:]
MU2=sum(x*x for x in range(8,33))/(25*1024)
MU4=sum(x**4 for x in range(8,33))/(25*1024**2)
SCALE2=301/300
CROSS={(i,j):16+h for h,(i,j) in enumerate((i,j) for i in range(16) for j in range(i+1,16))}


@lru_cache(50000)
def moments(word,law):
    check(t.valid(list(word)) and law in DYNAMIC,'features')
    # The first 16 terms are square coefficients. Each unordered
    # product has one coefficient, already including the factor of two.
    q=np.zeros(136)
    last=[None,None]
    for z in word:
        track,i,sign=z>>5,z&15,1-2*((z>>4)&1)
        q[i]+=1
        ref=last[track if law=='Follow' else 1-track]
        if ref is not None:
            j,s=ref
            q[j]+=1
            q[i if i==j else CROSS[min(i,j),max(i,j)]]-=2*s*sign
        last[track]=(i,sign)
    return q


def features(words,law):
    q=np.array([moments(tuple(z),law) for z in words])
    tr=q[:,:16].sum(1)
    f=np.column_stack([np.full(len(q),sqrt(100/3)),tr*MU2*sqrt(1/300),
                     q[:,:16]*sqrt(SCALE2*(MU4-MU2**2)),q[:,16:]*sqrt(SCALE2)*MU2])
    return 40+MU2*tr,f


@lru_cache(None)
def proxy():
    r=np.random.default_rng(170623)
    return [r.integers(64,size=int(r.integers(12,17))).tolist() for _ in range(96)]


@lru_cache(None)
def proposals(n):
    r=np.random.default_rng(172183+n)
    words=r.integers(64,size=(96,10)).tolist()
    for j in range(16):
        words.extend(([j,j^16]*5,[j]+[j^48]*9))
    for _ in range(48):
        a,b=map(int,r.choice(16,size=2,replace=False))
        b+=16*int(r.integers(2))
        words.extend(([a,b]*5,[a,b+32]*5,[a,a+32,b,b+32]*2+[a,a+32]))
    return words


@lru_cache(None)
def offers(n,law):
    mu,f=features(proposals(n),law)
    goals=features(proxy(),law)[1]
    return mu,f,f@goals.T,goals


def conditional(x,y,law):
    n=len(x)
    mu,f=features(x,law)
    base,input_features,cross,terms=offers(n,law)
    # Whiten all covariances in the observation space by Cholesky.
    gram=f@f.T+(.35**2)*np.eye(n)
    root=np.linalg.cholesky(gram)
    sign=1 if y[0]>0 else -1
    innovation=np.linalg.solve(root,sign*np.asarray(y)-mu)
    weight=.5*float(innovation@innovation)+np.log(np.diag(root)).sum()
    whitened=np.linalg.solve(root,f)
    influence=input_features@whitened.T
    conditional_cross=cross-influence@(whitened@terms.T)
    var=((input_features**2).sum(1)-(influence**2).sum(1)).clip(0)
    score=(conditional_cross**2).mean(1)/(var+.35**2)
    return weight,score,sign*(base+influence@innovation),var


def decision(x,y,r):
    n=len(y)
    menu=proposals(n)
    check(n==r['n'] and r['count']==len(menu) and t.sha(menu)==r['menu'],'offers')
    loss,scores,pred,var=map(np.array,zip(*(conditional(x,y,k) for k in DYNAMIC)))
    z=np.exp(-np.minimum(100,loss-loss.min()))
    prob=.01+.98*z/z.sum()
    utility=prob@scores
    errors=[max(abs(loss-r['scores'])),max(abs(prob-r['prob'])),0.,0.,0.]
    chosen=[]
    ties=0
    mismatches=0
    for tag in ('chosen','second'):
        actual=r[tag]
        j=actual['index']
        check(type(j) is int and j not in chosen and 0<=j<len(menu) and
              menu[j]==actual['word'],'candidate')
        ranked=utility.copy()
        ranked[chosen]=-np.inf
        peak=ranked.max()
        ties+=int(np.count_nonzero(peak-ranked<=1e-10)>1)
        mismatches+=int(ranked.argmax()!=j)
        check(peak-ranked[j]<=1e-10,'rank discrepancy')
        chosen.append(j)
        errors[2]=max(errors[2],max(abs(pred[:,j]-actual['predicted'])))
        errors[3]=max(errors[3],max(abs(var[:,j]-actual['variance'])))
        errors[4]=max(errors[4],abs(float(utility[j])-actual['utility']))
    check(max(errors)<1e-7,'posterior')
    return errors,ties,mismatches


def review(folder):
    rows=t.archive(folder,'tapes','variance')
    worst=np.zeros(5)
    all_ties=0
    changed=0
    for r in rows:
        x,y=t.evidence(r,'variance')
        d=r['data']
        check(d['work']==dict(questions=32,inversions=56,proposals=28*272,reference_words=96),
              'work')
        check(len(d['events'])==32 and x[:4]==t.schedule('coverage')[:4] and
              all(e==dict(opening=True) for e in d['events'][:4]),'openings')
        for j in range(4,32):
            event=d['events'][j]
            diff,tied,alt=decision(x[:j],y[:j],event)
            check(x[j]==event['chosen']['word'],'action')
            worst=np.maximum(worst,diff)
            all_ties+=tied
            changed+=alt
    return dict(source=t.sha(rows),proxy=t.sha(proxy()),cases=len(rows),ranked=28*len(rows),
                proposals=28*len(rows)*272,near_ties=all_ties,order_changes=changed,
                errors=dict(zip(('loss','probability','prediction','variance','utility'),worst.tolist())))


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('pulses')
    print(t.canonical(review(folder)).decode())
