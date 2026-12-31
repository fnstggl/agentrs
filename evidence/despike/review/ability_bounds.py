"""Synthetic measurements and exchangeable-pair lower limits."""
from collections import Counter,defaultdict
from fractions import Fraction
from functools import lru_cache
from math import comb,fsum,log2
import json
import time
import resource
import numpy as np
if __package__:
    from . import ability as A
else:
    import ability as A


def inverse_windows(a):
    block=a.reshape(-1,4,32)
    x=np.column_stack((block[:,0,::-1],block[:,1:,0]))
    assert np.array_equal(A.windows(x),a)
    return x


def goals(i):
    r=np.random.default_rng([421960441,i])
    x=r.integers(8,size=(128,63))
    hold=r.random((64,63))<.65
    for j in range(1,63):
        x[64:,j]=np.where(hold[:,j],x[64:,j-1],x[64:,j])
    return A.windows(x)


def synthetic_loops(count=16):
    """New examples, grouped by layout. Same noise across laws and schedules."""
    book=defaultdict(Counter)
    for i in range(400,400+count):
        q=goals(i)
        for mode,g,s,a,y,rev in A.fixture(i):
            if mode not in ('marks','iid'):
                continue
            truth=A.response(q,s)
            if rev:
                truth=7-truth
            x=inverse_windows(a)
            for n in (16,32):
                r=book[f'{mode}/{A.LAW[g]}/{n}']
                t=time.process_time()
                spec,w=A.solve(x[:n].tolist(),y[:4*n].reshape(-1,4).tolist())
                elapsed=time.process_time()-t
                paid=A.response(a[:4*n],spec)
                h=int(np.sum((7-paid)==y[:4*n])>np.sum(paid==y[:4*n]))
                assert w['hits']==np.sum((7-paid if h else paid)==y[:4*n])
                z=A.response(q,spec)
                correct=((7-z if h else z)==truth).reshape(2,-1)
                recovered=A.canonical(s)==spec
                hits=correct.sum(1).tolist()
                assert not (recovered and rev==h) or sum(hits)==4096
                r['cases']+=1
                r['solver_cpu']+=elapsed
                r['peak_fit_cpu']=max(r['peak_fit_cpu'],elapsed)
                r['forecast_success']+=int(sum(hits)>=.90*4096)
                r['iid_hits']+=hits[0]
                r['step_hits']+=hits[1]
                r['proposals']+=w['proposals']
                r['initial_ages']+=int(set(w.get('support',[]))==set(s.ravel()))
                r['final_ages']+=int(set(sum(spec,[]))==set(s.ravel()))
                r['partition']+=int(recovered)
                r['wrong_direction']+=int(rev!=h)
    for r in book.values():
        r['mean_q']=(r['iid_hits']+r['step_hits'])/(4096*count)
    return book


@lru_cache(None)
def block_counts(w,u,v,a,b):
    """Both outputs thresholded at a and b. Condition on one differing address."""
    out=Counter()
    m=w-int(u>=0)
    for low in range(m+1):
        for mid in range(m-low+1):
            high=m-low-mid
            count=comb(m,low)*comb(m-low,mid)*(a+1)**low*(b-a)**mid*(7-b)**high
            first=int(2*(low+int(0<=u<=a))>w)
            second=int(2*(low+mid+int(0<=v<=b))>w)
            out[first,second]+=count
    assert sum(out.values())==8**m
    return out


def joint_count(g,w,exchange,a,b):
    """Count F<=a,G>b under a position replacement or transposition."""
    result=0
    for u in range(8):
        for v in range(8):
            poly={(0,0):1}
            for i in range(g):
                p,q=(u,v)if i==0 else ((v,u)if i==1 and exchange else (-1,-1))
                z=Counter()
                for (j,k),n in poly.items():
                    for (l,h),r in block_counts(w,p,q,a,b).items():
                        z[j+l,k+h]+=n*r
                poly=z
            result+=sum(r for (j,k),r in poly.items()if 2*j>g and 2*k<g)
    return result


def exact_disagreement(g,w,exchange):
    count=0
    for b in range(7):
        count+=joint_count(g,w,exchange,b,b)-joint_count(g,w,exchange,b-1,b)
    return Fraction(2*count,8**(g*w+int(not exchange)))


@lru_cache(None)
def bayes_error(d):
    """Equal priors. Correct, twin and irrelevant channel outcomes have weights 133,1,6."""
    result=0
    for a in range(d//2+1):
        for b in range(a,d-a+1):
            result+=(1 if a==b else 2)*comb(d,a)*comb(d-a,b)*133**a*6**(d-a-b)
    return Fraction(result,2*140**d)


def paired_bounds(count=128):
    """For each generated orbit and fixed schedule average the Bayes errors over noise."""
    detail={}
    errors=defaultdict(list)
    for g,name in A.LAW.items():
        for swap in (False,True):
            f=exact_disagreement(g,15//g,swap)
            detail[name+('/exchange'if swap else '/replacement')]=dict(
                disagreement=str(f),iid_loss=float(f))
    for i in range(700,700+count):
        full=np.random.default_rng([792663541,i]).permutation(32)
        for mode,g,s,a,_,_ in A.fixture(i):
            if mode not in ('iid','marks'):
                continue
            original=A.response(a,s)
            assert np.array_equal(s.ravel(),full[:15])
            for swap in (False,True):
                twin=full.copy()
                k=15//g if swap else 15
                twin[0],twin[k]=twin[k],twin[0]
                z=A.response(a,twin[:15].reshape(g,-1))
                key=A.LAW[g]+('/exchange'if swap else '/replacement')
                for n in (16,32):
                    errors[key,mode,n].append(int(np.sum(original[:4*n]!=z[:4*n])))
    for (key,mode,n),ds in errors.items():
        e=fsum(float(bayes_error(d))for d in ds)/len(ds)
        detail[key][f'{mode}/{n}']=dict(min_d=min(ds),zero=ds.count(0),
                mean_d=sum(ds)/count,mean_pair_error=e,mean_loss_floor=.5*e*detail[key]['iid_loss'])
    return dict(orbits_per_law=count,results=detail)


def exhaustive():
    """All partitions, both laws and signs for an oracle-supplied sorted 15-set."""
    out={}
    for mode,g,s,a,y,rev in A.fixture(122):
        if mode not in ('iid','marks'):
            continue
        ids=np.sort(s.ravel())
        index=np.searchsorted(ids,s)
        both=A.check_partition(a[:,ids],y,index)
        for n,parts in both.items():
            correct=A.response(a[:4*n],s)
            true_hits=int(np.sum((7-correct if rev else correct)==y[:4*n]))
            # With equal law mass the opposite partition count clears both denominators.
            factor={3:A.sizes(5),5:A.sizes(3)}
            numer=[]
            top=[]
            for h,r in zip(A.LAW,parts):
                assert sum(r['counts'])==2*A.sizes(h)
                numer.append(factor[h]*sum(c*133**k for k,c in enumerate(r.pop('counts'))))
                top.append(factor[h]*133**r['hits'])
            winner=max(range(2),key=top.__getitem__)
            total=sum(numer)
            true_mass=factor[g]*133**true_hits
            out[f'{mode}/{A.LAW[g]}/{n}']=dict(true_hits=true_hits,peaks=parts,
                map_law=parts[winner]['law'],map_is_truth=(top[winner]==true_mass and
                        parts[winner]['identified']and rev==parts[winner]['polarity']),
                posterior_wrong_mass=(total-true_mass)/total)
    return out


def audit():
    start=time.process_time()
    data={'identification_error_floor':{f'{A.LAW[g]}/{k}/{n}':float(1-ceiling(g,n,k))
            for g in A.LAW for n in (16,32)for k in (2,8)},
          'combination':{name:dict(A.edge_check(g),entropy=A.best(g,True),marks=A.best(g,False))
                         for g,name in A.LAW.items()},
          'known_support':exhaustive(),'marginal_screen':A.support(128),
          'paired':paired_bounds(),'public_solver':synthetic_loops()}
    return dict(data,cpu=time.process_time()-start,kib=resource.getrusage(0).ru_maxrss)


def clean_group(ask):
    """One exact grouping under clean feedback, using only first measured samples."""
    require_zero=ask([0]*35)[0]
    require_seven=ask([7]*35)[0]
    if {require_zero,require_seven}!={0,7}:
        raise ValueError('requires clean anchors')
    orders=2
    def test(values):
        nonlocal orders
        orders+=1
        w=[values.get(j,0) for j in range(31,-1,-1)]+[0]*3
        y=ask(w)[0]
        return 7-y if require_zero else y
    chosen=[]
    unseen=list(range(32))
    while len(chosen)<6:
        take=unseen[:7]
        v={j:7 for j in chosen+unseen}
        v.update((j,i)for i,j in enumerate(take))
        y=test(v)
        if y==7:
            unseen=unseen[7:]
        else:
            chosen.append(take[y])
            unseen=unseen[y+1:]
    pivot=chosen[0]
    base={j:7 for j in chosen[1:]}
    spare=[i for i in range(32)if i not in chosen]
    partners=[]
    for j,k in zip(spare[::2],spare[1::2],strict=True):
        y=test(base|{j:7,k:6})
        if y==7:
            partners.append(j)
        if y>=6 and test(base|{k:7})==7:
            partners.append(k)
    assert len(partners)in (1,2)
    selected=[pivot]+partners
    for j in chosen[1:]:
        if test({q:7 for q in chosen if q!=j}|{partners[0]:7})==7:
            selected.append(j)
    assert orders<=32
    return ('Wide'if len(partners)==2 else 'Deep'),sorted(selected),orders


def ceiling(g,n,k):
    """Exact finite testing converse conditional on the law and display orientation."""
    population=A.sizes(g)*comb(32,15)
    ticks=(n-2)*4
    table=[]
    for hit in range(ticks+1):
        for err in range(ticks-hit+1):
            erase=ticks-hit-err
            if erase and k==8:
                continue
            count=comb(ticks,hit)*comb(ticks-hit,err)*(k-1)**err*(8-k)**erase
            clean=count*133**hit
            # Under the auxiliary law mix uniformly over the k used inputs.
            null=Fraction(count)*Fraction(132+k,k)**(hit+err)
            table.append((Fraction(clean,null),clean,null))
    left=Fraction(140**ticks,population)
    correct=0
    for likelihood,true,null in sorted(table,reverse=True):
        if null>=left:
            correct+=left*likelihood
            break
        correct+=true
        left-=null
    return correct/140**ticks
