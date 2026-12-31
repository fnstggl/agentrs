"""Enumerate local feasible refits and construct an affordable separating order."""
from collections import Counter
from itertools import combinations
import argparse
import math
import numpy as np
from pathlib import Path
if __package__:
    from . import read_math as m,read_orders as o
else:
    import read_math as m,read_orders as o
check=m.check


def variants(p):
    # Preserve positions except for one pair, or two changed positions
    # whose combined multiset of allowed symbols is fixed.
    rows=[p]
    for i in range(8):
        for v in range(45):
            if p[i]!=v:
                rows.append(p[:i]+[v]+p[i+1:])
    check(len(rows)==353,'one replacement')
    families={}
    for k,pair in enumerate(m.PAIRS):
        for j,second in enumerate(m.PAIRS):
            families.setdefault(tuple(sorted(pair+second)),[]).append((k,j))
    for i,j in combinations(range(8),2):
        key=tuple(sorted(m.PAIRS[p[i]]+m.PAIRS[p[j]]))
        for a,b in families[key]:
            if a!=p[i]:
                q=p.copy()
                q[i],q[j]=a,b
                rows.append(q)
    check(len(set(map(tuple,rows)))==len(rows),'unique proposals')
    return np.array(rows)


def error_probability(dist):
    """Bayes error choosing two equal-weight hypotheses for one independent read."""
    if any(t>2 for t in dist):
        return 0.
    d=sum(t==1 for t in dist)
    b=sum(t==2 for t in dist)
    return sum(math.comb(d,j)*min(2**j,2**(d-j)) for j in range(d+1))/(2*4**(d+b))


def test_order(first,sign,other,h):
    if first==other:
        check(sign!=h,'distinct laws')
        word=[m.PAIRS[first[1][0]][0]]*12
    else:
        word=m.separator(first,other)
    aa=(m.simulate(first,[word])[0]*sign).tolist()
    bb=(m.simulate(other,[word])[0]*h).tolist()
    dist=[abs(u-v) for u,v in zip(aa,bb)]
    check(len(word)==12 and max(dist)>0,'separation')
    return [word,aa,bb,error_probability(dist)]


def summarize(x,y,truth,h,goal):
    fees,p=truth
    variants0=variants(p)
    available=np.array([*variants0,*variants0])
    mode=np.repeat([0,1],len(variants0))
    ref=mode[:,None].repeat(8,1)
    clean=m.batch(ref,available,x)
    target=clean[fees[0]*len(variants0)]*h
    check(np.max(np.abs(y-target))<=1,'true support')
    actual=m.simulate(truth,goal)*h
    answers={}
    for n in (16,32):
        legal=[]
        table=Counter()
        raw=clean[:,:n]
        y0=y[:n]
        correct=int(np.count_nonzero(y0==target[:n]))
        for sign in (1,-1):
            diff=np.abs(sign*raw-y0)
            for k in np.flatnonzero((diff<=1).all((1,2))):
                rel=k%len(variants0)
                alters=int(np.count_nonzero(variants0[rel]!=p))
                if (alters,mode[k],sign)==(0,fees[0],h):
                    continue
                cat=('same' if mode[k]==fees[0] else 'other')+str(alters)
                shift=int(np.count_nonzero(sign*raw[k]!=target[:n]))
                relative=int(np.count_nonzero(diff[k]==0))-correct
                delta=np.flatnonzero(variants0[rel]!=p)
                mod=[[int(v),int(variants0[rel,v])] for v in delta]
                legal.append([cat,sign,mod,shift,relative,int(k)])
                table.update({cat:1,cat+'_clean':int(shift==0),cat+'_ge':int(relative>=0)})
                if sign==h and mode[k]==fees[0] and alters==1:
                    check(np.abs(raw[k]-target[:n]*h).max()<=1,'single Lipschitz')
        # Order by the likelihood of the paid replies only. Keep every alternative.
        legal.sort(key=lambda z:(-z[4],z[2],z[0],z[1]))
        examples={}
        if legal:
            for chunk in range(0,len(legal),32):
                batch=legal[chunk:chunk+32]
                which=np.array([a[5] for a in batch])
                flags=m.batch(ref[which],available[which],goal)*np.array(
                    [a[1] for a in batch])[:,None,None]
                for cand,f in zip(batch,flags,strict=True):
                    cat,sign,mod,shift,relative,k=cand
                    alt=[ref[k].tolist(),available[k].tolist()]
                    proof=test_order(truth,h,alt,sign)
                    if cat=='same1' and h==sign:
                        check(proof[3]<=error_probability([1]*5),'probe')
                    examples.setdefault(cat,[mod,*proof])
                    cand.extend([proof[0],proof[-1]])
                    disagreement=int(np.count_nonzero(f!=actual))
                    table.update({cat+'_future':int(disagreement>0)})
                    cand[5]=disagreement
                    if cat=='same1' and h==sign:
                        check(np.max(np.abs(actual-f))<=1,'future Lipschitz')
        mass=math.fsum(2.**z[4] for z in legal)
        answers[str(n)]=dict(proposals=2*len(available)-1,legal=legal,summary=table,
                             first=examples,true_posterior_upper=1/(1+mass))
    return answers


def run(root,buyers):
    report={}
    for buyer in buyers:
        stats={str(n):Counter() for n in (16,32)}
        cases={}
        for t in m.read(root,'buy-'+buyer):
            truth,h=o.verify(t)
            if not truth[1]:
                continue
            x=np.asarray(t['x'])
            y=np.asarray(t['y'])
            row=summarize(x,y,truth,h,m.goals(t['g']))
            cases[f"{t['g']}/{t['k']}"]=row
            for k,v in row.items():
                stats[k].update(v['summary'])
                stats[k].update(attempts=v['proposals'],ambiguous=int(bool(v['legal'])),
                     one=int(v['summary']['same1']>0),clean_one=int(v['summary']['same1_clean']>0),
                     clean_two=int(v['summary']['same2_clean']>0),
                     stronger=int(any(q[4]>0 for q in v['legal'])))
        report[buyer]=dict(stats=stats,cases=cases)
    return dict(fields='category sign changed_indices paid_disagreements log2_likelihood_ratio goal_disagreements proof_word equal_weight_probe_error'.split(),
               buyers=report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--buyers',nargs='+',default=m.BUYERS)
    args=p.parse_args()
    print(m.pack(run(args.root,args.buyers)).decode())
