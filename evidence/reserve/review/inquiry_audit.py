"""Verify paid investigation histories using only their public evidence."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from random import Random
import numpy as np
from reserve.review import hall,practice_audit as paid,path_audit as paths
if __package__:
    from . import value_audit as practice
else:
    import value_audit as practice

check,ROOT,CACHE=paid.check,paid.ROOT,paid.CACHE.parent
POLICY=('two','one','blind','shuffle')
OPEN=paid.OPEN+[practice.MANDATORY]


@lru_cache(maxsize=58)
def menu_words(n,blind=False):
    rng=Random(9613320+n)
    result=[]
    for _ in range(1 if blind else 33):
        result.append([1+rng.randrange(24) for _ in range(14)])
        result.append(paid.choose(rng,14,24))
        for k in (7,10):
            pool=paid.choose(rng,k,24)
            result.append([r for r in pool[:14-k] for _ in (0,1)]+pool[14-k:])
    return np.array(result,dtype=np.int64)-1


def decide(buyer,x,y,theta,model):
    n=len(x)
    if n<3:
        return OPEN[n],{}
    params=theta['weights']
    blind=params['blind'][int(n>=10)]
    prior=theta['sha']
    if buyer=='blind':
        index=int(np.argmax(blind))
        return (menu_words(n,True)[index]+1).tolist(),dict(prior=prior,index=index,values=blind,offered=4)
    z=paths.forward(paths.features(x,y),model,2)
    p=1/(1+np.exp(-z))
    choices,features=practice.options(x,y,p,items=menu_words(n))
    values=(features-features.mean(0))@np.asarray(params['beta'])
    scores={k:v.tolist() for k,v in zip(('one','two','shuffle'),values.T)}
    scores['blind']=blind
    actions={k:int(np.argmax(v)) for k,v in scores.items()}
    index=actions[buyer]
    return choices[index],dict(prior=prior,index=index,offered=132,actions=actions,
          menu=paid.digest(choices),features=paid.digest(features.tobytes()),
          forecast=paid.digest(p.tobytes()),scores=scores)


def check_tape(buyer,row,theta,model):
    state,flip=hall.world(row['g'],row['k'])
    check(theta['h']==theta['weights']['h']==row['g']-388700 and
          paid.digest(theta['weights'])==theta['sha'],'policy prior')
    x,y=[],[]
    check(len(row['x'])==len(row['y'])==len(row['log'])==32,'order count')
    for word,answer,step in zip(row['x'],row['y'],row['log'],strict=True):
        proposal,work=decide(buyer,x,y,theta,model)
        check(word==proposal and len(word)==14 and all(type(t) is int and 0<=t<=24
              for t in word),'selected word')
        check(work==step['work'],'menu alternatives')
        check(step['before']==paid.digest([x,y,proposal,work]),'pre-response commitment')
        decoded=list(hall.display(hall.play(word,state),flip))
        check(decoded==answer and all(type(t) is int for t in answer),'paid reply')
        x.append(proposal)
        y.append(decoded)
    check(row['sha']==paid.digest([x,y]),'full chronology')
    check(row['prices']=={str(n):paid.bill(n) for n in (16,32)},'prefix charge')
    paid.telemetry(row['cost'])


def coverage(x):
    pairs=set()
    direct=set()
    early=set()
    repeated=set()
    tokens=set()
    for w in x[2:]:
        seen=Counter()
        tokens.update(w)
        early.update(w[:7])
        pairs.update(combinations(sorted(set(w)),2))
        for role in w:
            seen[role]+=1
            if seen[role]==2:
                repeated.add(role)
                if len(seen)==2 and min(seen.values())>=2:
                    direct.add(tuple(sorted(seen)))
    return Counter(tapes=1,roles=len(tokens),early=len(early),repeated=len(repeated),
                   cooccurring=len(pairs),doubled=len(direct))


def summarize(buyer,records):
    counts={}
    for n in (16,32):
        exposure=Counter()
        changed=Counter()
        for row in records:
            info=coverage(row['x'][:n])
            exposure.update(info)
            if row['k'] in ('Fill','Reserve'):
                changed.update(info)
        counts[n]=dict(every=exposure,structural=changed)
    choices={}
    for a,b in ((3,16),(16,32)):
        tally=Counter()
        action_counts=[0]*8
        for row in records:
            for step in row['log'][a:b]:
                details=step['work']
                index=details['index']
                action_counts[index]+=1
                tally.update(choices=1,offered=details['offered'])
                if buyer!='blind':
                    action=details['actions']
                    for left,right in combinations(POLICY,2):
                        tally[left+'_'+right]+=int(action[left]!=action[right])
        choices[str(a)+'-'+str(b-1)]=dict(tally=tally,index=action_counts)
    return dict(prices=paid.bill(32*len(records)),exposure=counts,within=choices,
                distinct_tapes=len({paid.digest(v['x']) for v in records}),
                locks=paid.digest([v['sha'] for v in records]))


def omissions(policy,records):
    # Post hoc functional distinguishability. This routine supplies no choice inputs.
    output=[]
    for i,row in enumerate(records):
        missing=set(range(1,25)).difference(*row['x'][:16])
        if not missing:
            continue
        check(len(missing)==1 and row['k']=='Reserve','different omission')
        unseen,=missing
        (law,pairs),flip=hall.world(row['g'],row['k'])
        remaining={j:p for j,p in enumerate(pairs,1) if j!=unseen}
        # One fixed spanning tree of the other labeled pairs.
        reached={0}
        tree={}
        while len(reached)<10:
            edge=next(((j,a,b) for j,(a,b) in remaining.items()
                       if (a in reached)!=(b in reached)),None)
            check(edge is not None,'connected residual')
            j,a,b=edge
            tree[j]=(a,b)
            reached.update((a,b))
        candidates=[]
        for edge in paths.PAIRS:
            if edge in remaining.values():
                continue
            jobs=list(pairs)
            jobs[unseen-1]=edge
            candidate=hall.model(law,jobs)
            for w,y in zip(row['x'][:16],row['y'][:16]):
                check(list(hall.display(hall.play(w,candidate),flip))==y,'omission witness')
            source,target=edge
            path={source:[]}
            while target not in path:
                for j,(a,b) in tree.items():
                    if (a in path)!=(b in path):
                        v,u=(a,b) if a in path else (b,a)
                        path[u]=path[v]+[j]
            candidates.append((path[target],candidate))
        longest=0
        for pair in combinations(candidates,2):
            (short,left),(_,right)=sorted(pair,key=lambda v:len(v[0]))
            w=short+[unseen]
            longest=max(longest,len(w))
            w+=[0]*(14-len(w))
            check(hall.play(w,left)!=hall.play(w,right),'distinct cycle responses')
        output.append(dict(policy=policy,h=i//5,case=row['k'],role=unseen,choices=len(candidates),
                           comparisons=len(candidates)*(len(candidates)-1)//2,longest=longest))
    return output


def audit(frozen=CACHE/'frozen'):
    states=paths.load(frozen)
    fits=paid.read(ROOT/'prices-learned.json.gz')
    check(len(fits)==8,'coefficients')
    tapes={b:paths.records('tapes-'+b) for b in POLICY}
    summaries={}
    for buyer,records in tapes.items():
        for index,row in enumerate(records):
            h=index//5
            model=None if buyer=='blind' else states[h,'real',12][0]
            check_tape(buyer,row,fits[h],model)
        for pos in range(0,40,5):
            same=records[pos:pos+5]
            check(same[0]['x']==same[1]['x'] and
                  all((a^b)==1 for l,r in zip(same[0]['y'],same[1]['y'])
                      for a,b in zip(l,r)),'display-invariant policy')
            if buyer=='blind':
                check(all(r['x']==same[0]['x'] for r in same),'blind depends on answers')
        summaries[buyer]=summarize(buyer,records)
    conflicts={}
    for left,right in combinations(POLICY,2):
        hist=Counter()
        for a,b in zip(tapes[left],tapes[right],strict=True):
            first=next((n+1 for n,(v,w) in enumerate(zip(a['x'],b['x'])) if v!=w),None)
            hist.update(equal_to_16=int(first is None or first>16),equal_to_32=int(first is None),
                        different_at_4=int(first==4),cases=1)
        conflicts[left+'_'+right]=hist
    return dict(policies=summaries,prices=paid.bill(160*32),observed_divergences=conflicts,
                missing=[row for b in POLICY for row in omissions(b,tapes[b])])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--frozen',type=Path,default=CACHE/'frozen')
    print(paid.canonical(audit(cli.parse_args().frozen)).decode())
