"""Finite certificates on invented switch settings, without a host or case data."""
from collections import Counter
from itertools import combinations,product
from math import sqrt,erf,comb,ceil
import json
import numpy as np

SILENT=2
ALPHABET=(0,1,SILENT)


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def events(word,confirmed):
    bit,n,previous=0,0,SILENT
    for x in word:
        if x!=SILENT and x!=bit and (not confirmed or previous==x):
            n+=1
            bit=x
        previous=x
    return n


def difference(w,confirm):
    f=lambda z:events(z,confirm)
    return f(w)-f(w[1:])-f(w[:-1])+f(w[1:-1])


def identities():
    c=Counter()
    for a,b,d,e in product(ALPHABET,repeat=4):
        oa=a==1
        check(difference((a,b),False)==oa*((b==0)-(b==1)),'Immediate pair')
        check(difference((a,b,d),False)==oa*(b==2)*((d==0)-(d==1)),'Immediate triple')
        check(events((a,b),True)==(a==b==1),'Confirm pair')
        check(difference((a,b,d,e),True)==((a,b,d,e)==(1,1,0,0)),'Confirm mixed')
        check(events((a,b,d,a),True)==(sum(x==1 for x in (a,b,d))>=2),'majority')
        check(events((a,a,b,b,d,d,e,e),True)==events((a,b,d,e),False),'doubling')
        c['mixed']+=1
    for a,b in product(ALPHABET,repeat=2):
        for wait,length in [(False,8),(True,4)]:
            w=((a,)*(1+wait)+(b,)*(1+wait))*(length//2)
            cost=int(a==1 or b==1)+(length-1)*(a==1 and b==0)+(length-2)*(b==1 and a==0)
            check(events(w,wait)==cost,'alternating cost')
            c['alternating']+=1
    return c


def candidates():
    for poles in combinations(range(1,8),3):
        m=np.array([[k>>j&1 for k in poles] for j in range(3)])
        if not round(np.linalg.det(m)):
            continue
        inv=np.rint(2*np.linalg.inv(m)).astype(int)
        check(np.array_equal(inv@m,2*np.eye(3,dtype=int)),'exact inverse')
        holes=np.where(m==0)
        for filling in product((0,SILENT),repeat=len(holes[0])):
            labels=m.copy()
            labels[holes]=filling
            yield poles,inv,labels


def response(state,w,confirm):
    poles,inv,labels=state
    counts=np.array([events((col[j] for j in w),confirm) for col in labels.T])
    return tuple(int(k) for k in counts@inv)


def bucket(rows,w,confirm):
    groups={}
    for row in rows:
        groups.setdefault(response(row,w,confirm),[]).append(row)
    return groups


def anchors():
    rows=list(candidates())
    first=bucket(rows,(0,1,2,1,2,1,0,1),False)
    options=[(0,1),(0,2),(1,0),(1,2),(0,1,0,2),(1,2,0)]
    def resolved(sub):
        return len(set(row[0] for row in sub))==1
    follow=Counter()
    for group in first.values():
        if resolved(group):
            continue
        hits=[w for w in options if all(resolved(h) for h in bucket(group,w,False).values())]
        check(hits,'two immediate probes')
        follow[str(hits[0])]+=1
    counts={}
    for row in rows:
        sig=tuple(response(row,w,True) for w in ((0,1,2,0),(0,1),(0,2)))
        check(counts.setdefault(sig,row[0])==row[0],'Confirm triple')
        if not any(sig[0]):
            check(row[0]==(1,2,4),'disjoint anchors')
    return dict(anchor_classes=len(set(row[0] for row in rows)),fills=len(rows),
                first_signatures=len(first),followups=follow,confirm_signatures=len(counts))


def ranks():
    v=[sum(comb(10-i,j) for j in range(2,9-i)) if i>=2 else 0 for i in range(11)]
    size=sum(comb(10,i)*v[i] for i in range(11))
    total=comb(size,3)
    same=sum(comb(10,i)*(comb(n,2)*(size-n)+comb(n,3)) for i,n in enumerate(v))
    dependence=sum(comb(10,i)*comb(10-i,j)*v[i]*v[j]*v[i+j]
                   for i in range(11) for j in range(11-i))//2
    check(size==40950,'switch space')
    return dict(settings=size,triples=total,repeated_on=same,disjoint_union=dependence,
                generic_rank_three=(total-same-dependence)/total,
                exact_transfer_bits=(total*2-1).bit_length())


def design_limit():
    # Enumerate representative signatures modulo relabeling the job classes.
    jobs=set(range(10))
    settings=[]
    for x,y in combinations(range(10),2):
        for on in combinations(sorted(jobs-{x,y}),2):
            for off in combinations(sorted(jobs-{x,y}-set(on)),4):
                base=[1 if i in on else 0 if i in off else SILENT for i in range(10)]
                flips=[]
                for mask in range(4):
                    q=base.copy()
                    for j,label in enumerate((x,y)):
                        if mask>>j&1:
                            q[label]=0
                    flips.append(q)
                settings.append(flips)
    labels=np.ascontiguousarray(np.array(settings,dtype='i1').transpose(2,1,0))
    n=len(settings)
    counts=Counter()
    best={}
    def visit(w,s,prev,totals):
        k=len(w)
        counts[k]+=1
        distinct=int(np.count_nonzero(totals[0]+totals[3]!=totals[1]+totals[2]))
        if k not in best or best[k][0]<distinct:
            best[k]=distinct,w
        if k<8:
            for j in range(max(w,default=-1)+2):
                d=labels[j]
                move=(d!=SILENT)&(d==prev)&(d!=s)
                visit(w+(j,),np.where(move,d,s),d,totals+move)
    zeros=np.zeros((4,n),np.int8)
    visit((),zeros,SILENT,zeros)
    top=max(best.values())[0]
    check(top==585 and n==18900 and sum(counts.values())==5296,'coverage')
    distance=.005*3*sqrt(30)/.5
    return dict(pairs=n,patterns=counts,maxima=best,needed=2+ceil(n/top),
                uncovered={cap:n-(cap-2)*top for cap in (16,32)},
                near_tie_upper=(1+erf(distance/sqrt(2)))/2)


def rule(on,off):
    q=[int(j in on) if j in on or j in off else SILENT for j in range(10)]
    check(min(q.count(z) for z in ALPHABET)>=2 and set(on).isdisjoint(off),'legal')
    return q


def trace(settings,w,wait):
    return [events([q[i] for i in w],wait) for q in settings]


def examples():
    a=rule([0,2],[1,3])
    b=rule([1,3],[0,2])
    c=rule([4,5],[6,7])
    collisions=[]
    for wait,u,v,t in [(False,[0,1],[1,0],0),(True,[0,8],[8,0],0)]:
        before=[trace([a,b,c],w,wait) for w in (u,v)]
        after=[trace([a,b,c],w+[t],wait) for w in (u,v)]
        check(sorted(u)==sorted(v) and sum(before[0])==sum(before[1]) and
              sum(after[0])!=sum(after[1]),'state collision')
        collisions.append(dict(wait=wait,words=[u,v],append=t,before=before,after=after))
    # Four equally likely legal cases. A known, exact price is used in this control.
    other=[rule([4,5],[6,7]),rule([6,7],[4,5])]
    tests=[]
    for u,v in product((0,1),repeat=2):
        first=rule([3,4]+[i for i,k in ((1,u),(2,v)) if k],
                   [5,6]+[i for i,k in ((1,u),(2,v)) if not k])
        recipes=[first,*other]
        calls=[[],[0,0],[1,1],[2,2],[1,1,2,2,1,1,3,3],
               [1,1,2,2,1,1,2,2,1,1,3,3],[0]*12]
        costs=[10+4*sum(trace(recipes,w,True)) for w in calls]
        check(costs==[10+4*z for z in (0,0,u,v,1+2*(u^v),1+4*(u^v),0)],'joint')
        check(costs==[10+4*sum(trace(recipes,w,False)) for w in calls],'paired')
        tests.append(costs)
    common=rule([8,9],[0,1])
    switches=[rule([0,1],[2,3,4,5]+[6+j for j in range(2) if z>>j&1]) for z in range(4)]
    targets=[[switches[h],switches[t],common] for h,t in ((0,3),(1,2))]
    for length in range(4):
        for w in product(range(10),repeat=length):
            check(len({sum(trace(spec,w,True)) for spec in targets})==1,'short')
    details=[]
    for wait,w in ((False,[0,6,7]),(True,[0,0,6,7]),(True,[0,0,6,7]*3)):
        details.append([w,[sum(trace(spec,w,wait)) for spec in targets]])
    check([p-q for w,(p,q) in details]==[-1,1,5],'separation')
    return dict(collisions=collisions,paired_costs=tests,paired_words=calls,aliases=details)


def audit():
    return dict(identities=identities(),anchors=anchors(),ranks=ranks(),limits=design_limit(),
                examples=examples())


if __name__=='__main__':
    print(json.dumps(audit(),sort_keys=True,indent=2))
