"""Active decisions rederived from publicly observable intersections of subsets."""
from collections import Counter
from itertools import combinations
from math import factorial,prod
if __package__:
    from . import read_math as m
else:
    import read_math as m

check=m.check
U=frozenset(range(7))
PAIR=[frozenset(p) for p in combinations(U,2)]
FAR=[frozenset(q) for q in combinations(U,4)]+[U-{j} for j in sorted(U)]
TRI=[(0,1,2),(0,3,4),(1,3,5)]
CODE=[tuple(int(i in t) for t in TRI) for i in range(7)]
ALL=frozenset(FAR)
EMPTY=frozenset()
GATES=[frozenset(a for a in FAR if p<=a and len(a)==4) for p in PAIR]


def key(*args):
    return frozenset(args)


def spokes(a,items):
    return [u for b in items for u in (a,b)]


def compressed(v,h):
    return sum(1<<(i-int(i>h)) for i in v if i!=h)


def split(row):
    return min(range(21),key=lambda j:abs(len(row-GATES[j])-len(row&GATES[j])))


def schedule(states,labels,short,memo):
    queues=[[] for _ in PAIR]
    for t,row in states.items():
        next_test=split(row)
        memo[row]=next_test
        if row-GATES[next_test] and row&GATES[next_test]:
            queues[next_test].append(t)
    group=[]
    word=[]
    last=None
    for i in sorted(range(21),key=lambda i:len(queues[i])):
        center=PAIR[i]
        for t in queues[i]:
            back=[]
            if last and last!=center:
                back.append(labels[last])
                if center&last:
                    bridge=next(q for q in PAIR if q<=U-last-center)
                    back.append(labels[bridge])
            if len(word)+len(back)+2>32 or (short and len(group)==10):
                yield word,group
                word=[]
                group=[]
                back=[]
                short=False
            word+=back+[labels[center],t]
            group.append((len(word)-1,t,i))
            last=center
    if word:
        yield word,group


def match(states):
    order={key:[p for p in FAR if p in domain] for key,domain in states.items()}
    holder={}
    count=0
    def aug(a,reached):
        nonlocal count
        for p in order[a]:
            count+=1
            if p not in reached:
                reached.add(p)
                if p not in holder or aug(holder[p],reached):
                    holder[p]=a
                    return True
        return False
    for a in sorted(order,key=lambda x:len(order[x])):
        check(aug(a,set()),'no matching')
    return holder,count


def assignment(landmarks,states,h,mode):
    placed,work=match(states)
    values={v:compressed(u,h) for u,v in (landmarks|placed).items()}
    check(sorted(values.values())==m.KEYS,'bijection')
    return [mode,[values[i] for i in m.KEYS]],work


def count_equal_sets(states):
    groups=Counter(states.values())
    check(sum(map(len,groups))==42 and all(len(k)==v for k,v in groups.items()) and
          set.union(*(set(q) for q in groups))==set(FAR),'partition')
    return sorted(groups.values()),prod(factorial(i) for i in groups.values())


def possible(x,y,h,mode,known,states,hidden):
    # Every token can choose any remaining member of its class independently
    # except immediate repetitions, which must keep the same value. This
    # over-approximates the set of legal bijections.
    domains={v:[compressed(k,hidden)] for k,v in known.items()}
    domains.update({v:[compressed(k,hidden) for k in qs] for v,qs in states.items()})
    visits=0
    for row,actual in zip(x,y,strict=True):
        options={(a,a) for a in domains[row[0]]}
        check(actual[0]==h,'orientation')
        for j,q in enumerate(row[1:],1):
            out=set()
            for a,b in options:
                for c in ([b] if q==row[j-1] else domains[q]):
                    close=(a^c).bit_count()<=2
                    check(close==(actual[j]^h),'assignment-dependent bit')
                    choice=a if mode==2 else (a&b)|(a&c)|(b&c)
                    out.add((choice if close else c,c))
                    visits+=1
            options=out
    return visits


def packet(n,x,y,labels,states,mode,h,parity,hidden,level):
    def binary(a):
        return sum(1<<j for j in a)
    return dict(n=n,seal=m.sig([x[:n],y[:n]]),known=[[binary(v),t] for v,t in labels.items()],
                states=[[k,sum(1<<FAR.index(v) for v in s)] for k,s in states.items()],
                depth=level,mode=mode,sign=h,parity=parity[:],hidden=hidden)


def replay(t,detail=None):
    x,y=t['x'],t['y']
    h=y[0][0]
    n=tests=0
    trace={}
    memo={}
    orders=[]
    if detail is None:
        detail={}
    detail.update(cache=[],states={},counts={})
    def step(w,name,pairs=0):
        nonlocal n,tests
        script=w+[w[-1]]*(32-len(w))
        check(len(script)==32 and script==x[n] and t['events'][n]==dict(
                before=m.sig([x[:n],y[:n],script]),role=name,comparisons=pairs),('action',name,n))
        n+=1
        tests+=pairs
        detail['counts'][n]=tests
        return [v^h for v in y[n-1]]
    def costs():
        return dict(orders=n,moves=34*n,readings=32*n,star_tests=tests)
    def checkpoint():
        snapshot=costs()
        if mode<2:
            trace[n]=([mode,[]],dict(complete=True,work=snapshot))
        else:
            model,count=assignment(labels,states,hidden,mode)
            snapshot['matching_steps']=count
            groups,total=count_equal_sets(states)
            visits=possible(x[:n],y[:n],h,mode,labels,states,hidden)
            orders.append([n,total,groups,len(memo),visits])
            trace[n]=(model,dict(complete=total==1,work=snapshot,omitted=hidden,
                    disclosure=list(parity),choices=list(map(len,states.values()))))
    for v in m.OPEN:
        step(v,'calibration')
    center={}
    for a in range(1,64,16):
        keys=list(range(a,min(64,a+16)))
        z=step(spokes(0,keys),'neighbors',len(keys))
        center.update(zip(keys,z[1::2]))
    near=[k for k,v in center.items() if v]
    outer=[k for k,v in center.items() if not v]
    if not near:
        mode=1-(y[0][1]^h)
        while n<32:
            step([(13*n+7*j)%64 for j in range(32)],'control')
            if n in (16,24,32):
                checkpoint()
    else:
        check(len(near)==21 and len(outer)==42,'center')
        a=near[0]
        p=dict(zip(near[1:17],step(spokes(a,near[1:17]),'first-star',16)[1::2]))
        b=next(k for k in p if p[k]==0)
        other=[i for i in near if i not in (a,b)]
        q=dict(zip(other[:16],step(spokes(b,other[:16]),'disjoint-star',16)[1::2]))
        z=step(spokes(a,near[17:])+[a]+spokes(b,other[16:])+[b,0,0,a],'star-and-law',7)
        p.update(zip(near[17:],z[1:9:2]))
        q.update(zip(other[16:],z[10:16:2]))
        mode=2+z[18]
        hidden=6
        cross=[k for k in other if p[k]+q[k]==2]
        links=[k for k in other if p[k]+q[k]==1]
        d,e,f=[k for k in other if p[k]+q[k]==0]
        u=cross[0]
        g=dict(zip(links+cross[1:],step(spokes(u,links+cross[1:]),'cross',15)[1::2]))
        diag,=[k for k in cross[1:] if not g[k]]
        twins=[k for k in cross[1:] if g[k]]
        r=dict(zip(links,step(spokes(d,links),'outside-one',12)[1::2]))
        test=next(k for k in links if p[k] and g[k])
        z=step(spokes(e,links)+[e,b,test,twins[0]],'outside-two',13)
        s=dict(zip(links,z[1:24:2]))
        labels={EMPTY:0,key(0,1):a,key(2,3):b,key(0,2):u,key(4,5):d,key(4,6):e,key(5,6):f,
                key(1,3):diag,key(0,3):twins[1-z[27]],key(1,2):twins[z[27]]}
        for k in links:
            side=(key(0,1) if p[k] else key(2,3)) & (key(0,2) if g[k] else key(1,3))
            extra=key(4,5,6)&(key(4,5) if r[k] else key(6))&(key(4,6) if s[k] else key(5))
            check(len(side)==len(extra)==1,'intersection')
            labels[side|extra]=k
        check(len(labels)==22,'landmarks')
        states=dict.fromkeys(outer,ALL)
        parity=[]
        for j in range(7):
            detail['cache'].append(list(states.values()))
            if j in (1,4):
                detail['states'][n]=packet(n,x,y,labels,states,mode,h,parity,hidden,j)
            for word,probes in schedule(states,labels,j==1,memo):
                locations=[]
                for v in (TRI[:2] if n==14 else TRI[2:] if n==15 else ()):
                    word+=[0,0]+[labels[key(i,k)] for i,k in combinations(v,2)]
                    locations.append(len(word)-1)
                answer=step(word,'containment-'+str(j+1),len(probes))
                for pos,tok,idx in probes:
                    states[tok]&=GATES[idx] if answer[pos] else ALL-GATES[idx]
                    check(states[tok],'outer placements')
                parity.extend(answer[j] for j in locations)
                if mode==3 and len(parity)==3:
                    hidden=CODE.index(tuple(parity))
                if n in (16,24):
                    checkpoint()
        check(n==30,'budget')
        remaining=[i for i,q in states.items() if len(q)>1]
        def find(v):
            return next(i for i in outer if states[i]=={U-set(v)})
        i,j,k=map(find,TRI)
        check(len(remaining)==7,'last seven')
        a=step(spokes(i,remaining)+[i]+spokes(j,remaining),'six-one',14)
        b=step(spokes(k,remaining),'six-two',7)
        for tkey,code in zip(remaining,zip(a[1:15:2],a[16:30:2],b[1:15:2]),strict=True):
            element=U-{CODE.index(code)}
            check(element in states[tkey],'six-label signature')
            states[tkey]=frozenset([element])
        checkpoint()
    check(t['work']==costs() and len(t['events'])==32,'active tariffs')
    return trace,orders
