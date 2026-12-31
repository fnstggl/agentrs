"""Independent measurement replay for the rounded hierarchy development panel."""
import gzip
import hashlib
from collections import Counter
from functools import lru_cache
from itertools import combinations, chain
import json
from math import isfinite, prod
from pathlib import Path
from random import Random

import numpy as np


FIRST=412900
LAWS=('Flat','Flip','Tap','Drop','Carry')
BUYERS=('stars','rival','uniform','fixed')
INDEX=[(g,k) for g in range(FIRST,FIRST+8) for k in LAWS]
WIRES=list(range(27))
OPEN=[[[0]*27 for i in range(4)],[[v]*27 for v in range(1,5)]]
CODES=list(range(1,14))+list(range(18,31))
BITS=[[0]+[5 if c&(1<<j) else 3 for c in CODES] for j in range(5)]
DETECT=[[2]+[3]*26,[4]+[3]*26]


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def raw(v):
    return json.dumps(v,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def sha(v):
    return hashlib.sha256(v).hexdigest()


def sig(v):
    return sha(raw(v))


def get(root,name,locks):
    b=(Path(root)/(name+'.json.gz')).read_bytes()
    locks[name]=sha(b)
    rows=json.loads(gzip.decompress(b))
    check([(r['g'],r['k']) for r in rows]==INDEX,name+' cases')
    return rows


def charge(n):
    return dict(actions=38*n,settings=108*n,submitted=36*n,replies=4*n,resets=n,requests=n)


def legal(cost,limit=5):
    check(all(isfinite(cost[k]) and cost[k]>=0 for k in ('cpu','wall','kib')),'cost')
    return cost['cpu']<=limit and 0<cost['kib']<=524288


def truth(g,k):
    r=Random(g)
    w=WIRES.copy()
    r.shuffle(w)
    tap=r.randrange(1,27)
    flip=r.getrandbits(1)
    if k in ('Flat','Flip'):
        return dict(kind='flat'),int(k=='Flip')
    return (dict(kind='tap',tap=tap) if k=='Tap' else dict(kind=k.lower(),order=w)),flip


def forecast(spec,x,flip=0):
    """Simultaneous stage recurrence, one independent state per depth and recording."""
    u=np.array(x,dtype=np.int32)
    if spec['kind'] in ('flat','tap'):
        out=(u.sum(2)-u[:,:,0]+u[:,:,spec.get('tap',0)])//27
    else:
        v=u[:,:,spec['order']]
        for size in (9,3,1):
            # Explicit euclidean division and carried state, no cumulative inverse.
            s=v.reshape(*v.shape[:2],size,3).sum(3)
            v=np.empty_like(s)
            carry=0
            for j in range(s.shape[1]):
                v[:,j],res=np.divmod(s[:,j]+carry,3)
                if spec['kind']=='carry':
                    carry=res
        out=v[:,:,0]
    return (7-out if flip else out).astype(np.uint8)


def frame(r):
    return [r.randrange(8) for _ in WIRES]


def fresh(g):
    r=Random(g+200000)
    words=[]
    for i in range(128):
        w=[frame(r)]
        while len(w)<12:
            w.append(frame(r) if i<64 else [max(0,min(7,a+r.randint(-1,1))) for a in w[-1]])
        words.append(w)
    return words


def pack(u):
    check(len(u)==4 and all(len(v)==27 for v in u)
          and all(type(i) is int and i in range(8) for v in u for i in v),'request')
    return [j*512+(a|(b<<3)|(c<<6)) for v in u for j,(a,b,c) in enumerate(zip(v[::3],v[1::3],v[2::3]))]


def orders(seed):
    r=Random(seed)
    return [[frame(r) for _ in range(4)] for _ in range(32)]


def pulse(a,b,step):
    return [3+step*((j==b)-(j==a)) for j in WIRES]


def sensor(values,carry):
    residual=0
    for v in values:
        residual=v-3+(residual if carry else 0)
        check(residual in (-1,0),'comparison reply')
        yield not residual


def encode(probes,carry):
    # The desired shifts are absolute when dropping and cumulative when carrying.
    target=np.zeros((5,27),int)
    for j,(m,i,others) in enumerate(probes,1):
        target[j,i]=-m
        for o in others:
            target[j,o]=m
    return (3+target[1:]-(target[:-1] if carry else 0)).tolist()


def stars(x,y,log):
    check(x[2]==DETECT+BITS[:2],'diagnostic')
    proposed={}
    check(log[2]['info']==dict(decision='detect'),'detection memo')
    if y[2][0]==3:
        check(x[3]==BITS[2:]+[[3]*27],'tap query')
        code=sum((v-3)*2**j for j,v in enumerate(y[2][2:]+y[3][:3]))
        t=dict(kind='tap',tap=CODES.index(code)+1)
        check(log[3]['info']==dict(decision='tap'),'tap memo')
        proposed={n:(t,dict(decision='identified',used=4)) for n in range(4,33)}
        take=4
    else:
        carry=y[2][1]==4
        for n in range(3,33):
            take=3
            pending=[]
            def split(pool,d):
                nonlocal take
                size=len(pool)//3
                result=[]
                for j in range(2):
                    a=pool[0]
                    group=[a]
                    for i in range(1,len(pool),4):
                        candidates=pool[i:i+4]
                        if take==n:
                            pending.append([a,size-len(group),len(pool)-i])
                            group.extend(pool[i:i+size-len(group)])
                            break
                        check(x[take]==encode([(d,a,[b]) for b in candidates],carry),'star purchase')
                        group.extend(b for b,hit in zip(candidates,sensor(y[take],carry)) if hit)
                        take+=1
                        if len(group)>size:
                            return []
                    check(len(group)==size,'star group size')
                    result.append(group)
                    pool=[b for b in pool if b not in group]
                return result+[pool]
            upper=split(WIRES,3)
            if not upper:
                proposed[n]=(dict(kind='flat'),dict(decision='flat',used=take))
            else:
                w=[v for row in upper for trip in split(row,1) for v in trip]
                proposed[n]=(dict(kind='carry' if carry else 'drop',order=w),
                             dict(decision='tree',missing=pending,used=take))
    check(x[take:]==orders(413803)[take:],'star tail')
    for n,(_,info) in proposed.items():
        if n<32:
            check(log[n]['info']==info,('star decision',n))
    return {n:proposed[n] for n in (16,32)}


def cardinality(s,p,k):
    # Coefficient of t^k in (1+t)^s (2t+t^2)^p.
    if min(s,p,k)<0:
        return 0
    poly=[1]+[0]*k
    for i in range(s+p):
        a,b,c=(1,1,0) if i<s else (0,2,1)
        prev=[0,0]+poly
        poly=[a*prev[j+2]+b*prev[j+1]+c*prev[j] for j in range(k+1)]
    return poly[-1]


def coarse(x,y,carry,work):
    initial=list(sensor(y[2][2:],carry))
    # On Carry the second diagnostic comparison tests both first targets together.
    negative=not all(initial)
    cursor=3
    groups=[]
    pool=set(WIRES)
    for run in range(2):
        a=min(pool)
        assigned={a:True}
        disjunctions=[]
        if run==0:
            assigned[1]=initial[0]
            if not carry or initial[0]:
                assigned[2]=initial[1]
        start=cursor
        while True:
            open_set=pool-assigned.keys()-set(chain(*disjunctions))
            u,v,w=len(open_set),len(disjunctions),9-sum(assigned.values())
            population=cardinality(u,v,w)
            if population==0:
                check(not carry and not negative,'empty upper support')
                return [],cursor
            if w==v:
                assigned.update(dict.fromkeys(open_set,False))
                open_set=set()
                u=0
            if w==u+2*v:
                assigned.update(dict.fromkeys(pool-assigned.keys(),True))
            if sum(assigned.values())==9:
                break
            # Enforce the declared priority rule by exact available split counts.
            left=sorted(open_set)
            pending=disjunctions.copy()
            extra=(32-4*(cursor-start)-u-2*v) if run==0 else 0
            candidates=[(cardinality(u+1,v-1,w-1),0),
                        (cardinality(u-1,v,w-1),1),(cardinality(u-2,v,w),2)]
            order=sorted(range(3),key=lambda j:abs(2*candidates[j][0]-population))
            asks=[]
            while (pending or left) and len(asks)<4:
                t=next(j for j in order if (bool(pending),bool(left),len(left)>1 and extra>0)[j])
                if t==0:
                    asks.append((pending.pop(0)[0],))
                else:
                    asks.append(tuple(left[:t]))
                    del left[:t]
                    extra-=t-1
            asks.extend((j,) for i,j in disjunctions if (i,) in asks and len(asks)<4)
            probes=[(3,a,p) for p in asks]
            confirm=bool(run and not negative)
            if confirm:
                probes=probes[:3]+[(3,0,[max(pool)])]
            check(x[cursor]==encode(probes,carry),'upper split')
            replies=list(sensor(y[cursor],carry))
            negative|=not all(replies)
            cursor+=1
            if confirm and replies[len(probes)-1]:
                check(not carry,'flat rejection')
                return [],cursor
            work['coarse_tests']+=len(probes)
            work['coarse_batches']+=1
            work['or_tests']+=sum(len(t)==2 for _,_,t in probes)
            for (_,_,targets),hit in zip(probes[:len(probes)-int(confirm)],replies):
                if len(targets)==2 and hit:
                    disjunctions.append(targets)
                else:
                    for t in targets:
                        check(assigned.get(t,hit)==hit,'duplicate probe')
                        assigned[t]=hit
                        for pair in disjunctions.copy():
                            if t in pair:
                                if not hit:
                                    assigned[sum(pair)-t]=True
                                disjunctions.remove(pair)
        members={j for j,h in assigned.items() if h}
        groups.append(sorted(members))
        pool-=members
    return groups+[sorted(pool)],cursor


@lru_cache(1)
def catalog():
    # Restricted growth strings for unlabeled equipartitions. Boolean masks of 280 bits.
    tests=[(i,(j,)) for i,j in combinations(range(9),2)]
    tests += [(i,(j,k)) for i in range(9) for j,k in combinations(range(9),2) if i not in (j,k)]
    masks=[0]*len(tests)
    labels=[]
    def visit(state):
        if len(state)==9:
            bit=1<<len(labels)
            for j,(a,others) in enumerate(tests):
                if any(state[o]==state[a] for o in others):
                    masks[j]|=bit
            labels.append(state)
        else:
            for i in range(min(3,max(state)+2)):
                if state.count(i)<3:
                    visit(state+[i])
    visit([0])
    check(len(labels)==280,'catalog')
    return labels,tests,masks


def split_menu(alive,direct):
    _,tests,masks=catalog()
    if direct:
        available=[j for j in range(36) if 0<alive&masks[j]<alive]
        return [j for j in available if tests[j][0]==tests[available[0]][0]][:4]
    branches=[alive]
    ids=[]
    for _ in range(4):
        # Maximize resolved pairs by minimizing remaining ordered collision mass.
        pair_cost=[]
        for q in masks:
            pair_cost.append(sum((b&q).bit_count()**2+(b&~q).bit_count()**2 for b in branches))
        i=pair_cost.index(min(pair_cost))
        if pair_cost[i]==sum(b.bit_count()**2 for b in branches):
            break
        branches=[p for b in branches for p in (b&masks[i],b&~masks[i]) if p]
        ids.append(i)
    return ids


def rival(x,y):
    check(x[2]==DETECT+[pulse(0,1,3),pulse(0,2,3)],'rival detection')
    work=Counter()
    if y[2][0]==3:
        finish=5
        for n in (3,4):
            r=Random(543209+n)
            expected=[frame(r) for _ in range(4)]
            for j in range(4 if n==3 else 1):
                subset=[i for i in WIRES if i&(1<<(4*(n-3)+j))]
                expected[j]=[0]*27
                for i in range(26):
                    expected[j][subset[i%len(subset)]]+=1
            check(x[n]==expected,'tap bit')
        spec=dict(kind='tap',tap=sum(v<<j for j,v in enumerate(y[3]+[y[4][0]])))
        work['compatible']=1
        result={n:(spec,dict(work)) for n in (16,32)}
    else:
        carry=y[2][1]==4
        groups,finish=coarse(x,y,carry,work)
        if not groups:
            work['compatible']=1
            result={n:(dict(kind='flat'),dict(work)) for n in (16,32)}
        else:
            labels,tests,masks=catalog()
            result={}
            active=[(1<<280)-1]*3
            for n in (16,32):
                while any(a.bit_count()>1 for a in active):
                    plan={}
                    for j,b in enumerate(active):
                        if b.bit_count()>1:
                            plan[j]=split_menu(b,finish>=20)
                            if finish<20:
                                work['test_cells']+=b.bit_count()*len(tests)
                    if finish>=n:
                        break
                    probes=[]
                    used=Counter()
                    edits=[]
                    while len(probes)<4 and plan:
                        j=min(plan) if finish>=20 else max(plan,key=lambda z:active[z].bit_count()/2**used[z])
                        used[j]+=1
                        t=plan[j].pop(0)
                        a,others=tests[t]
                        probes.append((1,groups[j][a],[groups[j][i] for i in others]))
                        edits.append((j,t))
                        if not plan[j]:
                            del plan[j]
                    check(x[finish]==encode(probes,carry),'lower split')
                    for (g,i),hit in zip(edits,sensor(y[finish],carry)):
                        active[g]&=masks[i] if hit else ~masks[i]
                        check(active[g],'consistent lower tree')
                    finish+=1
                    work['fine_batches']+=1
                    work['fine_tests']+=len(probes)
                sizes=[b.bit_count() for b in active]
                count=prod(sizes)
                details=dict(work,compatible=count,earliest_exact=finish if count==1 else 0)
                if count>1:
                    details.update(projection_models=min(count,3072),synthetic_frames=2304,
                        unit_evaluations=sum(sizes)*2304,model_frames=min(count,3072)*2304)
                result[n]=({'kind':'carry' if carry else 'drop','groups':groups,'alive':active.copy()},details)
                if n==16 and count>1:
                    work['test_cells']-=sum(q*len(tests) for q in sizes if q>1)
    for j in range(finish,32):
        r=Random(543209+j)
        check(x[j]==[frame(r) for _ in range(4)],'rival filler')
    for n,(spec,bill) in result.items():
        bill.update(orders=n,actions=38*n,settings=n*108,replies=4*n,verified_frames=4*n)
    return result


def exercise(t,a,b):
    g,k=t['g'],t['k']
    x,y=t['x'],t['y']
    check(len(x)==len(y)==len(t['log'])==32 and x[:2]==OPEN,'length')
    check(t['prices']=={'16':charge(16),'32':charge(32)},'price')
    spec,flip=truth(g,k)
    check(all(type(v) is int for w in y for v in w) and forecast(spec,x,flip).tolist()==y,'paid reply')
    check(t['sha']==sig([x,y])==a['sha'] and a['actions']==0,'same tape')
    check(a['repeat']==sig({k:t[k] for k in ('sha','log','x','y','prices')}),'repeated commitment')
    for j,r in enumerate(t['log']):
        if b!='stars' or j<2:
            check(r['info']=={},'memo')
        check(r['before']==sig([x[:j],y[:j],pack(x[j]),r['info']]),'order commitment')
    if b=='uniform':
        check(x[2:]==orders(413801)[:30],'uniform')
    elif b=='fixed':
        pairs=list(combinations(WIRES,2))
        Random(413802).shuffle(pairs)
        check(x[2]==DETECT+BITS[:2] and x[3:]==[[pulse(*pairs[j],3 if j%2 else 1)
              for j in range(i,i+4)] for i in range(0,116,4)],'fixed')
    elif b in ('stars','rival'):
        z=[[7-v if y[0][0] else v for v in row] for row in y]
        return stars(x,z,t['log']) if b=='stars' else rival(x,z)
