"""Independent purchase readback for simulated prefix quotes."""
from collections import Counter,deque
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import argparse
import gzip
import json
import math
import numpy as np

ACTIVE=list(range(1,25))
PAIRS=list(product(ACTIVE,repeat=2))
OPEN=[[0]*28,[1]+[0]*27]
MODES=('optimal','suffix')
CASES=('Line','Flip','Key','Optimal','Suffix')
KEYS=[(g,k) for g in range(438800,438808) for k in CASES]
BUYERS=('uniform','tour','isolate','resolve')
BIT=(170,204,240)


def check(valid,label):
    if not valid:
        raise ValueError(label)


def code(item):
    return json.dumps(item,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(item):
    return sha256(item if type(item) is bytes else code(item)).hexdigest()


def load(root,name):
    raw=gzip.decompress((Path(root)/(name+'.json.gz')).read_bytes())
    panel=json.loads(raw)
    check(code(panel)==raw and [(v['g'],v['k']) for v in panel]==KEYS,'archive membership')
    return panel


def prices(n):
    return dict(actions=n*30,requests=n,resets=n,symbols=n*28,replies=n*28)


def eligible(record):
    v=record['cost']
    check(type(v['kib']) is int and v['kib']>0 and all(math.isfinite(v[k]) and v[k]>=0
          for k in ('cpu','wall')),'cost')
    return v['cpu']<=10 and v['kib']<=524288


def shuffle(items,r):
    items=list(items)
    for i in range(len(items)-1,0,-1):
        j=r.randrange(i+1)
        items[i],items[j]=items[j],items[i]
    return items


@lru_cache(8)
def workshop(g):
    rng=Random(g)
    symbols=shuffle(ACTIVE,rng)
    rel=[set() for _ in range(25)]
    for start in range(0,24,4):
        pool=ACTIVE.copy()
        for _ in range(12):
            i=rng.randrange(len(pool))
            pool[i]=pool[-1]
            pool.pop()
        allowed=sorted(set(ACTIVE).difference(pool))
        other=sorted(pool)
        for i in symbols[start:start+4]:
            drop=allowed[rng.randrange(12)]
            add=other[rng.randrange(12)]
            rel[i]=set(allowed)-{drop}|{add}
            check(len(rel[i])==12,'membership')
    return rel,1+rng.randrange(24),(-1 if rng.getrandbits(1) else 1)


def env(g,k):
    rel,key,sign=workshop(g)
    if k in ('Line','Flip'):
        return 'line',None,1 if k=='Line' else -1
    return k.lower(),(key if k=='Key' else rel),sign


def quote(rule,relation,word):
    if rule=='line':
        return [4]*len(word)
    if rule=='key':
        return [4-int(i==relation) for i in word]
    # Forward shortest paths for Optimal. Explicit right-to-left consumption
    # for Suffix on each prefix, including any replacements of older boundaries.
    total=[0]+[10**6]*len(word)
    def pair(j):
        return word[j+1] in relation[word[j]]
    def triple(j):
        return pair(j) and word[j+1] in relation[word[j+2]]
    if rule=='optimal':
        for j in range(len(word)):
            total[j+1]=min(total[j+1],total[j]+4)
            if j+1<len(word) and pair(j):
                total[j+2]=min(total[j+2],total[j]+5)
            if j+2<len(word) and triple(j):
                total[j+3]=min(total[j+3],total[j]+8)
    else:
        check(rule=='suffix','aggregation')
        for end in range(1,len(word)+1):
            j,ink=end,0
            while j:
                if j>=3 and triple(j-3):
                    j-=3
                    ink+=8
                elif j>=2 and pair(j-2):
                    j-=2
                    ink+=5
                else:
                    j-=1
                    ink+=4
            total[end]=ink
    return [b-a for a,b in zip(total,total[1:])]


def address(a,b):
    return (a-1)*24+b-1 if a and b else 576


def predicates(x,deltas,law):
    constraints=[]
    for word,delta in zip(x,deltas,strict=True):
        totals=[0]
        for i,(v,target) in enumerate(zip(word,delta,strict=True)):
            j=word[i-1] if i else 0
            k=word[i-2] if i>=2 else 0
            keys=(address(j,v),address(k,j),address(v,j))
            mask=0
            for b in range(8):
                given={576:0}
                if any(given.setdefault(q,(b>>s)&1)!=((b>>s)&1) for s,q in enumerate(keys)):
                    continue
                order=[totals[i]+4]
                if b&1:
                    order.append(totals[i-1]+5)
                if b&6==6:
                    order.append(totals[i-2]+8)
                if (min(order) if law=='optimal' else order[-1])==totals[-1]+target:
                    mask|=1<<b
            if not mask:
                return None
            totals.append(totals[-1]+target)
            constraints.append([keys,mask])
    return constraints


def restrict(x,d,law):
    terms=predicates(x,d,law)
    if terms is None:
        return None
    users=[[] for _ in range(577)]
    queue=deque(range(len(terms)))
    for i,(keys,_) in enumerate(terms):
        for v in set(keys):
            users[v].append(i)
    flags=[-1]*576+[0]
    widths=[[0,0] for _ in ACTIVE]
    while queue:
        item=queue.popleft()
        if type(item) is tuple:
            v,status=item
            if flags[v]>=0:
                if flags[v]!=status:
                    return None
                continue
            flags[v]=status
            queue.extend(users[v])
            row=v//24
            widths[row][status]+=1
            if widths[row][status]>12:
                return None
            if widths[row][status]==12:
                queue.extend((a,1-status) for a in range(24*row,24*row+24) if flags[a]<0)
            continue
        keys,mask=terms[item]
        for v,on in zip(keys,BIT):
            if flags[v]>=0:
                mask&=on if flags[v] else 255-on
        if not mask:
            return None
        terms[item][1]=mask
        for v,on in zip(keys,BIT):
            if flags[v]<0 and ((mask&on) in (0,mask)):
                queue.append((v,int(bool(mask&on))))
    residual=[(keys,mask) for keys,mask in terms if any(flags[j]<0 for j in keys)]
    return np.asarray(flags[:576]).reshape(24,24),residual


def beliefs(x,d):
    return {mode:state for mode in MODES if (state:=restrict(x,d,mode)) is not None}


def control(x,d):
    if all(v==4 for w in d for v in w):
        return {'kind':'line'}
    for glyph in ACTIVE:
        if all(quote('key',glyph,w)==a for w,a in zip(x,d,strict=True)):
            return dict(kind='key',glyph=glyph)


def differential(x,y,d,environment,states):
    # Consult the implementation under test only after independent inference.
    from phrases import constraints as implementation
    a,b=implementation.aligned(x,y)
    got=implementation.infer(a,b)
    check(a.tolist()==x and b.tolist()==d and set(got)==set(states),'active laws')
    check(implementation.compact(a,b)==control(x,d),'compact')
    for k,(flags,residual) in states.items():
        q=got[k]
        check(np.array_equal(q['fixed'],flags) and q['seen']==int((flags>=0).sum()),'forced cells')
        found=list(zip(map(tuple,q['index'].tolist()),q['masks'].tolist(),strict=True))
        check(found==residual,'residual clauses')
    k,rel,_=environment
    if k in MODES:
        check(k in states,'pruned correct law')
        flags,residual=states[k]
        exact=[int(v in rel[u]) for u,v in PAIRS]+[0]
        check(all(a<0 or a==b for a,b in zip(flags.flat,exact)),'false unary deduction')
        for keys,mask in residual:
            value=sum(exact[j]<<i for i,j in enumerate(keys))
            check((mask>>value)&1,'false predicate')


@lru_cache(1)
def fixed():
    rng=Random(441105)
    uniform=[[1+rng.randrange(24) for _ in range(28)] for _ in range(30)]
    rng=Random(441106)
    neighbors={k:shuffle(ACTIVE,rng) for k in ACTIVE}
    reversed_cycle=[]
    stack=[1]
    while stack:
        edges=neighbors[stack[-1]]
        if not edges:
            reversed_cycle.append(stack.pop())
        else:
            stack.append(edges.pop())
    circuit=reversed_cycle[::-1]
    check(circuit[0]==circuit[-1] and sorted(zip(circuit,circuit[1:]))==PAIRS,'Euler cycle')
    tour=[(circuit[:-1]*2)[i:i+28] for i in range(0,810,27)]
    pairs=shuffle(PAIRS,Random(441107))
    isolated=[[u for i,j in pairs[a:a+9] for u in (i,j,0)]+[0] for a in range(0,270,9)]
    return dict(uniform=uniform,tour=tour,isolate=isolated)


def sample(rng,states):
    policies=[]
    matrices=[]
    for k,(flags,_) in states.items():
        m=48//len(states)
        values=rng.random((m,24,24))
        # Set every compulsory entry first, then complete just the remaining
        # places with the highest marks among undecided cells.
        proposals=np.zeros((m,25,25),bool)
        for i,row in enumerate(flags):
            fixed=np.flatnonzero(row==1)
            free=np.flatnonzero(row<0)
            add=12-len(fixed)
            check(0<=add<=len(free),'row support')
            proposals[:,i+1,1+fixed]=True
            if add:
                ids=np.argsort(-values[:,i,free],axis=1)[:,:add]
                proposals[np.arange(m)[:,None],i+1,1+free[ids]]=True
        check((proposals[:,1:].sum(2)==12).all(),'balanced')
        policies.extend([k]*m)
        matrices.append(proposals)
    return np.concatenate(matrices),np.array(policies)


def alternatives(rng,states,x):
    exposures=Counter((a,b) for w in x for a,b in zip(w,w[1:]))
    novelty=np.array([1./(1+exposures[pair]) for pair in PAIRS]).reshape(24,24)
    weights=novelty+sum((f<0).astype(float) for f,_ in states.values())*(2./len(states))
    candidates=[]
    for _ in range(6):
        ids=np.argsort((weights+.5*rng.random((24,24))).ravel())[-9:]
        candidates.append([v for i in ids for v in (*PAIRS[i],0)]+[0])
    costs=np.repeat(weights[None],36,axis=0)
    paths=np.empty((36,28),np.int64)
    rows=np.arange(36)
    paths[:,0]=rng.integers(24,size=36)
    for j in range(1,28):
        prev=paths[:,j-1]
        paths[:,j]=(costs[rows,prev]+1.6*rng.random((36,24))).argmax(axis=1)
        costs[rows,prev,paths[:,j]]=-4
    candidates.extend((paths+1).tolist())
    for _ in range(6):
        ids=np.argsort((weights+2*rng.random((24,24))).ravel())[-7:]
        candidates.append([v for i in ids for v in PAIRS[i]*2])
    return candidates


def tournament(matrices,laws,words):
    # Integrate totals, computing minimum and longest admissible last tiles.
    q=np.array(words)
    costs=np.zeros((len(laws),len(words),q.shape[1]+1),np.int16)
    ids=np.arange(len(laws))[:,None]
    for j,v in enumerate(q.T):
        best=costs[:,:,j]+4
        if j:
            prev=q[:,j-1]
            edge=matrices[ids,prev,v]
            two=costs[:,:,j-1]+5
            best=np.where(edge&((laws[:,None]=="suffix")|(two<best)),two,best)
        if j>1:
            allow=matrices[ids,q[:,j-2],prev]&matrices[ids,v,prev]
            more=costs[:,:,j-2]+8
            best=np.where(allow&((laws[:,None]=='suffix')|(more<best)),more,best)
        costs[:,:,j+1]=best
    u=np.diff(costs,axis=2)
    check(u.min()>=1 and u.max()<=4,'reply range')
    return u.astype(np.int8)


def resolve(x,d,stats):
    n=len(x)
    if n==2:
        return [i for i in range(1,8) for _ in range(4)],dict(rule='repeat')
    if n==3:
        return ACTIVE+[1,2,1,2],dict(rule='scan')
    states=beliefs(x,d)
    if not states:
        line=control(x,d)
        check(line is not None,'empty support')
        stats['controls']+=1
        return fixed()['tour'][n-2],dict(rule='control',prediction=line)
    rng=np.random.default_rng(890210+n)
    maps,laws=sample(rng,states)
    words=alternatives(rng,states,x)
    forecasts=tournament(maps,laws,words)
    hist=np.stack([(forecasts==v).sum(0) for v in range(1,5)],axis=2)
    scores=(hist*(48-hist)).sum((1,2))
    choice=int(np.argmax(scores))
    consistent=(tournament(maps,laws,x)==np.asarray(d)).all(axis=(1,2))
    stats.update(menus=1,samples=48,paid_compatible=int(consistent.sum()),
                 none_compatible=int(not consistent.any()),flat_scores=int(scores[choice]==0),
                 support_both=int(len(states)==2),max_ties=int((scores==scores[choice]).sum()>1))
    return words[choice],dict(rule='split',known={k:int((f>=0).sum()) for k,(f,_) in states.items()},
          choice=choice,prices=hist[choice].tolist(),scores=scores.tolist(),offers=len(words),
          samples=len(maps),menu=digest(words),outcomes=digest(forecasts.tobytes()))


def binding(keys,mask,flags):
    # Is a remaining mask stronger than enforcing aliases and known entries?
    fixed=flags.reshape(-1)
    free={j for j in keys if j!=576 and fixed[j]<0}
    return mask.bit_count()<2**len(free)


def rival(x,d,w,work,stats):
    # Check only observable restrictions, isolated completion and branch sizes.
    states=beliefs(x,d)
    compact=control(x,d)
    viable=[]
    for mode in MODES:
        if mode in states and (not compact or compact['kind']!='key'):
            flags,terms=states[mode]
            check(work['fixed_'+mode]==int((flags>=0).sum()),'rival fixed')
            check(work['predicates_'+mode]==sum(binding(idx,m,flags) for idx,m in terms),'rival residuals')
            if work['possible_'+mode]:
                viable.append(flags)
            else:
                check(len(x)>=12,'rival early pruning')
                stats['posterior_pruning']+=1
        else:
            check(all(work[k+mode]==0 for k in ('fixed_','possible_','predicates_')),'rival missing')
    if len(x)==2:
        check(sorted(w[:24])==ACTIVE and w[23:]==[w[23]]*5,'rival opening')
        check(work['menu_options']==work['isolated']==0,'rival opener work')
        return
    if len(viable)==1:
        unknown=[(i+1,j+1) for i,row in enumerate(viable[0]) for j in np.flatnonzero(row<0)[:-1]]
        if 0<len(unknown)<=9*(32-len(x)):
            selected=unknown[:9]
            check(w==[z for a,b in selected for z in (a,b,0)]+[0]*(28-3*len(selected)),'rival targets')
            check(work['isolated']==len(selected) and work['menu_options']==0,'rival isolate')
            stats['isolated_words']+=1
            stats['isolated_pairs']+=len(selected)
            return
    check(work['menu_options']==4*28*24 and work['isolated']==0 and min(w)>0,'rival greedy work')
    stats['greedy_words']+=1


def snapshot(x,y,d,context):
    a=beliefs(x,d)
    differential(x,y,d,context,a)
    k,rel,_=context
    if k not in MODES:
        check(control(x,d)==({'kind':'line'} if k=='line' else dict(kind='key',glyph=rel)),'control recovery')
        return None
    flags,terms=a[k]
    exposed={(u,v) for w in x for u,v in zip(w,w[1:]) if u and v}
    return dict(adjacent=len(exposed),forced=int((flags>=0).sum()),
                exposed_open=sum(int(flags[u-1,v-1]<0) for u,v in exposed),
                restrictive=sum(binding(t,m,flags) for t,m in terms),local_laws=len(a))


def check_tape(tape,repeat,buyer,stats):
    g,k=tape['g'],tape['k']
    context=env(g,k)
    rule,relation,s=context
    check(set(tape)=={'g','k','cost','sha','prices','x','y','log'},'tape keys')
    check(len(tape['x'])==len(tape['y'])==len(tape['log'])==32,'length')
    x,y,d=[],[],[]
    snapshots={}
    for n,(w,a,event) in enumerate(zip(tape['x'],tape['y'],tape['log'],strict=True)):
        check(len(w)==28 and all(type(j) is int and 0<=j<=24 for j in w),'word')
        check(len(a)==28 and all(type(v) is int and 1<=abs(v)<=4 for v in a),'answer')
        if n<2:
            choice,log=OPEN[n],{}
        elif buyer=='resolve':
            choice,log=resolve(x,d,stats)
        elif buyer=='rival':
            choice,log=w,event['work']
            rival(x,d,w,log,stats)
        else:
            choice,log=fixed()[buyer][n-2],{}
        check(w==choice,'chosen word')
        pre=dict(work=log,before=digest([x,y,choice,log]))
        check(code(pre)==code(event),f'before or proposals, {buyer} {g} {k} {n}')
        # The claimed reply is checked only after locking the pre-reply record.
        check(a==[s*v for v in quote(rule,relation,w)],'reply')
        x.append(w)
        y.append(a)
        d.append([v if y[0][0]==4 else -v for v in a])
        if buyer=='resolve' and log.get('rule')=='split':
            miss=sum(hist[value-1]==0 for hist,value in zip(log['prices'],d[-1],strict=True))
            stats['zero_forecast_positions']+=miss
            stats['words_with_zero_forecast']+=int(miss>0)
        if len(x) in (16,32):
            snapshots[str(len(x))]=snapshot(x,y,d,context)
    core=dict(x=x,y=y,sha=digest([x,y]),log=tape['log'],prices={'16':prices(16),'32':prices(32)})
    check(tape['sha']==core['sha'] and code(tape['prices'])==code(core['prices']),'seal or ledger')
    expected=dict(g=g,k=k,sha=core['sha'],replay=digest(core),actions=0,cost=repeat['cost'])
    check(code(repeat)==code(expected),'repeat')
    return snapshots


def frontier():
    # Synthetic excess budget only, separate from all recorded tapes.
    diagnostics=[]
    for g in range(438800,438808):
        rel,_,s=workshop(g)
        recalled=[set() for _ in range(25)]
        for start in range(0,576,9):
            w=[v for a,b in PAIRS[start:start+9] for v in (a,b,0)]+[0]
            answer=quote('optimal',rel,w)
            check(answer==quote('suffix',rel,w),'isolation')
            for p,(a,b) in enumerate(PAIRS[start:start+9]):
                j=3*p
                check(answer[j]==answer[j+2]==4 and answer[j+1] in (1,4),'separator')
                if answer[j+1]==1:
                    recalled[a].add(b)
        check(recalled==rel,'full recovery')
        i,j=next((i,j) for i,j in PAIRS if i in recalled[j] and j in recalled[i])
        w=[i,j,i,j]+[0]*24
        a,b=(quote(k,rel,w) for k in MODES)
        check(a[:4]==[4,1,3,2] and b[:4]==[4,1,3,4],'probe')
        diagnostics.append(dict(group=g,witness=[i,j,i,j],sign=s))
    return dict(conditional_prices=prices(67),devices=diagnostics)


def measure(rows):
    costs=[r['cost'] for r in rows]
    return dict(within=sum(eligible(row) for row in rows),peak_kib=max(v['kib'] for v in costs),
                total_cpu=round(math.fsum(v['cpu'] for v in costs),9),max_cpu=max(v['cpu'] for v in costs))


def report(root,buyer):
    records=load(root,'tapes-'+buyer)
    repeats=load(root,'repeat-'+buyer)
    stats=Counter()
    strata={k:Counter() for k in CASES}
    snapshots={k:{n:[] for n in ('16','32')} for k in CASES[-2:]}
    divergence=[]
    for r,q in zip(records,repeats,strict=True):
        counts=Counter()
        snap=check_tape(r,q,buyer,counts)
        stats.update(counts)
        strata[r['k']].update(counts)
        if r['k'] in snapshots:
            for n,v in snap.items():
                snapshots[r['k']][n].append(v)
    for j in range(0,40,5):
        line,flip,key,opt,suf=records[j:j+5]
        check(line['x']==flip['x'] and line['y']==[[-v for v in a] for a in flip['y']],'orientation')
        i=0
        while i<32:
            check(opt['x'][i]==suf['x'][i] and opt['log'][i]==suf['log'][i],'early information')
            if opt['y'][i]!=suf['y'][i]:
                break
            i+=1
        divergence.append(None if i==32 else i+1)
    if buyer=='isolate':
        check(divergence==[None]*8,'isolate law information')
    lock={name:digest(rows) for name,rows in [('tapes',records),('repeat',repeats)]}
    return dict(sha256=lock,buying=measure(records),replaying=measure(repeats),diagnostics=dict(stats),
                per_case_diagnostics={k:dict(v) for k,v in strata.items() if v},
                law_first_reply_order=divergence,per_case_total={str(n):prices(n) for n in (16,32)},
                structural={k:{n:{metric:[v[metric] for v in vals] for metric in vals[0]}
                               for n,vals in by_cap.items()} for k,by_cap in snapshots.items()})


def run(root):
    panels={b:report(root,b) for b in BUYERS+('rival',)}
    return dict(cases=len(KEYS)*len(panels),total=prices(len(KEYS)*len(panels)*32),
                playback_actions=0,buyers=panels,synthetic_excess=frontier())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    print(json.dumps(run(args.root),sort_keys=True,separators=(',',':')))
