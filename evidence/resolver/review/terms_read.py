"""Independent six-clause deployment, frozen evidence and intervention reader."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
import json
import numpy as np
from pathlib import Path
import sys
if __package__:
    from . import readback as m
else:
    import readback as m

check=m.check
START=(9,1023)
PREDICATES=tuple(sum(1<<i for i in group) for group in combinations(range(10),3))


def codebook(training):
    classes=[q[0] for q in training['catalog']['classes']]
    return (START,)+tuple((c,p) for c in classes for p in PREDICATES)


def weights(training,h):
    r=training['training'][h]['results']
    return np.array([r[family]['fits'][str(n)]['weights'] for family,n in
                     [('experience',384),('experience',48),('experience',0),('shuffle',384)]])


def valid(r,p):
    check(type(r) is int and 0<=r<64 and type(p) is int and 0<=p<1024,'invalid term')


def step(term,address,value,t):
    r,p=term
    j=int(t)//2
    if p&(1<<j):
        selector=1 if address<0 else 2 if j==address else 4
        if r&(8*selector):
            value=t&1
        if r&selector:
            address=j
    return address,value


@lru_cache(128)
def outputs(term,words):
    z=[]
    for w in words:
        a,v=-1,0
        for t in w:
            a,v=step(term,a,v,t)
        z.append(v)
    return tuple(z)


def build(terms):
    check(len(terms)==6,'six terms')
    nodes=[]
    def ref(*expr):
        item=list(expr)
        if item not in nodes:
            nodes.append(item)
        return nodes.index(item)
    def choose(gate,left,right):
        return ref('select',gate,left,right)
    t=ref('input')
    key=ref('gather',t,[i//2 for i in range(21)])
    bit=ref('gather',t,[0,1]*10+[0])
    total=ref('constant',0)
    for j,(r,p) in enumerate(terms):
        valid(r,p)
        a=ref('read',2*j)
        b=ref('read',2*j+1)
        membership=ref('gather',key,[(p>>x)&1 for x in range(11)])
        ok=ref('compare',membership,ref('constant',1))
        empty=ref('compare',a,ref('constant',-1))
        same=ref('compare',a,key)
        for index,old,new,selector in [(2*j,a,key,1),(2*j+1,b,bit,8)]:
            selected=choose(same,new if r&(2*selector) else old,new if r&(4*selector) else old)
            proposal=choose(empty,new if r&selector else old,selected)
            ref('write',index,choose(ok,proposal,old))
        total=ref('combine',total,b)
    return m.canonical(dict(nodes=nodes,initial=[-1,0]*6,out=total))


def evaluate(terms,words):
    raw=build(terms)
    packed=tuple(map(tuple,words))
    z,c=m.run(raw,packed)
    check([sum(values) for values in zip(*(outputs(tuple(t),packed) for t in terms))]==z,'step logic')
    return raw,z,c


def revised(terms,action):
    v=[]
    for t in terms:
        r,p=t
        if tuple(t)!=START and (r&1):
            if action=='cut':
                r&=~1
            if action=='sham':
                r^=2
        v.append([r,p])
    return v


def intervention_test():
    # The sham must be a semantic identity even off the realized trajectories.
    trials=0
    for r in range(64):
        for a in range(-1,10):
            for v in range(2):
                for t in range(20):
                    x=step((r,7),a,v,t)
                    check(x==step((r^2,7),a,v,t),'address identity')
                    check(step((r&~1,7),-1,v,t)[0]==-1,'vacancy')
                    trials+=1
    return trials


@lru_cache(8192)
def answers(terms,w):
    r,p=np.array(terms[1:],int).T
    slots=np.full(len(r),-1)
    flags=np.zeros(len(r),np.int8)
    for t in w:
        j=t//2
        used=p&(1<<j)!=0
        gate=np.where(slots<0,1,np.where(slots==j,2,4))
        flags[used & ((r&(gate*8))!=0)]=t%2
        slots[used & ((r&gate)!=0)]=j
    return m.sha(flags.tobytes())


def evidence(terms,x,y,events):
    old=np.ones(4)
    errors=[]
    for i,(w,t,item) in enumerate(zip(x,y,events,strict=True)):
        check(item['n']==i and w==item['word'] and t==item['receipt'] and
              item['prefix']==m.sha([x[:i+1],y[:i+1]]) and
              item['responses']==answers(terms,tuple(w)),'paid events')
        q=np.array(item['evidence'])
        law=np.array(item['weights'])
        check(q.shape==(4,) and np.all(q>0) and np.max(abs(law.sum(1)-1))<1e-12
              and law.min()>=0 and law.shape==(4,25),'normalized')
        if i==0:
            check(item['prob']==[.5]*4 and np.max(abs(q-1))<1e-12,'coding')
        else:
            observed=np.array(item['prob'])
            errors.append(float(np.max(abs(q/old-(observed if t else 1-observed)))))
        old=q
    check(max(errors)<1e-12,'chain likelihood')
    return max(errors)


def crossing(prior):
    def top(v):
        return sorted(range(12),key=lambda j:-sum(v[j*2+1:j*2+3]))[:2]
    fresh,early,base,shuffle=map(top,prior)
    all_=list(range(12))
    random=m.Random(809793).sample(all_,2)
    return {'live':(0,fresh),'early':(1,early),'initial':(2,base),'shuffle':(3,shuffle),
         'all_live':(0,all_),'all_initial':(2,all_),'same_initial':(2,fresh),
         'same_shuffle':(3,fresh),'random':(0,random),'fresh':(0,fresh)}


def edits(plan,names,terms,restart):
    available=[i for i in range(len(terms)) if i==0 or (i-1)//120 in names]
    valid=set(available)
    trials=plan['rounds']
    check(len(trials)==1+restart,'starts')
    budget=6*len(valid)
    for r in trials:
        q=r['start'].copy()
        check(len(q)==6 and set(q)<=valid,'seed')
        j=-1
        cycles=1
        for where,new in r['edits']:
            check(0<=where<6 and new in valid and new!=q[where],'replacement')
            q[where]=new
            cycles+=int(where<=j)
            j=where
        amount=r['comparisons']
        full=6*len(valid)
        check(q==r['v'] and amount%full==0 and cycles<=amount//full<=10,'recorded path')
        budget+=amount
    best=min(trials,key=lambda q:q['loss'])
    check(budget==plan['evaluated'] and plan['loss']==best['loss'] and plan['steps']==best['v'],
          'choice')
    return [list(terms[i]) for i in plan['steps']]


def programs(part,x,prior,terms):
    from math import comb
    models=part['models']
    receipt=part['bill']
    options=crossing(prior)
    check(receipt['priors']==prior.tolist() and receipt['names']==['live','early','initial','shuffle']
          and set(receipt['choices'])==set(options) and set(models)==set(options)|{'cut','sham','restore'},
          'membership')
    want={}
    for key,(row,subset) in options.items():
        q=receipt['choices'][key]
        check((q['index'],q['rules'])==(row,subset),'proposal')
        want[key]=edits(q,subset,terms,key=='fresh')
    live=want['live']
    active=[i for i,(r,p) in enumerate(live) if p!=1023 and r%2]
    check(active==receipt['active'],'intervention')
    want['sham']=revised(live,'sham')
    want['cut']=revised(live,'cut')
    want['restore']=[[r^int(i in active),p] for i,(r,p) in enumerate(want['cut'])]
    check(live==want['restore'] and models['restore']==models['live'],'restore')
    expected=(len(terms),len(x)*(len(terms)-1),len(x)*12*comb(122,3),
          sum(q['evaluated'] for q in receipt['choices'].values()),sum(z['bytes'] for z in models.values()))
    check(expected==tuple(receipt[key] for key in ('terms','predicted','triples','scores','bytes')),'work')
    return want


def unit(terms,learning,digest,buyer,row,fit,grade):
    h=(row['g']-593400)%4
    check(fit['h']==h and fit['source']==digest and set(fit['caps'])=={'16','32'}
           and set(grade['caps'])==set(m.STAGES),'pairing')
    prior=weights(learning,h)
    x,y=m.history(row,buyer)
    goals=m.goals(row['g'])
    target=m.truth(row['g'],row['k'],goals)
    path=[fit['caps'][key]['bill']['events'] for key in ('16','32')]
    check(path[0]==path[1][:16] and len(path[0])==16,'history')
    deviation=evidence(terms,x,y,path[1])
    m.allowed(grade['cost'],float('inf'))
    numbers=Counter()
    peaks=Counter()
    sensitivity=[]
    for n in (16,32):
        p=fit['caps'][str(n)]
        bill=p['bill']
        check(p['sha']==m.sha([x[:n],y[:n]]),'prefix')
        ok=m.allowed(p['cost']) and m.allowed(row['cost'])
        numbers.update({k:bill[k] for k in ('predicted','triples','scores','bytes')})
        want=programs(p,x[:n],prior,terms)
        numbers.update(programs=len(want),failures=int(not ok))
        outputs={}
        for key,seq in want.items():
            r=p['models'][key]
            raw,z,c=evaluate(seq,x+goals)
            check((r['terms'],r['ops'],r['cells'],r['raw'],r['bytes'],r['sha'])==
                   (seq,c['nodes'],c['cells'],raw.decode(),len(raw),m.sha(raw)),'graph')
            peaks |= Counter(c)
            outputs[key]=z
            for label,deadline in ([('16',16),('frozen',32)] if n==16 else [('cold',32)]):
                record=grade['caps'][label]
                check(set(record)==set(want) and record[key]==m.assess(r['sha'],z,y[:deadline],target,ok),
                      'graded')
                numbers.update(forecasts=len(target))
        check(outputs['live']==outputs['sham']==outputs['restore'],'placebo')
        check(len(set((p['models'][a]['ops'],p['models'][a]['cells'])
              for a in ('live','cut','sham','restore')))==1,'resources')
        sig=[p['models'][a]['sha'] for a in ('live','cut','sham')]
        check(len(set(sig))==(3 if bill['active'] else 1),'changed bytes')
        changed=[int(t!=u) for t,u in zip(outputs['live'],outputs['cut'])]
        dynamic=sum(pair!=list(START) for pair in want['live'])
        profile=[dynamic,len(bill['active']),sum(changed[:n]),sum(changed[32:])]
        check(dynamic==profile[1],'inactive selected clause')
        sensitivity.append(profile)
    return numbers,peaks,deviation,sensitivity


def summary(grades):
    table={}
    for arm in grades[0]['caps']['16']:
        table[arm]={}
        for k in m.LAWS:
            data=[]
            for r in grades:
                if r['k']==k:
                    seq=[r['caps'][s][arm] for s in m.STAGES]
                    data.append([[v['ss'],v['hits'],v['credit'],int(not v['eligible'])] for v in seq])
            check(len(data)==8 and all(q[0]==q[1] for q in data),'frozen and groups')
            # Each history is shared by groups h and h+4.
            paired=np.asarray(data).reshape(2,4,3,4).sum(0)
            stats=m.summarize(data)
            table[arm][k]=dict(q=stats['q'],hits=stats['hits'],crossings=stats['solved'],
                                ss=stats['ss'],paired=m.sha(paired.tolist()))
    return table


def review(folder,buyer):
    data=(folder/'learning.json').read_bytes()
    learn=json.loads(data)
    digest=m.sha(data)
    terms=codebook(learn)
    records=[m.archive(folder,stage,buyer) for stage in ('tapes','learned','grade-learned')]
    tapes,fits,grades=records
    table={k:[] for k in m.LAWS}
    numbers=Counter()
    largest=Counter()
    worst=0.
    for row,model,grade in zip(*records,strict=True):
        bill,peak,d,sens=unit(terms,learn,digest,buyer,row,model,grade)
        numbers.update(bill)
        largest|=peak
        worst=max(worst,d)
        table[row['k']].append(sens)
    return dict(source=digest,archives=list(map(m.sha,records)),work=numbers,largest=largest,
          timing=m.timing([part for r in fits for part in r['caps'].values()]),judge=m.timing(grades),
          likelihood_error=worst,intervention=table,summary=summary(grades))


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('resolver')
    print(m.canonical(dict(fixtures=intervention_test(),
      buyers={stage:review(folder,stage) for stage in sys.argv[2:] or [*m.MAIN,'challenge']})).decode())
