"""Check the small weighted projection on public observations and saved traces."""
from collections import Counter
from functools import lru_cache
from random import Random
import gzip
import json
import sys
import numpy as np
from aliases.review.reference import check,canonical,sha
from resolver import population
if __package__:
    from . import held_check as h
else:
    import held_check as h

SCALE=120
PUB=(0,*[i for i,(r,m) in enumerate(h.TAB) if m!=1023 and r in (9,25)])
ALT=np.array([m+(1024 if r==25 else 0) for r,m in [h.TAB[i] for i in PUB]])


def same_bit(a,b,j):
    # Return the expected product for equal and different reading rules.
    neither=both_first=unique=0
    neither=1
    first=last=0
    for length in range(1,19):
        both_first=both_first*10+j*neither
        unique=unique*9+j*neither
        neither*=10-a-b+j
        if length>=12:
            eligible=10**length-(10-a)**length-(10-b)**length+neither
            first+=(eligible+both_first)*10**(18-length)
            last+=(eligible+unique)*10**(18-length)
    return np.array([first,last],float)/(28*10**18)


def public_gram():
    g=population.gram()
    check(g.shape==(2048,2048) and abs(g-g.T).max()<1.e-14,'shape')
    reference=np.zeros((11,11,11,2))
    for a in range(11):
        for b in range(11):
            for j in range(max(0,a+b-10),min(a,b)+1):
                reference[a,b,j]=same_bit(a,b,j)
    codes=np.arange(1024)
    sizes=np.bitwise_count(codes)
    lookup=reference[sizes[:,None],sizes[None,:],sizes[codes[:,None]&codes]]
    delta=max(np.max(abs(lookup[:,:,i^j]-g[i*1024:i*1024+1024,j*1024:j*1024+1024]))
              for i in (0,1) for j in (0,1))
    check(delta<1.e-14,'all subset products')
    return g,float(delta)


def conventional(z,y):
    # Static has prior 2/5 after the opening. The other three laws have 1/5.
    label=np.array(y)^y[0]
    prior=z[:,PUB]
    one=int(np.array_equal(prior[:,0],label))
    v=h.c.moments(prior[:,1:],label,2)
    weights=np.r_[2*one,v[0,0]+v[0,1],v[1,1]]
    # Use checked production doubles for sensitive argmin ties.
    mu,_,meta=population.posterior(prior,label)
    h.close(mu,weights/weights.sum(),'conventional mass')
    h.close(np.array(meta['evidence']),weights.sum()/5,'integrated masses')
    return mu,meta


def apportion(w,take):
    quotient=[divmod(value*(SCALE-take),SCALE) for value in w]
    order=sorted(range(len(w)),key=lambda i:-quotient[i][1])
    plus=set(order[:SCALE-take-sum(x for x,_ in quotient)])
    return [x+int(i in plus) for i,(x,_) in enumerate(quotient)]+[take]


def risk(g,q,target,v,w):
    u=np.array(w)/SCALE
    return float(target+u@(g[np.ix_(v,v)]@u-2*q[v]))


def valid_stage(g,q,target,state):
    loss,v,w=state
    check(len(v)==len(w) and all(type(i) is int and 0<=i<len(g) for i in v)
          and all(type(i) is int and i>=0 for i in w) and sum(w)==SCALE,'integer budget')
    check(abs(loss-risk(g,q,target,v,w))<2.e-13 and loss>=-1.e-12,'loss')


def enter(g,q,v,w):
    """Check continuous segment minimization for one additional term."""
    d=g.diagonal()
    if not v:
        return [int(np.argmin(d-2*q))],[SCALE]
    u=np.array(w,dtype=float)/SCALE
    mix=u@g[v]
    norm=mix[v]@u
    slope=q-mix+(norm-q[v]@u)
    curvature=d-2*mix+norm
    step=np.zeros_like(q)
    good=curvature>1.e-14
    step[good]=np.minimum(1.,np.maximum(0.,slope[good]/curvature[good]))
    improvement=2*step*slope-step**2*curvature
    j=int(np.argmax(improvement))
    if improvement[j]<=1.e-13:
        return v,w
    amount=max(1,int(SCALE*step[j]+.5))
    return [*v,j],apportion(w,amount)


def moves(g,q,v,w,actions,total):
    check(len(actions)<=32,'pair cap')
    size=len(v)
    a=np.array(w)
    k=g[np.ix_(v,v)]
    length=np.diag(k)[:,None]+np.diag(k)-2*k
    used=0
    for t in range(min(32,len(actions)+1)):
        used+=size*size
        grad=k@a-SCALE*q[v]
        diff=grad[:,None]-grad
        if t==len(actions):
            # For a concave quadratic gain any improving integer step must
            # improve at 1, up to the supplied stopping tolerance.
            steps=np.zeros_like(length)
            ok=length>1.e-14
            steps[ok]=np.floor(.5+diff[ok]/length[ok])
            steps=np.maximum(0,np.minimum(steps,a[:,None]))
            check(np.max(steps*(2*diff-steps*length))<1.e-9,'premature stop')
            break
        i,j,n=actions[t]
        check(0<=i<size and 0<=j<size and i!=j and 0<n<=a[i],'mass transfer')
        # Enumerate every legal integer movement directly, including all
        # 120 units of source weight and every target slot. No derivative fit.
        each=np.repeat(np.arange(size),a)
        units=(np.arange(1,SCALE+1)-np.repeat(a.cumsum()-a,a))[:,None]
        gains=units*(2*diff[each]-units*length[each])
        chosen=n*(2*diff[i,j]-n*length[i,j])
        check(chosen>=1.e-9 and abs(gains.max()-chosen)<1.e-10,'integer optimum')
        # Same target may tie on adjacent integers, favor the larger step.
        tie=np.flatnonzero(gains.max()==gains)
        first=min((int(each[b//size]),int(b%size),-int(units[b//size,0])) for b in tie)
        if first!=(i,j,-n):
            total['half_boundaries']+=1
        a[i]-=n
        a[j]+=n
        total.update(accepted_pairs=1,direct_integer_alternatives=SCALE*size)
    total['at_pair_cap']+=int(len(actions)==32)
    return a.tolist(),used


def replay(plan,g,q,target,total,width=12,warm=None,equal=False):
    stages=plan['stages']
    edits=plan['moves']
    check(1<=len(edits)<=10 and len(stages)>len(edits),'sweep count')
    for item in stages:
        valid_stage(g,q,target,item)
    count=Counter()
    stage=0
    v,w=[],[]
    if equal:
        for n in range(1,width+1):
            index=int((g.diagonal()+2*g[v].sum(axis=0)-2*n*q).argmin())
            v.append(index)
            count['offers']+=len(g)
        w=[SCALE//width]*width
        check(stages[stage][1:]==[v,w],'fixed seed')
        stage+=1
    else:
        if warm is not None:
            v,w=warm[:],[20]*6
            check(stages[stage][1:]==[v,w],'warm seed')
            stage+=1
        while len(v)<width:
            new,weights=enter(g,q,v,w)
            count['offers']+=len(g)
            if new==v:
                break
            v,w=new,weights
            check(stages[stage][1:]==[v,w],'line search')
            stage+=1
    check(stage+len(edits)==len(stages),'step count')
    for t,record in enumerate(edits):
        if equal:
            check(not record['transfers'],'equal restriction')
        else:
            w,checks=moves(g,q,v,w,record['transfers'],total)
            count['pairs']+=checks
        residual=np.asarray(w)@g[v]-SCALE*q
        alters=[]
        for i,n in enumerate(w):
            if n==0:
                continue
            old=v[i]
            count['replacements']+=len(g)
            merit=n*np.diag(g)+2*(residual-n*g[old])
            best=int(np.argmin(merit))
            # Cross-check with the direct residual from all untouched terms.
            other=[j for j in range(len(v)) if j!=i]
            direct=n*np.diag(g)+2*(np.asarray(w)[other]@g[np.asarray(v)[other]]-SCALE*q)
            check(abs(merit-direct).max()<1.e-12,'coordinate score')
            if merit[best]<merit[old]-1.e-10:
                alters.append([i,best])
                residual+=n*(g[best]-g[old])
                v[i]=best
        check(record['changes']==alters and stages[stage+t][1:]==[v,w],'replacement sequence')
        if t<9:
            check(bool(record['transfers'] or alters)==(t+1<len(edits)),'sweep stop')
        elif alters or record['transfers']:
            total.update(at_sweep_cap=1)
        total.update(replacements=len(alters),sweeps=1)
    check(dict(count)==plan['work'],'meter')
    best=stages[0]
    for trace in stages[1:]:
        if trace[0]<best[0]-1.e-13:
            best=trace
    check([plan[k] for k in ('loss','v','w')]==best,'best visited')
    total.update(plans=1,stages=len(stages))
    total.update({'scored_'+k:v for k,v in count.items()})
    return count


def projection_example():
    p=2/25
    gate=min(range(121),key=lambda i:(p-i/120)**2)
    equal=min(range(7),key=lambda i:(p-i/6)**2)
    rounded=(gate+10)//20
    check((gate,equal,rounded)==(10,0,1),'reversal')
    return dict(ideal=p,integer=gate,equal=equal,rounded=rounded,
                mse_equal=.5*(p-equal/6)**2,mse_weighted=.5*(p-gate/120)**2,
                mse_rounded=.5*(p-rounded/6)**2)


ALL=('challenge','coverage','earned','info','neutral','passive','scrambled')


def pools(w):
    base=h.assignments(w)
    return dict(weighted=base['live'],six=base['live'],width=base['live'],warm=base['live'],
                untrained=base['initial'],shuffle=base['shuffle'],all_initial=base['all_initial'],
                same_initial=base['same_initial'])


def verify_cap(row,x,y,w,stored,g,k,total,diagnose):
    h.p.admissible(row['cost'])
    n=len(x)
    check(row['sha']==sha([x,y]) and row['cost']['cpu']<=15 and
          row['cost']['kib']<=4*1024**2,'source and cap')
    bill=row['bill']
    plans=bill['programs']
    check(w.tolist()==bill['prior'] and set(plans)==set(pools(w))|{'broad','known'},'base')
    z=np.stack([h.decode(tuple(t)) for t in x])
    _,_,post=h.condition(z,y,w)
    prior=stored['bill']['choices']['live']
    check(prior['steps']==prior['rounds'][0]['v'] and
          bill['first']=={j:prior[j] for j in ('rules','evaluated','rounds','loss')},'cold start')
    u,meta=conventional(z,y)
    check(meta==bill['population'],'conventional calculations')
    total.update(warm_evaluations=prior['evaluated'],nominal_learned_triples=12*295240,
                 nominal_public_triples=meta['triples'],prefixes=1)
    cross=post@g
    chosen={}
    meters=Counter()
    for name,(i,clauses) in pools(w).items():
        plan=plans[name]
        check(plan['clauses']==clauses,'selected grammar')
        pool=[0]+[a for c in clauses for a in range(1+c*120,121+c*120)]
        warm=[pool.index(t) for t in prior['steps']] if name=='warm' else None
        grams=g if len(pool)==len(g) else g[np.ix_(pool,pool)]
        work=replay(plan,grams,cross[i,pool],float(post[i]@cross[i]),total,
                    width=6 if name=='six' else 12,warm=warm,equal=name=='width')
        meters.update(work)
        chosen[name]=[list(h.TAB[pool[j]]) for j in plan['v']]
    check(abs(plans['warm']['stages'][0][0]-prior['loss'])<1.e-12,'warm loss')
    j=u@k[ALT]
    baseline=float(j[ALT]@u)
    for name in ('known','broad'):
        sel=ALT if name=='known' else np.arange(2048)
        plan=plans[name]
        metrics=replay(plan,k[np.ix_(sel,sel)] if name=='known' else k,j[sel],baseline,total)
        meters.update(metrics)
        chosen[name]=[[25 if sel[t]>=1024 else 9,int(sel[t]%1024)] for t in plan['v']]
    check(dict(meters)==bill['work'],'pooled work')
    active,cuts=h.intervene(chosen['weighted'])
    # Only rules 9 and 25 with triple predicates can occur in the live edits.
    check(active==bill['active'],'edit positions')
    chosen.update({'w'+name:v for name,v in cuts.items()})
    data=row['models']
    check(set(chosen)==set(data) and data['wrestore']==data['weighted'],'restoration')
    length=0
    for name,ts in chosen.items():
        rec=data[name]
        weight=plans[name if name in plans else 'weighted']['w']
        check(rec['terms']==ts and rec['w']==weight and rec['cells']==2*len(ts)
              and rec['ops']<=240 and len(ts)<=12,'program')
        blob=rec['raw'].encode()
        check(rec['sha']==sha(blob) and len(blob)==rec['bytes'],'program bytes')
        length+=len(blob)
    check(length==bill['bytes'],'counted bytes')
    total.update(models=len(chosen),bytes=length)
    weights=plans['weighted']['w']
    total.update(changed_slots=len(active),positive_changes=sum(weights[t]>0 for t in active),
                 zero_slots=sum(t==0 for t in weights),terms=len(weights))
    loss=plans['weighted']['loss']
    for ctrl in ('width','six','warm','original'):
        reference=prior['loss'] if ctrl=='original' else plans[ctrl]['loss']
        diagnose[ctrl+'_lower']+=int(loss<reference-1.e-12)
        diagnose[ctrl+'_higher']+=int(loss>reference+1.e-12)
        diagnose[ctrl+'_equal']+=int(abs(loss-reference)<=1.e-12)
    diagnose['positive_active']+=int(any(weights[t]>0 for t in active))


def run(schedules):
    g,g_error=h.verify_gram()
    k,k_error=public_gram()
    raw=(h.p.ROOT/'learning.json').read_bytes()
    training=json.loads(raw)
    result=dict(source=sha(raw),learned_gram_error=g_error,public_gram_error=k_error,
                reversal=projection_example(),buyers={})
    for buyer in schedules:
        with gzip.open(h.p.ROOT/f'tapes-{buyer}.json.gz','rt') as file:
            tapes=json.load(file)
        check([(z['g'],z['k']) for z in tapes]==h.CASES,'membership')
        old_source,locked=h.read('learned',buyer)
        digest,records=h.read('distill',buyer)
        total=Counter()
        diagnostics={16:Counter(),32:Counter()}
        for order,old,row in zip(tapes,locked,records,strict=True):
            i=(row['g']-593400)%4
            check(row['source']==result['source'] and row['h']==i and
                  set(row['caps'])=={'16','32'},'source weights')
            x,y=h.prices(order)
            w=h.weights(training,i)
            for n in (16,32):
                verify_cap(row['caps'][str(n)],x[:n],y[:n],w,old['caps'][str(n)],
                           g,k,total,diagnostics[n])
        result['buyers'][buyer]=dict(learning=old_source,distill=digest,counts=total,
                                    weighted_surrogate=diagnostics)
        del tapes,locked,records
    return result


if __name__=='__main__':
    print(canonical(run(sys.argv[1:] or ALL)).decode())
