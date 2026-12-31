"""Reconstruct paid-prefix posterior traces and six-vote fits, separately from grading."""
from collections import Counter
from functools import lru_cache
from itertools import product
from random import Random
import gzip
import json
import sys
import numpy as np
from aliases.review.reference import check,canonical,sha
from resolver.product import gram as floating_gram
if __package__:
    from . import practice_check as p, condition_check as c
else:
    import practice_check as p, condition_check as c

MECHANISMS=('Plain','Flip','Solo','Choose','Revise')
CASES=list(product(range(593400,593408),MECHANISMS))
TAB=[(9,1023)]+p.terms(10,3)
CONTRAST=['live','early','initial','shuffle']
N=len(TAB)


def interaction(a,b,low=12,high=18):
    # Direct integer counts over all joint states including both flags.
    def step(rule,st,t):
        r,m=rule
        return p.update(r,*st,t) if m&(1<<(t//2)) else st
    nxt={}
    start=(-1,0)
    mass={(start,start):1}
    answer=0
    for i in range(1,high+1):
        other=Counter()
        for pair,weight in mass.items():
            if pair not in nxt:
                x,y=pair
                nxt[pair]=Counter((step(a,x,t),step(b,y,t)) for t in range(20))
            for key,freq in nxt[pair].items():
                other[key]+=freq*weight
        check(sum(other.values())==20**i,'population normalization')
        mass=other
        if i>=low:
            answer+=20**(high-i)*sum(w for (u,v),w in mass.items() if u[1] and v[1])
    return answer/(20**high*(high-low+1))


def verify_gram():
    rules=p.rules()
    g=floating_gram()
    check(g.shape==(N,N) and np.array_equal(g,g.T),'symmetric products')
    # Permuting the ten format names leaves the measure invariant. For a pair
    # of triples only the overlap cardinality remains to specify its orbit.
    masks=[m for _,m in TAB[1:121]]
    orbit=np.array([[(x&y).bit_count() for y in masks] for x in masks])
    err=abs(g[0,0]-interaction(TAB[0],TAB[0]))
    for i,r in enumerate(rules):
        x=slice(1+120*i,121+120*i)
        err=max(err,abs(g[0,x]-interaction(TAB[0],(r,7))).max())
        for j,s in enumerate(rules[:i+1]):
            y=slice(1+120*j,121+120*j)
            expected=np.array([interaction((r,7),(s,7<<(3-k))) for k in range(4)])
            err=max(err,abs(expected[orbit]-g[x,y]).max())
    check(err<2.e-14,'population gram')
    return g,float(err)


def read(stage,b):
    raw=(p.ROOT/f'{stage}-{b}.json.gz').read_bytes()
    rows=json.loads(gzip.decompress(raw))
    check([(z['g'],z['k']) for z in rows]==CASES and
          canonical(rows)==gzip.decompress(raw),'archive')
    return sha(raw),rows


def prices(raw):
    x,y=(raw['data'][k] for k in ('x','y'))
    check(len(x)==len(y)==32 and x[0]==[] and all(len(w)<=8 and
          all(type(t) is int and 0<=t<=19 for t in w) for w in x)
          and all(type(r) is int and r in (0,1) for r in y) and raw['sha']==sha([x,y]),'paid')
    for n in (1,2,4,8,16,32):
        m=sum(map(len,x[:n]))
        check(raw['bill'][str(n)]==dict(offers=m,fields=2*m,resets=n,requests=n,
              actions=m+2*n),'order costs')
    return x,y


def weights(training,h):
    runs=training['training'][h]['results']
    def get(track,n):
        return runs[track]['fits'][str(n)]['weights']
    a=np.array([get('experience',384),get('experience',48),get('experience',0),
                get('shuffle',384)])
    check(a.shape==(4,25) and np.all(a>0) and np.max(abs(a.sum(1)-1))<2.e-14
          and np.max(abs(a[2]-1./25))<2.e-14,'learned priors')
    return a


@lru_cache(8192)
def decode(w):
    return p.predict([w],TAB)[0]


def condition(z,y,prior):
    ref=np.array(y)^y[0]
    v=c.moments(z[:,1:],ref)
    u=np.r_[int(np.array_equal(z[:,0],ref)),v.sum(axis=-1).reshape(-1)]
    un=prior*u
    normal=un.sum(axis=1)
    check(np.all(normal>0),'support')
    route=(prior[:,1::2,None]*v[None,:,0]+prior[:,2::2,None]*v[None,:,1])
    m=np.empty((4,N),dtype='f8')
    m[:,0]=un[:,0]
    m[:,1:]=route.reshape(4,-1)
    m/=normal[:,None]
    check(np.all(m>=0) and np.max(abs(m.sum(axis=1)-1))<2.e-14,'unit mass')
    return normal,un/normal[:,None],m


def close(expected,given,name):
    check(np.shape(expected)==np.shape(given) and np.max(abs(expected-given))<2.e-13,name)


def replay(x,y,prior,events):
    check(len(events)==32,'event count')
    z=np.stack([decode(tuple(word)) for word in x])
    norm=np.ones(4)
    out={}
    error=0.
    for j,t in enumerate(events):
        n=j+1
        check([t['n'],t['word'],t['receipt'],t['prefix'],t['responses']]==
              [j,x[j],y[j],sha([x[:n],y[:n]]),sha(z[j,1:].tobytes())],'event')
        if not j:
            prob=np.full(4,.5)
        else:
            prob=m[:,z[j]!=y[0]].sum(axis=1)
        close(prob,t['prob'],'pre-observation prediction')
        new,law,m=condition(z[:n],y[:n],prior)
        close(new,t['evidence'],'evidence')
        close(law,t['weights'],'rule posterior')
        check(sha(m.tobytes())==t['mass'],'posterior route bytes')
        if j:
            err=max(abs(new/norm-(prob if y[j] else 1.-prob)))
            error=max(error,float(err))
            check(error<2.e-13,'likelihood ratios')
        norm=new
        if n in (16,32):
            out[n]=m
    return out,error


def assignments(w):
    def pick(row):
        mass=[a+b for a,b in zip(row[1::2],row[2::2])]
        return sorted(range(12),key=lambda j:-mass[j])[:2]
    full=list(range(12))
    plans={name:(i,pick(row)) for i,(name,row) in enumerate(zip(CONTRAST,w))}
    live=plans['live'][1]
    plans.update(all_live=(0,full),all_initial=(2,full),same_initial=(2,live),
                 same_shuffle=(3,live),random=(0,Random(809793).sample(full,2)),fresh=(0,live))
    return plans


def exercise(record,round_index,g,w,projection,options,total):
    # Recompute candidate-dependent part of k^2 times squared risk on every
    # add/edit. Directly check the absolute loss using the signed residual.
    def choose(previous):
        costs=g[options,options].copy()
        if previous:
            costs+=2*g[previous][:,options].sum(axis=0)
        costs-=2*(len(previous)+1)*projection[options]
        best=costs.argmin()
        total['near_tied_argmin']+=int(np.count_nonzero(costs<=costs[best]+1.e-12)>1)
        total['argmin_calls']+=1
        return int(options[best]),costs
    if round_index:
        v=sorted(options.tolist(),key=lambda i:-w[i])[:6]
    else:
        v=[]
        for _ in range(6):
            v.append(choose(v)[0])
    check(record['start']==v,'proposal start')
    positions={j:i for i,j in enumerate(options)}
    changes=[]
    for sweeps in range(1,11):
        edits=len(changes)
        for slot in range(6):
            frozen=[term for i,term in enumerate(v) if i!=slot]
            new,cost=choose(frozen)
            if cost[positions[new]]<cost[positions[v[slot]]]-1.e-12:
                v[slot]=new
                changes.append([slot,new])
        if len(changes)==edits:
            break
    comparisons=6*sweeps*len(options)
    check([record[k] for k in ('v','edits','comparisons')]==[v,changes,comparisons],
          'coordinate repair')
    diff=np.bincount(v,minlength=N)/6-w
    loss=float(diff@(g@diff))
    check(abs(loss-record['loss'])<2.e-13 and loss>=-1.e-13,'residual energy')
    total.update(sweeps=sweeps,accepted=len(changes),starts=1,
                 capped=int(sweeps==10 and len(changes)>edits))
    return comparisons,loss


def models(w,g,m,arm,plan,total):
    index,subset=arm
    check(plan['index']==index and plan['rules']==subset,'nomination')
    options=np.array([0]+[120*k+q for k in subset for q in range(1,121)])
    count=6*len(options)
    costs=[]
    for j,r in enumerate(plan['rounds']):
        step,loss=exercise(r,j,g,w,m,options,total)
        count+=step
        costs.append(loss)
    champion=min(plan['rounds'],key=lambda r:r['loss'])
    check(abs(min(costs)-champion['loss'])<2.e-13 and champion['v']==plan['steps']
          and champion['loss']==plan['loss'] and plan['evaluated']==count,'round choice')
    total.update(scores=count,fits=1)
    return [list(TAB[i]) for i in champion['v']]


def intervene(live):
    touched=[j for j,(rule,mask) in enumerate(live) if mask!=1023 and rule%2]
    cuts={}
    for name,bit in [('cut',1),('sham',2),('restore',0)]:
        cuts[name]=[[r^(bit if j in touched else 0),m] for j,(r,m) in enumerate(live)]
    return touched,cuts


def export(n,cap,w,m,g,total):
    bill=cap['bill']
    plans=bill['choices']
    p.admissible(cap['cost'])
    check(cap['cost']['cpu']<15 and cap['cost']['kib']<=4194304,'resource bound')
    expected=assignments(w)
    check(set(plans)==set(expected) and bill['priors']==w.tolist()
          and bill['names']==CONTRAST,'arms')
    cross=[g@a for a in m]
    a={}
    old=total['scores']
    for name,(j,sub) in expected.items():
        plan=plans[name]
        check(len(plan['rounds'])==1+int(name=='fresh'),'round count')
        a[name]=models(m[j],g,cross[j],(j,sub),plan,total)
    touched,cuts=intervene(a['live'])
    a.update(cuts)
    check(plans['fresh']['rounds'][0]==plans['live']['rounds'][0] and
          plans['fresh']['loss']<=plans['live']['loss'],'same primary repair')
    saved=cap['models']
    check(set(a)==set(saved) and bill['active']==touched and
          saved['restore']==saved['live'],'ablation coverage')
    size=0
    for name,terms in a.items():
        model=saved[name]
        raw=model['raw'].encode()
        check(model['terms']==terms and model['sha']==sha(raw) and model['bytes']==len(raw)
              and model['cells']==12 and model['ops']==84+2*len({mask for _,mask in terms}),'export metadata')
        size+=len(raw)
    triples=n*12*(122*121*120//6)
    check([bill[k] for k in ('terms','predicted','triples','scores','bytes')]==
          [N,n*(N-1),triples,total['scores']-old,size],'work')
    total.update(triples=triples,forecast_terms=n*(N-1),bytes=size,models=len(saved),cuts=len(touched))
    # Squared change in population predictions, ignoring permutations and aliases.
    def frac(t):
        return np.bincount(t['steps'],minlength=N)/6.
    ref=frac(plans['live'])
    shifts=Counter()
    for name,v in plans.items():
        d=ref-frac(v)
        shifts[name]=int(float(d@(g@d))>1.e-12)
    shifts.update(changed_by_cut=int(bool(touched)))
    return shifts


def run(buyers):
    g,err=verify_gram()
    training=(p.ROOT/'learning.json').read_bytes()
    fitted=json.loads(training)
    source=sha(training)
    result=dict(learning=source,gram_max_abs_error=err,gram_entries=g.size,
                priors=[[p.rules()[i] for i in assignments(weights(fitted,h))['live'][1]]
                        for h in range(4)],buyers={})
    for buyer in buyers:
        tape,tapes=read('tapes',buyer)
        learn,records=read('learned',buyer)
        total=Counter()
        change={16:Counter(),32:Counter()}
        maximum=0.
        for order,out in zip(tapes,records,strict=True):
            h=(out['g']-593400)%4
            check(out['h']==h and out['source']==source,'lineage')
            w=weights(fitted,h)
            x,y=prices(order)
            caps=out['caps']
            history=caps['32']['bill']['events']
            check(set(caps)=={'16','32'} and caps['16']['bill']['events']==history[:16],
                  'prefix lock')
            m,error=replay(x,y,w,history)
            maximum=max(maximum,error)
            total.update(independent_prefixes=len(history),all_prior_updates=4*len(history))
            for n,post in m.items():
                cap=caps[str(n)]
                check(cap['sha']==sha([x[:n],y[:n]]),'prefix sha')
                change[n].update(export(n,cap,w,post,g,total))
        result['buyers'][buyer]=dict(tapes=tape,learned=learn,total=total,
                changed_population_vs_live=change,max_prediction_ratio_error=maximum)
    return result


if __name__=='__main__':
    print(canonical(run(sys.argv[1:] or ['passive','coverage','info','challenge'])).decode())
