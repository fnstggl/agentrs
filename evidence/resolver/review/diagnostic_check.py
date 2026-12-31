"""Direct checks of late evidence and the one-byte transfer diagnostic."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb
from random import Random
import gzip
import json
import sys
import numpy as np
from aliases.review.reference import check, sha, canonical
from resolver.review import distill_check as d, quantized_read as vm
h=d.h
ROOT=h.p.ROOT
CHANGED=h.MECHANISMS[3:]


def miss(supports,items):
    check(len(set(items))==8 and all(len(set(t))==3 for t in supports) and
          len(supports)==3,'schedule')
    p=Fraction(1)
    for j in items:
        p*=Fraction(sum(j not in group for group in supports),3)
    check(p<=Fraction(8,27),'sharp miss bound')
    return p


def population_miss():
    # Condition on the numbers of final probes assigned to each route.
    p=Fraction(0)
    for a in range(9):
        for b in range(9-a):
            c=8-a-b
            number=comb(8,a)*comb(8-a,b)
            p+=Fraction(number*comb(10-a,3)*comb(10-b,3)*comb(10-c,3),
                        3**8*comb(10,3)**3)
    check(miss([(i,8,9) for i in range(3)],range(8))==Fraction(8,27),'attainment')
    return p


def profile(seed,k):
    r=Random(seed)
    groups=[r.sample(range(10),3) for _ in range(3)]
    sign=(int(k=='Flip') if k in ('Plain','Flip') else r.getrandbits(1))
    return groups,sign


def answer(groups,k,word,route):
    if k in ('Plain','Flip'):
        return word[0]&1 if word else 0
    permit=groups[0 if k=='Solo' else route]
    first=next((q for q in word if q//2 in permit),None)
    if first is None:
        return 0
    if k=='Revise':
        first=next(q for q in reversed(word) if (q>>1)==(first>>1))
    return first&1


def readings(seed,k,site,words):
    group,flip=site
    r=Random(seed+300000)
    check(len(words)<=32 and words[0]==[] and all(len(w)<=8 and
          all(type(t) is int and 0<=t<20 for t in w) for w in words),'paid words')
    return [flip^answer(group,k,w,r.randrange(3)) for w in words]


def held(seed,k,site):
    r=Random(seed+800000)
    goals=[[r.randrange(20) for _ in range(12+r.randrange(7))] for _ in range(128)]
    groups,flip=site
    return goals,[2*sum(flip^answer(groups,k,w,j) for j in range(3)) for w in goals]


def tariff(x):
    n=len(x)
    events=sum(map(len,x))
    return dict(offers=events,fields=2*events,resets=n,requests=n,actions=events+2*n)


def grade(record,x,y,goals,target):
    ticks,_,_=vm.decode(record,tuple(map(tuple,x+goals)))
    pred=[(6-v if y[0] else v) for v in ticks[len(x):]]
    delta=[abs(v-t) for v,t in zip(pred,target,strict=True)]
    check(len(delta)==128,'test size')
    ss=sum(v*v for v in delta)
    return dict(sha=record['sha'],values=ticks,head=y[0],pred=pred,hits=sum(d<2 for d in delta),
                ss=ss,quality=1-ss/4608)


def joint_floor(first,second):
    # Targets are represented by even integers in sixths. Their midpoint
    # is feasible as a readout but need not be achievable by a given graph.
    check(all(t%2==0 for t in first+second),'exact midpoint')
    return sum(((s-t)//2)**2 for s,t in zip(first,second,strict=True))


def expense(record):
    h.p.admissible(record)
    check(record['cpu']<=15 and record['kib']<=4*1024**2,'resource violation')


def schedule():
    r=Random(318719)
    x=[[]]+[[2*a+1] for a in r.sample(range(10),10)]
    for _ in range(13):
        selected=r.sample(range(10),8)
        x.append([a*2+r.randrange(2) for a in selected])
    x.extend([2*a,2*a+1] for a in r.sample(range(10),8))
    return x


def tapes(g,k):
    profile0=profile(g,k)
    actual=schedule()
    words={'actual':actual,'neutral':actual[:16]+[[] for _ in range(16)],
           'muted':actual[:24]+[[] for _ in range(8)],
           'changed':actual[:24]+[w[::-1] for w in actual[24:]]}
    rows={key:dict(x=x,y=readings(g,k,profile0,x),bill=tariff(x),new=32) for key,x in words.items()}
    rows['replay']=dict(x=actual[:16]*2,y=rows['actual']['y'][:16]*2,bill=tariff([]),
                        new=0,reused=32)
    return rows


def projection(plan,model,vocabulary,g,q,target,bill):
    d.replay(plan,g,q,target,bill)
    check(model['terms']==[list(vocabulary[t]) for t in plan['v']] and
          model['w']==plan['w'],'selected program')


def learned(w,t):
    indices=h.assignments(w)['live'][1]
    opts=[0]+[120*i+j for i in indices for j in range(1,121)]
    return opts,[h.TAB[j] for j in opts],t[np.ix_(opts,opts)]


def earned(call,post,menu,g,bill):
    indices,terms,pairs=menu
    vec=(post@g)[0]
    projection(call['plan'],call['model'],terms,pairs,vec[indices],float(vec@post[0]),bill)


def public(call,x,y,k,bill):
    z=np.stack([h.decode(tuple(w)) for w in x])
    m,meta=d.conventional(z,y)
    check(meta==call['belief'],'conventional')
    q=m@k[d.ALT]
    terms=[(r,j) for r in (9,25) for j in range(1024)]
    projection(call['plan'],call['model'],terms,k,q,float(m@q[d.ALT]),bill)


def replay(w,x,calls,g,bill):
    menu=learned(w,g)
    old=None
    # Input only the paid prefix at each event. Cached posteriors recover
    # identical branch inputs without accumulating them as extra prices.
    states={}
    for tag,row in x.items():
        queries,replies=row['x'],row['y']
        previous=None
        for index,arm in enumerate(('first',tag+'24',tag)):
            obj=calls[arm]
            begin,cap=((0,16),(16,24),(24,32))[index]
            check(len(obj['events'])==cap-begin and obj['sha']==sha([queries[:cap],replies[:cap]]),
                  'prefix lock')
            for i,ev in enumerate(obj['events'],start=begin):
                prefix=queries[:i+1]
                labels=replies[:i+1]
                current=h.decode(tuple(queries[i]))
                key=sha([prefix,labels])
                check((ev['n'],ev['word'],ev['receipt'],ev['responses'],ev['prefix'])==
                      (i,queries[i],replies[i],sha(current[1:].tobytes()),key),'event order')
                pred=np.full(4,.5) if i==0 else previous[:,current!=labels[0]].sum(axis=1)
                h.close(pred,ev['prob'],'causal forecast')
                if key not in states:
                    z=np.stack([h.decode(tuple(q)) for q in prefix])
                    states[key]=h.condition(z,labels,w)
                evidence,rule,previous=states[key]
                h.close(evidence,ev['evidence'],'likelihood')
                h.close(rule,ev['weights'],'rule changes')
                check(sha(previous.tobytes())==ev['mass'],'posterior positions')
            check(sha(previous.tobytes())==obj['state'],'state')
            if index>0 or tag=='actual':
                earned(obj,previous,menu,g,bill)
                bill.update(events=cap-begin)
                if tag=='actual' and cap==32:
                    old=previous
    earned(calls['fresh'],old,menu,g,bill)
    check(calls['fresh']['model']==calls['actual']['model'] and
          calls['fresh']['plan']==calls['actual']['plan'],'fresh parity')
    check(calls['neutral']['model']==calls['first']['model'],'empty feedback')
    for name in ('muted24','changed24'):
        check(all(calls[name][field]==calls['actual24'][field]
                  for field in ('model','events','state','sha','plan')),'premature evidence')
    for tag in x:
        check(calls[tag+'24']['cost']==calls[tag]['cost'],'copied clock')
    bill.update(unique_within_site=len(states))


def summarize(rows):
    # Scores are paired in group order and likewise in practice histories.
    def entry(score):
        values=np.array(score)
        check(len(score)==8,'history groups')
        return dict(ss=score,mean_q=float(1-values.mean()/4608),
                    clusters=(1-values.reshape(2,4).mean(axis=0)/4608).tolist())
    return {k:{arm:entry(scores) for arm,scores in byarm.items()} for k,byarm in rows.items()}


def late():
    raw=(ROOT/'learning.json').read_bytes()
    learning=json.loads(raw)
    source,records=h.read('late','tests')
    grade_source,grades=h.read('grade-late','tests')
    g,_=h.verify_gram()
    kgram,_=d.public_gram()
    plans=Counter()
    bought=Counter()
    first=Counter()
    statistics={}
    arms=['first','actual24','actual','fresh','broad','neutral24','neutral','changed24',
          'changed','muted24','muted','replay24','replay','frozen']
    summary={k:{arm:[] for arm in arms} for k in h.MECHANISMS}
    for row,judged in zip(records,grades,strict=True):
        seed,law=row['g'],row['k']
        hnum=(seed-593400)%4
        check(row['h']==hnum,'practice assignment')
        w=h.weights(learning,hnum)
        history=tapes(seed,law)
        check(history==row['tapes'],'sensor and bills')
        for tag,t in history.items():
            bought.update(t['bill'])
            bought.update(replayed=t.get('reused',0))
        check(set(judged['rows'])==set(arms) and set(row['calls'])==set(arms)-{'frozen'},'arms')
        calls=row['calls']
        y=history['actual']['y']
        x=history['actual']['x']
        check(judged['positive']==[i+1 for i in range(24,32) if y[i]!=y[0]],'positive cohort')
        replay(w,history,calls,g,plans)
        public(calls['broad'],x,y,kgram,plans)
        expense(row['cost'])
        expense(row['solver'])
        h.p.admissible(judged['cost'])
        goals,target=held(seed,law,profile(seed,law))
        for tag in arms:
            name='first' if tag=='frozen' else tag
            cap=16 if tag=='first' else (24 if tag.endswith('24') else 32)
            obj=calls[name]
            expense(obj['cost'])
            order=history.get(tag.removesuffix('24'),history['actual'])
            q,z=order['x'][:cap],order['y'][:cap]
            if tag!='frozen':
                check(obj['sha']==sha([q,z]),'fit identity')
            result=grade(obj['model'],q,z,goals,target)
            result.update(eligible=True,credit=result['quality'])
            check(result==judged['rows'][tag],'fresh grade')
            summary[law][tag].append(result['ss'])
            plans.update(grade_events=1,held_outputs=128)
        if law=='Choose':
            check(not judged['positive'],'impossible response')
            twin=(history,calls,target)
        if law=='Revise':
            observations,decision,alt=twin
            check(observations['actual']['y'][:24]==y[:24],'twins')
            pairs=['first','actual24','replay','neutral','muted']
            if not judged['positive']:
                pairs.extend(['actual','fresh','broad'])
            for a in pairs:
                check(calls[a]['model']==decision[a]['model'],'joint ambiguity')
            options=[u[0]//2 for u in x[24:]]
            bound=miss(profile(seed,law)[0],options)
            low=joint_floor(alt,target)
            check(summary['Revise']['actual24'][-1]+summary['Choose']['actual24'][-1]>=2*low,
                  'common score bound')
            first[repr(judged['positive'][0]) if judged['positive'] else 'none']+=1
            statistics[seed]=dict(positive=judged['positive'],miss=str(bound),paired_ss_floor=low)
    return dict(archives=[source,grade_source],learning=sha(raw),bills=bought,checks=plans,
                scores=summarize(summary),population_miss=str(population_miss()),first=first,
                groups=statistics)


def packet(graph):
    raw=vm.build(graph['terms'],graph['w'])
    check(raw==graph['raw'].encode() and sha(raw)==graph['sha'],'donor graph')
    count=Counter()
    for term,weight in zip(graph['terms'],graph['w'],strict=True):
        r,m=term
        if term==[9,1023]:
            continue
        check(r in (9,25) and m.bit_count()==3,'dynamic source')
        if weight:
            count[r]+=weight
    return min(count,key=lambda r:(-count[r],r)) if count else 255


def recipient(seed,kind):
    groups,sign=profile(seed+108000,kind)
    if kind in CHANGED:
        sign=1-profile(seed,kind)[1]
    return [[(i+3)%10 for i in row] for row in groups],sign


def transport(code,record,x,y,g,checks):
    check(record['packet']==code and record['sha']==sha([x,y]),'packet and tape')
    prior=np.ones(25)
    if code!=255:
        index=1+2*h.p.rules().index(code)
        prior[index]=prior[index+1]=12.
    prior/=prior.sum()
    check(record['prior']==[prior.tolist()],'prior weight')
    z=np.stack([h.decode(tuple(q)) for q in x])
    check(np.array_equal(z[:,241:361],z[:,721:841]),'singleton twin')
    _,rule,m=h.condition(z,y,np.tile(prior,(4,1)))
    h.close(rule[:1],record['law'],'retrieval')
    q=g@m[0]
    model=record['model']
    projection(record['plan'],model,h.TAB,g,q,float(q@m[0]),checks)
    used=sum(n for a,n in zip(model['terms'],model['w'],strict=True)
             if a[0]==code and a!=[9,1023])
    check(record['weight']==used,'surviving mass')
    return used


def transplant():
    path,distilled=h.read('distill','challenge')
    programs={(row['g'],row['k']):row['caps']['16']['models']['weighted'] for row in distilled}
    g,_=h.verify_gram()
    transfers,rows=h.read('recipient','tests')
    targets,reported=h.read('grade-recipient','tests')
    packets={}
    cases={}
    summary={}
    work=Counter()
    bills=Counter()
    controls=Counter()
    for row,evaluation in zip(rows,reported,strict=True):
        seed,k=row['g'],row['k']
        donor='Revise' if k=='Revise' else 'Choose'
        opposite=next(a for a in CHANGED if a!=donor)
        one,another=programs[seed,donor],programs[seed,opposite]
        code,other=packet(one),packet(another)
        check([row[q] for q in ('donor','source','alternative','bytes','recipient')]==
              [donor,one['sha'],another['sha'],1,seed+108000],'sender')
        check(code in (9,25,255) and other in (9,25,255),'one byte')
        packets[seed]=[packet(programs[seed,a]) for a in CHANGED]
        codes=dict(intact=code,restore=code,misleading=other,wrong=code^16 if code!=255 else 255,
                   deleted=255,none=255)
        x=schedule()[:8]
        site=recipient(seed,k)
        y=readings(seed+108000,k,site,x)
        check(row['tape']==dict(x=x,y=y,bill=tariff(x)) and
              set(codes)==set(evaluation['rows'])==set(row['fits']),'purchase')
        bills.update(tariff(x))
        for key in ('cost','send','mislead'):
            expense(row[key])
        h.p.admissible(evaluation['cost'])
        goals,target=held(seed+108000,k,site)
        by_code={}
        state={}
        sums=summary.setdefault(k,{tag:[] for tag in codes})
        for tag,q in codes.items():
            fitting=row['fits'][tag]
            record=fitting['record']
            expense(fitting['cost'])
            used=transport(q,record,x,y,g,work)
            result=grade(record['model'],x,y,goals,target)
            result.update(eligible=True,credit=result['quality'])
            check(evaluation['rows'][tag]==result,'recipient score')
            if q in by_code:
                check(by_code[q]==(record,result),'packet isolation')
            by_code[q]=(record,result)
            sums[tag].append(result['ss'])
            state[tag]=dict(weight=used,ss=result['ss'],sha=result['sha'])
            work.update(grades=1,held_outputs=128)
        controls.update(same_packet=int(code==other),nulls=int(code==255),
                        transmission_slots=1,receivers_using_match=int(state['intact']['weight']>0))
        if k not in CHANGED:
            continue
        if k=='Choose':
            sibling=(site,y,target,by_code)
        else:
            old,answers,truth,reference=sibling
            check((old,answers)==(site,y) and set(reference)==set(by_code),'paired recipient')
            for q in by_code:
                r,a=reference[q]
                z,b=by_code[q]
                check(r==z and a['pred']==b['pred'],'identical packet inference')
                check(a['ss']+b['ss']>=2*joint_floor(truth,target),'joint limit')
            cases[seed]['paired_ss_floor']=joint_floor(truth,target)
        cases.setdefault(seed,{})[k]=state
    effects={}
    for k,data in summary.items():
        effects[k]={}
        for tag in ('intact','wrong','misleading'):
            diff=[a-b for a,b in zip(data['none'],data[tag])]
            effects[k][tag]=dict(gain_ss=sum(diff),help=sum(v>0 for v in diff),
                                  harm=sum(v<0 for v in diff),tie=diff.count(0))
    return dict(archives=[path,transfers,targets],packets=packets,checks=work,observations=bills,
                controls=controls,cases=cases,scores=summarize(summary),effects_vs_null=effects)


if __name__=='__main__':
    fn={'late':late,'transfer':transplant}[sys.argv[1]]
    print(canonical(fn()).decode())
