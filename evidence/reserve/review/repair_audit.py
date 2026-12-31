"""Read back paid reservation edits, branch evidence, chronological selection and scoring."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import json
from pathlib import Path
from random import Random

import numpy as np
from reserve.review import bench_records as rec,bench_search as old,bench_vm as vm,guided_bank as guide

h,check,same,lock=rec.h,rec.check,rec.same,rec.digest
EDIT={'intact':'intact','merge':'propagate','sham':'sham','restore':'intact','spare':'spare'}
TAGS=('actual','paired','repeat','idle')
FIELDS=('prefix','candidate','complete','forecast','guide','bank','prior','best','original',
        'main','switched','law')


def flatten(rows):
    return b''.join(map(bytes,rows))


def signature(row):
    return lock(row['raw'].encode())


def fee(*items):
    return dict(cpu=sum(v['cpu'] for v in items),wall=sum(v['wall'] for v in items),
                kib=max(v['kib'] for v in items))


def budget(n):
    return dict(actions=n*16,tokens=n*14,resets=n,replies=n*14,orders=n)


def chosen_edit(law,tag):
    if law=='single' or (tag=='spare' and law!='fill'):
        return 'intact'
    return EDIT[tag]


def altered(x,m,edit):
    """Separate scalar recurrence for the two ablations."""
    law,jobs=m
    if edit in ('intact','sham'):
        return h.evaluate(x,m)
    values=bytearray()
    for w in x:
        labels=list(range(10))
        for j in w:
            if j==0:
                values.append(0)
                continue
            left,right=jobs[j-1]
            a,b=labels[left],labels[right]
            fits=(a!=b) if law=='reserve' else min(a,b)<10
            values.append(fits)
            if fits:
                new=a%10
                if law=='fill' and edit!='spare' and (a==b or a>=10 or b>=10):
                    new+=10
                if edit=='propagate':
                    labels[left]=labels[right]=new
                else:
                    labels=[new if t in (a,b) else t for t in labels]
    return bytes(values)


def prove(model):
    m=vm.released(model['kind'],model['jobs'])
    cost=vm.prove(model['raw'],m,model['edit'])
    same([model['nodes'],model['cells'],model['units']],
         [cost['nodes'],cost['cells'],cost['charge']],'hardware')
    return m


def decoded(raw,law):
    instructions=vm.Interpreter(raw).instructions
    columns=[values.tolist()[1:] for op,args in instructions if op=='gather'
             for i,values in (args,) if instructions[i][0]=='input']
    m=vm.released(law,[list(v) for v in zip(*columns,strict=True)])
    vm.prove(raw,m,'intact')
    return m


def differences(x,y):
    return sum(a!=b for a,b in zip(x,y,strict=True))


def fresh(before,observed):
    differential=[0,0]
    for label,reply in zip(before,observed,strict=True):
        differential[label]+=2*reply-1
    return [int(differential[0]>0),int(differential[1]>=0)]


def metrics(raw,paid,observed,z,target,ok):
    check(len(z)==len(target)==3072,'held dimensions')
    head=fresh(paid,observed)
    translated=lambda bits:bytes(head[q] for q in bits)
    prediction=translated(z)
    confusion=[[0,0],[0,0]]
    for a,b in zip(z,target,strict=True):
        confusion[a][b]+=1
    left=differences(prediction[:1536],target[:1536])
    right=differences(prediction[1536:],target[1536:])
    scale=int(ok)
    row=dict(head=head,train_wrong=differences(translated(paid),observed),ok=ok,
           q=scale*(3072-left-right)/3072,inverse=scale*(left+right)/3072,
           full=scale*(1536-left)/1536,subset=scale*(1536-right)/1536,
           train=lock(paid),goal=lock(z),prediction=lock(prediction),
           confusion=confusion,artifact=lock(raw.encode()),unavoidable=sum(map(min,confusion)))
    return row,prediction


def vm_bits(row,words):
    bits=vm.execute(row['raw'],tuple(map(tuple,words)))
    check(bits==altered(words,vm.released(row['kind'],row['jobs']),row['edit']),'model and VM')
    return bits


def read_grade(tape,target,row,saved,cold,meters):
    prove(row)
    eligible=rec.eligible(tape['cost'],10) and rec.eligible(row['cost'],5)
    paid=vm_bits(row,tape['x'])
    z=vm_bits(row,target['x'])
    check(set(saved)==({'32'} if cold else {'16','32'}),'grading caps')
    results={}
    for cap,stored in saved.items():
        n=14*int(cap)
        values,forecast=metrics(row['raw'],paid[:n],flatten(tape['y'])[:n],
                                z,flatten(target['y']),eligible)
        same(values,{k:v for k,v in stored.items() if k!='cost'},'grade')
        meters['judge'].append(stored['cost'])
        results[cap]=(values,forecast,paid[:n],z)
    return results


def cuts(root,held):
    names=('tapes-two','joint-two','go-joint-two','cuts-two','graded-cuts-two')
    data={k:rec.read(root,k) for k in names}
    totals=Counter()
    outcomes=defaultdict(lambda:defaultdict(Counter))
    bills=defaultdict(list)
    seen=defaultdict(dict)
    for key in h.KEYS:
        tape,base,original,fitted,scored=[data[k][key] for k in names]
        rec.history(tape,'two',seen[key[0]])
        bills['orders'].append(tape['cost'])
        totals.update(actions=tape['prices']['32']['actions'])
        check(len({r['sha'] for r in (tape,base,original,fitted,scored)})==1,'Two prefix')
        anchor=base['arms']['joint']
        bills['fit'].append(anchor['fit'])
        rec.timing([anchor['parent_cost'],anchor['repair'],anchor['emission'],anchor['cost']])
        same(fee(anchor['parent_cost'],anchor['repair']),anchor['fit'],'charged search')
        same(fee(anchor['fit'],anchor['emission']),anchor['cost'],'original graph cost')
        ref=read_grade(tape,held[key],anchor,original['arms']['joint'],False,bills)
        check(set(fitted['arms'])==set(scored['arms'])==set(EDIT),'all cuts')
        for label,row in fitted['arms'].items():
            law=anchor['kind']
            effect=chosen_edit(law,label)
            same([row['kind'],row['jobs'],row['edit']],[law,anchor['jobs'],effect],
                 'unchanged job assignments')
            check((anchor['raw']==row['raw'])==(effect=='intact'),'code effect')
            if label=='sham':
                check(all(row[k]==anchor[k] for k in ('nodes','cells','units')),'sham resources')
            same(row['fit'],anchor['fit'],'reuse')
            same(row['cost'],fee(anchor['fit'],row['emission']),'cut cost')
            bills['emit'].append(row['emission'])
            bills['path'].append(row['cost'])
            results=read_grade(tape,held[key],row,scored['arms'][label],False,bills)
            totals.update(graphs=1,changed=int(effect!='intact'))
            for clock,(grade,pred,paid,goal) in results.items():
                basegrade,basepred,basepaid,basegoal=ref[clock]
                if effect in ('intact','sham'):
                    check((paid,pred,goal,grade['head'])==
                          (basepaid,basepred,basegoal,basegrade['head']),'null intervention')
                totals.update(grades=1,held=len(goal),paid=len(paid),ineligible=int(not grade['ok']))
                table=outcomes[key[1]][label+'-'+clock]
                loss=round(3072*(basegrade['q']-grade['q']))
                table.update(hits=round(3072*grade['q']),paid_errors=grade['train_wrong'],
                    lost_hits=loss,changed_paid=differences(paid,basepaid),
                    changed_held=differences(goal,basegoal),changed_predictions=differences(basepred,pred),
                    heads=int(basegrade['head']!=grade['head']),lower=int(loss>0),higher=int(loss<0))
    return dict(archives={k:lock(list(table.values())) for k,table in data.items()},
        totals=totals,costs={k:rec.timing(v) for k,v in bills.items()},outcomes=outcomes)


@lru_cache(None)
def delayed(g):
    random=Random(9721031+g-h.GROUPS[0])
    x=h.OPEN.copy()
    while len(x)<24+g-h.GROUPS[0]:
        a=random.randrange(24)+1
        b=a
        while b==a:
            b=random.randrange(24)+1
        if (a-b)%10:
            x.append([a,b]+[0]*12)
    while len(x)<32:
        a=random.randrange(14)+1
        unused=[i for i in range(1,25) if i not in (a,a+10)]
        word=[a,a,a+10]
        for _ in range(11):
            j=random.randrange(len(unused))
            word.append(unused[j])
            unused[j]=unused[-1]
            unused.pop()
        x.append(word)
    return x


def forks(t,c,seen):
    g,k=t['g'],t['k']
    x,y=t['x'],t['y']
    same(x,delayed(g),'late schedule')
    rec.history(t,'late',seen)
    check(all(item['work']=={} for item in t['log']),'no adaptive calls')
    origin,sign=h.world(g,k)
    peer={'Fill':'Reserve','Reserve':'Fill'}.get(k,k)
    alternate,flip=h.world(g,peer)
    neutral=[[0]*14 for _ in range(16)]
    verify=lambda words,m,sign:h.display(h.evaluate(words,m),sign)
    check(flatten(c['neutral'])==verify(neutral,origin,sign),'neutral')
    check(flatten(y[:24]+c['twin'])==verify(x,alternate,flip),'counterfactual')
    same(c['bill'],dict(replay=budget(0),neutral=budget(16),twin=budget(8)),'branch charges')
    if k in ('Fill','Reserve'):
        onset=g-h.GROUPS[0]+24
        check(y[:onset]==(y[:24]+c['twin'])[:onset] and
              all(bits[:3]==[sign^1,sign^(k=='Fill'),sign^1] for bits in y[onset:]),
              'policy revelation')
    return dict(actual=(x,y),paired=(x,y[:24]+c['twin']),repeat=(x[:16]*2,y[:16]*2),
                idle=(x[:16]+neutral,y[:16]+c['neutral']))


def event_key(event):
    return {k:event[k] for k in FIELDS}


def contents(base,stage,raws,evidence,weights,g):
    x,y=evidence
    prior,net=weights[g-388700,'real',12]
    check(stage['prior']==prior and stage['prefix']==lock([x,y]),'ordered input and prior')
    if net is not None:
        estimates=guide.logits(guide.facts(x,y),net,2)
        p=np.clip(estimates-np.mean(estimates[np.triu_indices(24,1)]),-2.5,2.5)
        np.fill_diagonal(p,0.)
        check(stage['forecast']==lock(estimates.tobytes()) and stage['guide']==lock(p.tobytes()),
              'checkpoint and guidance')
    raw=raws[stage['candidate']]
    check(lock(raw.encode())==stage['candidate'],'candidate code')
    prog=decoded(raw,stage['law'])
    points=h.evaluate(x,prog)
    check(vm.execute(raw,tuple(map(tuple,x)))==points,'proposal and VM')
    expected=h.display(flatten(y),y[0][0])
    wrong=differences(points,expected)
    quality=wrong if prog[0]=='single' else old.objective(prog,old.observations(x,y))
    check(quality==stage['best']<=stage['original'] and 0<=stage['main']<72 and
          (quality==0)==(wrong==0),'proposal rank')
    for name in ('complete','bank'):
        check(len(stage[name])==64 and bytes.fromhex(stage[name]).hex()==stage[name],'digest shape')
    if prog[0]=='single':
        check(stage['switched']==0 and stage['best']==stage['original'],'singleton proposal')
    sig=(stage['prefix'],prior)
    same(base.setdefault(sig,event_key(stage)),event_key(stage),'deterministic proposal')
    return wrong


def selection(stage,previous,paid,wrong):
    change=wrong<paid
    pick=stage['candidate'] if change else previous
    expected=dict(earlier=previous,incumbent=paid,proposed=wrong,replaced=change,
                  choice=pick,loss=min(paid,wrong))
    same({k:stage[k] for k in expected},expected,'strict adoption')
    return pick


def traces(key,t,c,arms,extra,parts,weights,unique,stats,clock):
    g,k=key
    x,y=t['x'],t['y']
    table=c['trace']
    check(set(table)=={'16','rebuild',*TAGS},'trace labels')
    check(set(arms)=={'frozen','suppress-cold','rebuild-cold',*(a+'-cold' for a in TAGS)},
          'reopened arms')
    raw={signature(m):m['raw'] for m in arms.values()}
    missing={v['candidate'] for name in TAGS for v in table[name]}-set(raw)
    check(extra['actions']==0 and missing==set(extra['nodes']),'unretained candidate census')
    raw.update(extra['nodes'])
    clock['rejected'].append(extra['cost'])
    first=arms['frozen']
    before=signature(first)
    early=contents(unique,table['16'],raw,(x[:16],y[:16]),weights,g)
    check(table['16']['candidate']==before,'frozen proposal')
    decoded_bits=h.display(vm_bits(first,x),y[0][0])
    onset=next((list(divmod(i,14)) for i,(u,v) in enumerate(zip(decoded_bits,flatten(y))) if u!=v),None)
    same(c['first'],onset,'first contradiction')
    if k in ('Reserve','Fill'):
        same(onset,[24+g-388700,1 if k=='Fill' else 2],'scheduled late difference')
    check(early==differences(decoded_bits[:224],flatten(y[:16])),'freeze errors')
    clock['first-fit'].append(first['cost'])
    stats.update(offers=1,extras=len(missing))
    for branch,(orders,replies) in parts.items():
        prior=before
        total=first['cost']
        for n,event in zip((24,32),table[branch],strict=True):
            check(event['n']==n,'stage')
            inputs=orders[:n],replies[:n]
            wrong=contents(unique,event,raw,inputs,weights,g)
            incumbent=vm.execute(raw[prior],tuple(map(tuple,orders[:n])))
            paid=differences(h.display(incumbent,replies[0][0]),flatten(replies[:n]))
            choice=selection(event,prior,paid,wrong)
            total=fee(total,event['cost'])
            clock['comparison'].append(event['cost'])
            if n==32 or branch=='actual':
                recorded=arms[branch+'-cold' if n==32 else 'suppress-cold']
                same(recorded['cost'],total,'cumulative reopening cost')
                check(recorded['raw']==raw[choice],'reopened execution')
            stats.update(offers=1,updates=1,chosen=int(choice!=prior),
                         proposals_changed=int(prior!=event['candidate']),
                         ties=int(paid==wrong),worse=int(paid<wrong),
                         restored_rejects=int(event['candidate'] in missing))
            prior=choice
    new=table['rebuild']
    contents(unique,new,raw,(x,y),weights,g)
    same(event_key(new),event_key(table['actual'][1]),'fresh proposal')
    check(new['candidate']==signature(arms['rebuild-cold']),'fresh deployment')
    clock['fresh'].append(arms['rebuild-cold']['cost'])
    stats.update(offers=1)
    for step in (0,1):
        for name in ('forecast','guide'):
            check(table['idle'][step][name]==table['16'][name],'idle is zero evidence')
    same(event_key(table['actual'][0]),event_key(table['paired'][0]),'common state')
    return onset


def audit_arms(t,goal,decisions,grades,meters,counts,summary):
    key=t['k']
    blocks=decisions['arms']
    check(set(blocks)==set(grades['arms']) and t['sha']==decisions['sha']==grades['sha'],
          'common grading tape')
    results={}
    for name,row in blocks.items():
        check(row['edit']=='intact','untouched program')
        reports=read_grade(t,goal,row,grades['arms'][name],name.endswith('-cold'),meters)
        meters['paths'].append(row['cost'])
        counts['graphs']+=1
        for n,(grade,predicted,past,bits) in reports.items():
            hits=round(grade['q']*3072)
            stats=summary[key][name+'/'+n]
            stats.update(hits=hits,passed=int(grade['ok']),wrong_paid=grade['train_wrong'],
                         reached=int(hits>=.97*3072),wrong_policy=int(row['kind']!=
                            (key.lower() if key in ('Fill','Reserve') else 'single')))
            counts.update(grades=1,paid=len(past),held=len(bits),invalid=int(not grade['ok']))
            results[name,n]=hits,predicted
    return results


def late(root,held,weights):
    names=('tapes','twins','revision','revise','rejected','fit','grade','deep','longer')
    rows={a:rec.read(root,a+'-late') for a in names}
    unique,seen={},defaultdict(dict)
    counts,proposals=Counter(),Counter()
    billing=defaultdict(Counter)
    price=defaultdict(list)
    digests={k:lock(list(data.values())) for k,data in rows.items()}
    onsets=defaultdict(list)
    totals=defaultdict(lambda:defaultdict(Counter))
    changes=defaultdict(Counter)
    sample=[]
    for case in h.KEYS:
        g,k=case
        tape,clones,fit,scores,extras,search,graded,deep,longer=[rows[q][case] for q in names]
        parts=forks(tape,clones,seen[g])
        billing['actual'].update(tape['prices']['32'])
        for name,row in clones['bill'].items():
            billing[name].update(row)
        price['paid'].append(tape['cost'])
        price['fork'].append(clones['cost'])
        onsets[k].append(traces(case,tape,fit,fit['arms'],extras,parts,weights,unique,proposals,price))
        results=audit_arms(tape,held[case],fit,scores,price,counts,totals)
        peer={'Reserve':'Fill','Fill':'Reserve'}.get(k,k)
        alternative=rows['revision'][g,peer]
        same(fit['arms']['paired-cold']['raw'],alternative['arms']['actual-cold']['raw'],
             'twin terminal selection')
        for stage in (0,1):
            u,v=fit['trace']['paired'][stage],alternative['trace']['actual'][stage]
            same({a:b for a,b in u.items() if a!='cost'},
                 {a:b for a,b in v.items() if a!='cost'},'twin re-execution')
        real=fit['trace']['actual'][1]
        actual=fit['arms']['actual-cold']
        frozen=fit['arms']['frozen']
        same(actual['raw'],fit['arms']['rebuild-cold']['raw'],'fresh identity')
        for name in ('repeat','idle'):
            same(fit['arms'][name+'-cold']['raw'],frozen['raw'],'no new evidence')
        if k in ('Reserve','Fill'):
            check(actual['raw']!=frozen['raw']==fit['arms']['suppress-cold']['raw'],
                  'last-block adoption')
            check(real['forecast']!=fit['trace']['paired'][1]['forecast'],'distinct forecasts')
        for branch in TAGS:
            first,other=fit['trace'][branch]
            group=changes[k+'-'+branch]
            actual=results['actual-cold','32']
            control=results[branch+'-cold','32']
            group.update(early=int(first['replaced']),late=int(other['replaced']),
                         forecast=int(real['forecast']!=other['forecast']),
                         guide=int(real['guide']!=other['guide']),bank=int(real['bank']!=other['bank']),
                         candidate=int(real['candidate']!=other['candidate']),
                         decision=int(real['choice']!=other['choice']),
                         predicted=differences(actual[1],control[1]),loss=actual[0]-control[0])
        for f,j,names2 in ((search,graded,('rival','first')),(deep,longer,('deep','best'))):
            check(set(f['arms'])=={k+s for k in names2 for s in ('','-cold')},'conventional labels')
            for n,sfx in ((16,''),(32,'-cold')):
                v,q=[f['arms'][label+sfx] for label in names2]
                same(v['work'],q['work'],'conventional search sharing')
                same(v['fit'],q['fit'],'conventional fit sharing')
                same(v['work']['first'],dict(kind=q['kind'],jobs=q['jobs']),'first output')
                old.calls(tape,n,v['work'],False,vm.released(v['kind'],v['jobs']),f is deep)
                price['cold-fit'].append(v['fit'])
                for m in (v,q):
                    same(m['cost'],fee(m['fit'],m['emission']),'conventional emission price')
                    price['cold-emit'].append(m['emission'])
            results.update(audit_arms(tape,held[case],f,j,price,counts,totals))
        if k in ('Reserve','Fill','Route'):
            ref=results['actual-cold','32'][0]
            sample.append([g,k]+[ref-results[j,'32'][0] for j in ('frozen','suppress-cold',
                          'paired-cold','repeat-cold','idle-cold','rebuild-cold','rival-cold','deep-cold')])
    return dict(archives=digests,counts=counts,trace=proposals,prefixes=len(unique),bills=billing,
                onsets=onsets,measurements={k:rec.timing(v) for k,v in price.items()},
                results=totals,changes=changes,contrasts=sample)


def audit(root,cache):
    goals,ledger=rec.cases(root)
    return dict(goals=ledger['sha'],numeric=cache is not None,cuts=cuts(root,goals),
                late=late(root,goals,guide.states(root,cache)))


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--root',type=Path,default=Path('reserve'))
    args.add_argument('--frozen',type=Path)
    a=args.parse_args()
    print(rec.canonical(audit(a.root,a.frozen)).decode())
