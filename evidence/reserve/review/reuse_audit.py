"""Read sender graphs, replay public slot binding, challenge the short gate."""
from collections import Counter
from functools import lru_cache
from random import Random
import json
from reserve.review import bench_vm as vm, bench_records as r, bench_check as scorer
from reserve.review import practice_audit as p

h,check,digest,ROOT=r.h,r.check,r.digest,p.ROOT
GROUPS=tuple(i+1000 for i in h.GROUPS)
KEYS=tuple((g,k) for g in GROUPS for k in h.CASES)
SOURCES={'learned':('joint-two','joint','two'),'first':('fit-two','first','two'),
         'deep':('deep-rival','deep','rival')}
# Committed sender bytecode with role payloads stripped to the idle sentinels.
SKELETON={'single':'243dd997e9d732ee6be74efcf4ea4c3434d0f78ac532f7d5392c5225e3666261',
          'reserve':'928640ca8a3df42a79663595dc15f28333f512d584afcd9a3b8db0ac1645906c',
          'fill':'dcdc98620faa0ba35a70b6b04c74ed5cf7be323305af7b3b697ccde140959f0b'}


def records(stem):
    rows=p.read(ROOT/(stem+'.json.gz'))
    check(tuple((item['g'],item['k']) for item in rows)==KEYS,'recipient coverage')
    return dict(zip(KEYS,rows))


@lru_cache(maxsize=1024)
def extract(raw):
    graph=json.loads(raw)
    check(r.canonical(graph).decode()==raw,'canonical program')
    columns=[]
    for op in graph['nodes']:
        if op[:2]==['gather',0]:
            check(len(op)==3 and len(op[2])==25,'role column')
            columns.append(op[2][1:])
            op[2]=op[2][:1]
    code=digest(graph)
    check(code in SKELETON.values(),'noncanonical code outside role operands')
    law=next(k for k,v in SKELETON.items() if v==code)
    rows=[list(t) for t in zip(*columns,strict=True)]
    model=vm.released(law,rows)
    hw=vm.prove(raw,model)
    packet=bytes(v for row in rows for v in row)
    return model,packet,hw


def decode(arm):
    model,data,hw=extract(arm['raw'])
    r.same([arm['kind'],arm['jobs'],arm['edit']],list(model)+['intact'],'role operands')
    r.same([arm['nodes'],arm['cells'],arm['units']],
           [hw['nodes'],hw['cells'],hw['charge']],'graph size')
    return model,data


def packages():
    send=records('messages')
    packets={key:{} for key in KEYS}
    accounting={}
    for name,(stage,field,buyer) in SOURCES.items():
        source=r.read(ROOT,stage)
        evidence=r.read(ROOT,'tapes-'+buyer)
        charges=Counter()
        for key in KEYS:
            g,k=key
            a=(g-1000,k)
            tape=evidence[a]
            x,y=tape['x'],tape['y']
            check(source[a]['sha']==tape['sha']==digest([x,y]),'source tape')
            arm=source[a]['arms'][field]
            model,data=decode(arm)
            check(set(send[key]['packets'])==set(SOURCES),'source methods')
            packet=send[key]['packets'][name]
            p.telemetry(packet['cost'])
            r.same(packet,dict(size=len(data),data=data.hex(),discovery=arm['cost'],
                      buyer=tape['cost'],cost=packet['cost'],source=digest(arm['raw'].encode()),
                      prefix=digest([x[:16],y[:16]]),fee=p.bill(16)),'sender receipt')
            check(r.eligible(arm['cost'],5) and r.eligible(tape['cost'],10),'source limits')
            charges.update(messages=1,bytes=len(data),two_slots=int(len(data)==48))
            packets[key][name]=data
        accounting[name]=charges
    return packets,accounting


def derange(rng,n,start):
    while True:
        shift=[j+start-1 for j in p.choose(rng,n,n)]
        if all(i!=j for i,j in enumerate(shift,start)):
            return shift


def mapped(model,binding):
    rule,assignments=model
    return h.model(rule,[assignments[binding.index(i)] for i in h.CLASSES])


def recipient(g,k):
    old,display=h.world(g-1000,k)
    rng=Random(g)
    binding=derange(rng,24,1)
    benches=derange(rng,10,0)
    rule={'single':'single','reserve':'fill','fill':'reserve'}[old[0]]
    renamed=[sorted(benches[j] for j in item) for item in old[1]]
    return binding,mapped((rule,renamed),binding),1-display


def purchases():
    rng=Random(9860051)
    fixed=[1,1,2,2,3,3,4,4,5,6,7,8,9,10]
    return h.OPEN+[fixed,p.choose(rng,14,24),[v for j in p.choose(rng,7,24) for v in (j,j)],
                   [1+rng.randrange(24) for _ in range(14)]]


def examine(t,goal):
    binding,truth,flip=recipient(t['g'],t['k'])
    r.same([t['binding'],goal['binding']],[binding,binding],'binding')
    r.same(t['x'],purchases(),'physical questions')
    r.same(goal['x'],h.goals(t['g']),'fresh orders')
    check(t['sha']==digest([t['x'],t['y']]) and t['prices']==p.bill(6),'physical receipt')
    for record in (t,goal):
        p.telemetry(record['cost'])
    paid=h.display(h.evaluate(t['x'],truth),flip)
    r.same(t['y'],[list(paid[j:j+14]) for j in range(0,len(paid),14)],'answers')
    target=r.labels(goal,truth,flip,24)
    return truth,paid,target


def infer(packet,binding,display):
    check(len(packet) in (24,48) and max(packet)<10,'packet values')
    width=len(packet)//24
    mode=('single' if width==1 else ('fill' if display[2][1]^display[0][0] else 'reserve'))
    rows=[list(packet[i:i+width]) for i in range(0,len(packet),width)]
    return mapped(vm.released(mode,rows),binding)


def mistakes(model,t):
    expected=h.display(h.evaluate(t['x'][3:],model),t['y'][0][0])
    measured=b''.join(map(bytes,t['y'][3:]))
    return sum(a!=b for a,b in zip(expected,measured,strict=True))


def as_tuple(x):
    return tuple(map(tuple,x))


def simulate(arm,orders):
    model,_=decode(arm)
    coded=vm.execute(arm['raw'],as_tuple(orders))
    check(coded==h.evaluate(orders,model),'assignment replay')
    return coded


def cold(tag,arm,work,t):
    # Inputs to this audit are the precommitted native outputs. Recheck
    # their mapping, limits and paid consistency, without a second fit.
    model,_=decode(arm)
    n=3 if tag=='early' else 6
    x,y=t['x'][:n],t['y'][:n]
    sign=y[0][0]
    binding=t['binding']
    undo=[0]+[1+binding.index(i) for i in h.CLASSES]
    logical=[[undo[j] for j in w] for w in x]
    restored=h.model(model[0],[model[1][j-1] for j in binding])
    bits=simulate(arm,x)
    answer=b''.join(map(bytes,y))
    errors=sum(v^w^sign for v,w in zip(bits,answer,strict=True))
    check(bits==h.evaluate(logical,restored),'logical placement')
    check(work['prefix']==n and work['invert']==sign and work['paid_errors']==errors
          and 0<=work['choice_index']<work['retained']<=72 and
          (work['best']==0)==(errors==0),'cold log')
    check(work['passes_limit']==(96 if tag=='larger' else 64) and
          work['paths_limit']==(144 if tag=='larger' else 20),'schedule')
    first=work['first']
    first_model=vm.released(first['kind'],first['jobs'])
    if not work['choice_index']:
        check(first_model==restored,'first candidate')
    if work['best']==0:
        check(h.display(h.evaluate(logical,first_model),sign)==answer,'candidate consistency')
    modulo=('single',tuple((i%10,) for i in range(24)))
    exact=h.display(h.evaluate(logical,modulo),sign)==answer
    check(bool(work['modulo'])==exact and (not exact or modulo==restored),'modulo priority')
    stats=work['search']
    check(stats['coordinates']==24*stats['sweeps'] and
          stats['slots']==22*stats['coordinates'] and not stats['menu_frames'],'reported search')
    return errors


def check_grade(arm,t,goal,paid,target,expected):
    p.telemetry(arm['cost'])
    p.telemetry(expected['cost'])
    allowed=r.eligible(t['cost'],10) and r.eligible(arm['cost'],5)
    train=simulate(arm,t['x'])
    forecast=simulate(arm,goal['x'])
    computed=scorer.grade(arm['raw'],train,forecast,paid,target,allowed)
    scorer.verify(expected,computed)
    return round(computed['q']*3072)


def plus(*charges):
    return dict(cpu=sum(q['cpu'] for q in charges),wall=sum(q['wall'] for q in charges),
                kib=max(q['kib'] for q in charges))


def variants(payload,other):
    width=len(payload)//24
    check(len(payload)==len(other) and width in (1,2),'message width')
    rotated=bytes(payload[((i//width+7)%24)*width+(i%width)] for i in range(len(payload)))
    return dict(intact=payload,restored=payload,rotate=rotated,unrelated=other)


def compare(t,fit,key,packet,scratch,early):
    arms=fit['arms']
    uncond=arms[key+'-always']
    conditional=arms[key]
    m=infer(packet,t['binding'],t['y'])
    check(m==decode(uncond)[0],'rebinding')
    miss,before=[mistakes(model,t) for model in (m,early)]
    accepted=miss<before
    choice=fit['selection'][key]
    p.telemetry(choice['cost'])
    r.same(choice,dict(bytes=len(packet),packet=digest(packet),before=before,miss=miss,
                       adopt=accepted,cost=choice['cost']),'strict gate')
    bill=plus(fit['early']['cost'],arms['none']['cost'],choice['cost'])
    check(uncond['cost']==conditional['cost']==bill,'incremental fee')
    chosen=uncond if accepted else arms['none']
    check(decode(conditional)[0]==(m if accepted else scratch) and
          conditional['raw']==chosen['raw'],'gate result')
    return m,accepted,miss==before


def key_checks(t,goal,fit,result,messages,decoys):
    truth,paid,target=examine(t,goal)
    check(t['sha']==fit['sha']==result['sha'],'recipient tape')
    arms=fit['arms']
    names={m+'-'+v for m in SOURCES for v in ('intact','rotate','unrelated','restored')}
    check(set(fit['selection'])==names and set(result['arms'])==set(arms)==
          names|{k+'-always' for k in names}|{'none','deleted','longer'},'arm coverage')
    r.same(arms['deleted'],arms['none'],'no packet')
    for label,slot in [('early',fit['early']),('scratch',arms['none']),('larger',arms['longer'])]:
        cold(label,slot,fit['search'][label],t)
    scratch=decode(arms['none'])[0]
    early=decode(fit['early'])[0]
    scores={k:check_grade(v,t,goal,paid,target,result['arms'][k]) for k,v in arms.items()}
    none=scores['none']
    check(scores['deleted']==none,'deleted score')
    out={}
    for origin,msg in messages.items():
        expected=infer(msg,t['binding'],t['y'])
        for tag,packet in variants(msg,decoys[origin]).items():
            name=origin+'-'+tag
            m,taken,tie=compare(t,fit,name,packet,scratch,early)
            raw=scores[name+'-always']
            net=scores[name]
            check(net==(raw if taken else none),'score routing')
            if tag=='restored':
                for suffix in ('','-always'):
                    ref,redo=[origin+'-'+w+suffix for w in ('intact','restored')]
                    check(arms[ref]['raw']==arms[redo]['raw'] and scores[ref]==scores[redo],
                          'restored graph')
            out[name]=dict(adopt=taken,tie=tie,baseline=none,raw=raw,gated=net,deep=scores['longer'],
                           bytes_identical=msg==packet,behavior_identical=h.witness(m,expected) is None,
                           correct=h.witness(m,truth) is None)
    return out


def reduce(items):
    records=list(items)
    total=len(records)
    gated=[v['gated']-v['baseline'] for v in records]
    always=[v['raw']-v['baseline'] for v in records]
    def count(tag):
        return sum(v[tag] for v in records)
    def mean(vec):
        return sum(vec)/(3072*total)
    return dict(n=total,adopt=count('adopt'),ties=count('tie'),
        baseline=mean([v['baseline'] for v in records]),raw_gain=mean(always),gate_gain=mean(gated),
        gate_vs_deep=mean([v['gated']-v['deep'] for v in records]),
        correct=count('correct'),same_bytes=count('bytes_identical'),same_behavior=count('behavior_identical'),
        beneficial=sum(v>0 for v in gated),harmful=sum(v<0 for v in gated),
        harm_over_two_points=sum(v<-.02*3072 for v in gated),
        worst_harm=max(0,-min(gated))/3072,missed=sum(x>y for x,y in zip(always,gated)))


def restores(t,f,g,row):
    check(row['sha']==t['sha'] and row['actions']==0 and set(row['result'])==set(SOURCES),
          'restoration membership')
    total=0
    for name,result in row['result'].items():
        tag=name+'-restored'
        p.telemetry(result['cost'])
        check(r.eligible(result['cost'],5) and r.eligible(t['cost'],10),'restoration limits')
        r.same(result['audit'],{k:v for k,v in f['selection'][tag].items() if k!='cost'},
               'restored gate')
        check(set(result['judged'])=={'deleted',tag,tag+'-always'},'restored scores')
        for arm,rec in result['judged'].items():
            score={k:v for k,v in g['arms'][arm].items() if k!='cost'}
            p.telemetry(rec['cost'])
            check((rec['q'],rec['sha'])==(score['q'],digest(score)),'restored grade digest')
            total+=1
    return total


def law_coverage(order,fit):
    g,k=order['g'],order['k']
    truth=recipient(g,k)[1]
    baseline=decode(fit['arms']['none'])[0]
    longer=decode(fit['arms']['longer'])[0]
    learned=decode(fit['arms']['learned-intact-always'])[0]
    check(learned[0]==truth[0],'width and duplicate')
    observed=h.evaluate(order['x'],truth)
    match=observed==h.evaluate(order['x'],baseline)
    wrong_law=baseline[0]!=truth[0]
    if wrong_law and match:
        # Distinct paired classes always fit twice. A one-slot workshop with
        # 24 classes and ten benches must have colliding classes.
        check(truth[0]=='reserve' and baseline[0]=='single','unexpected ambiguity')
        a,b=next((u+1,v+1) for u in range(24) for v in range(u) if baseline[1][u]==baseline[1][v])
        w=[a,b]+[0]*12
        check(h.play(w,truth)[:2]==bytes([1,1]) and
              h.play(w,baseline)[:2]==bytes([1,0]),'latent mismatch')
    return Counter(cases=1,scratch_exact_on_six=int(match),scratch_wrong_law=int(wrong_law),
                   longer_wrong_law=int(longer[0]!=truth[0]),two_token_collision=int(match and wrong_law))


def audit():
    packets,send=packages()
    orders,targets,fit,grade=[records('recipient-'+name) for name in ('orders','goals','fit','results')]
    restored=records('recipient-restore')
    report={}
    total=Counter()
    laws={k:Counter() for k in h.CASES}
    for g,k in KEYS:
        index=(g,k)
        wrong=(g^1,k)
        report[index]=key_checks(orders[index],targets[index],fit[index],grade[index],
                                 packets[index],packets[wrong])
        laws[k].update(law_coverage(orders[index],fit[index]))
        total.update(restored_grade_digests=restores(orders[index],fit[index],grade[index],restored[index]))
        total.update(grades=len(grade[index]['arms']),orders=6,actions=96,gates=len(report[index]),
                     invalid=sum(not v['ok'] for v in grade[index]['arms'].values()))
    sets={'controls':h.CASES[:2],'route':['Route'],'Reserve':['Reserve'],'Fill':['Fill']}
    summaries={}
    for tag,classes in sets.items():
        summaries[tag]={m:reduce(row[m] for (g,k),row in report.items() if k in classes)
            for m in sorted(report[KEYS[0]]) if 'restored' not in m}
    return dict(sender=send,total=total,laws=laws,comparisons=summaries,
                joint_rows=digest(list(report.values())))


if __name__=='__main__':
    print(r.canonical(audit()).decode())
