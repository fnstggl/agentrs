"""Service requests and deadline scores from archived tapes and independent D01 readers."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import math
import statistics
import sys

import numpy as np
import torch
from survey.review import survey_math as a, read_survey as paid, read_deploy as grader
from survey.review import waypoint_math as vm, waypoint_forward as nets, read_waypoint as refs
if __package__:
    from . import service_state as state
else:
    import service_state as state


FOLDER = Path('survey')
METHODS = state.METHODS
DEADLINES = state.CHECKS
check = a.check
STEP = a.canonical(a.STEPS).decode()


def eligibility(history,acquisition,recorded):
    fees = [recorded['cost']]
    paid.cost(fees[0])
    if history:
        fees.insert(0,history)
    total = dict(cpu=sum(f['cpu'] for f in fees),wall=sum(f['wall'] for f in fees),
                 kib=max(f['kib'] for f in fees))
    good = paid.cost(total,5)
    check(recorded['total']==total and recorded['ok']==(good and paid.cost(acquisition,10)),
          'cumulative cap')
    return total,good


def predict(model,row,x,y,goal,evaluated):
    raw = vm.encode(model)
    check(row['raw'].replace('@move@',STEP).encode()==raw and a.sha(raw)==row['artifact'],
          'program digest')
    lock = row['artifact']
    if lock not in evaluated:
        obj = json.loads(raw)
        size = len(obj['nodes'])
        units = size+sum(len(v[2]) for v in obj['nodes'] if v[0]=='gather')
        check(size<=256 and len(obj['initial'])<=32 and units<=65536,'graph budget')
        z = vm.execute(model,raw.decode(),goal['x'])
        check(np.array_equal(z,vm.simulate(model,goal['x'])),'forecast VM')
        evaluated[lock] = z
    train = vm.execute(model,raw.decode(),x)
    check(np.array_equal(train,vm.simulate(model,x)),'prefix VM')
    head,count = a.fit(train,y)
    outgoing = a.canonical([raw.decode(),head])
    check(head==row['head'] and count==train.size and a.sha(outgoing)==row['reply']
          and len(outgoing)==row['sent'],'refit or sent commitment')
    return grader.metric(train,evaluated[lock],y,np.asarray(goal['y']),row['ok'])


def usage(method,blob,meta,observed):
    observed['peak_saved'] = max(observed['peak_saved'],meta['bytes'])
    observed.update(reports=1,sent=meta['sent'],loaded=int(meta['loaded']),tested=meta.get('tested',0))
    if 'requests' not in meta:
        observed.update(simple=1)
        return
    repeat = meta['requests']-meta['old']-meta['new']
    check(repeat>=0,'within request reuse')
    observed.update(requests=meta['requests'],hits=meta['old'],unique_new=meta['new'],
                    repeated_within=repeat,any_hit=int(meta['old']>0))
    if method in ('retained','cache'):
        # One dict tag, terminator, then length-prefixed byte keys and values.
        unit = 9482 if method=='retained' else 2890
        incoming = 0 if not blob else len(blob)-2
        before = 2+incoming+unit*meta['new']
        observed['peak_before_trim'] = max(observed['peak_before_trim'],before)
        check((before-meta['bytes'])%(32*unit)==0,'FIFO trim')
        observed.update(trim_events=int(before>meta['bytes']),trimmed=(before-meta['bytes'])//unit)


def service(row,grade,t,goal,original,root,seals,summary,streams):
    group = t['g']-452400
    order = METHODS[group%5:]+METHODS[:group%5]
    check(row['order']==list(order) and set(row['arms'])==set(grade['scores'])==set(DEADLINES),
          'rotation and stream membership')
    check(t['sha']==row['sha']==grade['sha']==original['sha']==a.sha([t['x'],t['y']]),'tape lock')
    check(t['prices']=={str(n):a.fees(n) for n in (16,32)},'buyer actions')
    sensor,sign = a.source(t['g'],t['k'])
    for i,word in enumerate(t['x']):
        a.word(word,12,i)
    check(len(t['x'])==32 and (a.predict(sensor,t['x'])*sign).tolist()==t['y'],'tape replies')
    paid.cost(grade['cost'])
    summary['buyer'].update(cases=1,actions=480,eligible=int(paid.cost(t['cost'],10)),cpu=t['cost']['cpu'])
    prior = seals[group,'live']
    weights = None
    plans = {}
    evaluated = {}
    fresh = row['arms']['repeat']['fresh']
    for mode,schedule in DEADLINES.items():
        check(set(row['arms'][mode])==set(grade['scores'][mode])==set(METHODS),'methods')
        for method in METHODS:
            replies = row['arms'][mode][method]
            marks = grade['scores'][mode][method]
            check(set(replies)<=set(map(str,schedule)) and set(marks)==set(map(str,schedule)),
                  'response coverage')
            blob = b''
            opened = False
            running = None
            live = True
            counts = summary[method]
            last = {}
            for n in schedule:
                key = str(n)
                answer = marks[key]
                if not live:
                    check(key not in replies and answer==dict(ok=False,q=0,hits=0,exact=False),
                          'post-miss skip')
                    counts['skipped'] += 1
                    last[key] = (0,5.,0)
                    continue
                r = replies[key]
                x,y = t['x'][:n],t['y'][:n]
                check(r['prefix']==a.sha([x,y]) and r['prices']==a.fees(n),'prefix commitment')
                running,live = eligibility(running,t['cost'],r)
                if n not in plans:
                    plans[n] = state.prefix(x,y)
                if weights is None and plans[n][0] is None:
                    weights = nets.weights(root,group,'live',prior)
                model,meta,opened,stored = state.request(method,x,y,plans[n],weights,prior,opened,blob)
                fixed = {'artifact','cost','head','ok','prefix','prices','raw','reply','sent','total'}
                check(set(r)==fixed|set(meta),'record fields')
                for k,v in meta.items():
                    check(v==r[k],('state',t['g'],t['k'],method,mode,n,k,v,r[k]))
                usage(method,blob,r,counts)
                check(len(stored)<=state.MAX_BYTES,'persistent cap')
                if method in ('fresh','erased'):
                    check(not stored and not r.get('old',0),'erasure')
                blob = stored
                predicted = predict(model,r,x,y,goal,evaluated)
                ref = fresh.get(key,{}).get('artifact')
                if n>=16:
                    ref = original['arms']['live' if n==16 else 'live-cold']['sha']
                predicted.update(exact=ref==r['artifact'],same_logits=r.get('logits')==fresh.get(key,{}).get('logits'))
                check(a.canonical(answer)==a.canonical(predicted) and answer['head']==sign,'grade')
                counts.update(exact=int(answer['exact']),different_logits=int(not answer['same_logits']),
                              missed=int(not r['ok']))
                counts['peak_kib'] = max(counts['peak_kib'],running['kib'])
                last[key] = (predicted['hits'],running['cpu'] if r['ok'] else 5.,int(r['ok']))
            streams[mode,t['k'],method].append(last)


def timing(samples,retained):
    cost = np.array([s['32'][1] for s in samples])
    test = np.array([s['32'][1] for s in retained])
    delta = cost-test
    return [float(cost.sum()),float(statistics.median(cost)),float(delta.mean()/5),
            int((delta>0).sum()),int((test<=.8*cost).sum()),int((delta<0).sum())]


def results(streams):
    out = {}
    for mode in DEADLINES:
        detail = {}
        for kind in a.INSTALL+('all',):
            def cases(m):
                if kind=='all':
                    return [r for k in a.INSTALL for r in streams[mode,k,m]]
                return streams[mode,kind,m]
            retained = cases('retained')
            check(len(retained)==(40 if kind=='all' else 8),'paired membership')
            by_method = [timing(cases(m),retained) for m in METHODS]
            scores = {}
            for n in map(str,DEADLINES[mode]):
                hits = np.array([[row[n][0] for row in cases(m)] for m in METHODS])
                scores[n] = dict(hits=hits.sum(1).tolist(),
                    passes_95=(hits>=.95*3072).sum(1).tolist(),
                    harm_at_least_02=((hits-hits[:1])>=.02*3072).sum(1).tolist())
            detail[kind] = dict(timing=by_method,deadlines=scores)
        out[mode] = detail
    return out


def review(buyer,root,seals,goals):
    streams = defaultdict(list)
    costs = defaultdict(Counter)
    tasks = [paid.archive(FOLDER,prefix+'-'+buyer)
             for prefix in ('service','service-grade','tapes','learn')]
    for r,g,t,old,q in zip(*tasks,goals,strict=True):
        service(r,g,t,q,old,root,seals,costs,streams)
    return dict(service=a.sha(tasks[0]),grades=a.sha(tasks[1]),fees=costs,paired=results(streams))


if __name__=='__main__':
    root = Path(sys.argv[1]) if len(sys.argv)>1 else state.ROOT
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    goals = paid.read_goals(FOLDER)
    seals = refs.hashes(FOLDER)
    out = {buyer:review(buyer,root,seals,goals) for buyer in ('delayed','rival')}
    print(a.canonical(dict(methods=METHODS,paired_radius=math.sqrt(2*math.log(2*200000/.05)/8),
                           by_buyer=out)).decode())
