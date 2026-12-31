"""Verify the isolated donor fragment, recipient acquisitions and frozen transfer grades."""
from collections import Counter,defaultdict
from pathlib import Path
import json
from math import isclose,log,sqrt
from statistics import mean,stdev
import sys
from prefill.review import fields as f, select_check as selected

if __package__:
    from . import fragment_check as transport
else:
    import fragment_check as transport

FAMILIES = ('shared','misleading')


def transmissions(payload):
    wrong = transport.rotate(payload,1)
    restored = transport.rotate(wrong,-1)
    f.check(restored==payload, 'inverse rotation')
    return dict(intact=payload,wrong=wrong,deleted=bytes(14),absent=None,restored=restored)


def extract(lock,donor):
    x,y = donor['x'][:16],donor['y'][:16]
    early = lock['locks']['16']
    f.check(f.sha(donor)==lock['tape'] and f.sha([x,y])==early['prefix'],'donor evidence')
    graph = early['graphs']['live']
    compiled,raw,_,_ = selected.freeze(graph['model'],x)
    f.check(f.wire(graph)==f.wire(compiled),'donor lock')
    payload = transport.ast_payload(raw)
    # A direct model-side check also covers loss of a Total bit after intersection.
    _,laws,masks = graph['model']
    for j,mask in enumerate(masks[:7]):
        allowed = mask%(1<<14)
        bits = int.from_bytes(payload[2*j:2*j+2],'little')
        f.check(bits==allowed+((laws[j] if allowed else 0)<<14),'decoded fragment')
    return graph['sha'],payload


def tape(x,y):
    old = f.tape(x,y)
    costs = f.billing(x)
    bill = dict(resets=costs['resets'],replies=costs['replies'],tokens=costs['tokens'],
                breaks=costs['line_breaks'],defaults=costs['defaults'],ratings=costs['ratings'],
                buttons=costs['key_choices'])
    return dict(x=x,y=y,events=old['keys'],bill=bill)


def compare(counts,left,right,truth,arm):
    a,b = left['hits'],right['hits']
    counts['intact_minus_'+arm] += a-b
    counts['better_than_'+arm] += int(a>b)
    counts['worse_than_'+arm] += int(a<b)
    counts['rescued_vs_'+arm] += sum(z==t and r!=t for z,r,t in zip(
        left['answers'],right['answers'],truth))
    counts['harmed_vs_'+arm] += sum(z!=t and r==t for z,r,t in zip(
        left['answers'],right['answers'],truth))


def audit(g,k,family,sha,payload,native,data,grade,cache):
    shared = family=='shared'
    spec,sign = transport.recipient(g,k,shared)
    w,r = transport.interface(g)
    roles = [w[:14],r[:7]]
    x = transport.inputs(g)
    y = f.final(f.simulate(spec,x),sign)
    evidence = tape(x,y)
    f.check(len(x)==8 and len(set(q[-1] for q in x[2:]))==6 and
            all(len(set(v//7 for v in q[1:4]))==3 for q in x[2:]),'commissioning')
    local,signal = transport.local(x,y,native)
    direct = signal.get('direct',False)
    choices = {}
    counts = Counter(paths=1,direct=int(direct),active_payload=int(any(payload)))
    plan = {}
    for tag,msg in transmissions(payload).items():
        model,stats,actions = transport.bind(local,direct,msg,roles,x,y)
        plan[tag] = (model,stats)
        if tag in ('intact','wrong'):
            for old,new,ok in stats['checks']:
                counts[tag+'_strict_improvement'] += int(ok and new<old)
            for j,mask,tested,accepted,changed in actions:
                counts.update({tag+'_nonempty':int(mask!=0),tag+'_accepted':int(accepted),
                               tag+'_unprobed_accept':int(accepted and not tested),
                               tag+'_changed':int(changed),tag+'_new_inputs':(
                                   (mask&~local[2][j]).bit_count() if accepted else 0)})
    f.check(plan['intact']==plan['restored'] and plan['absent']==plan['deleted']
            and plan['deleted'][0]==local,'transport identities')
    q = transport.fresh(g,shared)
    truth = f.final(f.simulate(spec,q),sign)
    scores = {}
    actual = selected.cold.links(spec)
    for tag,(model,stats) in plan.items():
        key = f.sha(model)
        if key not in cache:
            graph,_,trace,_ = selected.freeze(model,x+q)
            values = f.final(trace)
            rev,costs = f.orient(values[:len(x)],y)
            answers = [6-a if rev else a for a in values[len(x):]]
            errors = [abs(a-b) for a,b in zip(answers,truth)]
            result = dict(sha=graph['sha'],flag=rev,paid=costs,hits=errors.count(0),
                          loss=sum(errors),answers=answers)
            cache[key] = graph,result
        graph,result = cache[key]
        choices[tag] = dict(graph=graph,stats=stats)
        scores[tag] = result
        counts[tag+'_hits'] += result['hits']
        counts[tag+'_paid'] += min(result['paid'])
        if tag in ('intact','wrong'):
            new = transport.model.relation(model)-transport.model.relation(local)
            counts[tag+'_new_true'] += len(new & actual)
            counts[tag+'_new_false'] += len(new-actual)
    for tag in ('deleted','wrong'):
        compare(counts,scores['intact'],scores[tag],truth,tag)
    # Post-grade diagnostic. Split answers by whether that final reader was queried.
    tested = {w[-1] for w in x[2:]}
    for w,t,u,v in zip(q,truth,scores['intact']['answers'],scores['deleted']['answers']):
        group = 'probed' if w[-1] in tested else 'unprobed'
        counts[group+'_ratings'] += 1
        counts[group+'_rescued'] += int(t==u and t!=v)
        counts[group+'_harmed'] += int(t!=u and t==v)
    expected = dict(donor=sha,bytes=payload.hex(),roles=roles,tape=evidence,arms=choices)
    f.check(f.wire(expected)==f.wire(data),'choice or transfer receipt')
    judged = dict(lock=f.sha(expected),truth=f.sha(truth),scores=scores)
    f.check(f.wire(judged)==f.wire(grade),'recipient grading')
    return counts,evidence['bill']


def compare_report(report,groups,totals,prices):
    f.check(report['recipients']==prices and len(groups)==30,'recipient charges')
    count = sum(len(s)-1 for s in report['measures'].values())
    radius = 100*sqrt(log(40*count)/8)
    f.check(report['paired']['count']==count and isclose(report['paired']['radius'],radius),
            'contrast arithmetic')
    for case,series in groups.items():
        f.check(report['measures'][case]==series and report['totals'][case]==totals[case],
                'per-group results')
        for name,hits in series.items():
            difference = [(a-b)*100/128 for a,b in zip(series['intact'],hits)]
            avg = mean(difference)
            want = [sum(hits),avg,stdev(difference),sum(v>0 for v in difference),
                    sum(v<0 for v in difference),max(-100,avg-radius),min(100,avg+radius)]
            actual = report['paired']['contrast'][case][name]
            f.check(len(actual)==7 and all(isclose(a,b,abs_tol=1e-12,rel_tol=1e-12)
                                          for a,b in zip(actual,want)), 'recipient contrast')


def run(root,records,model_path):
    def load(name):
        return json.loads((records/name).read_bytes())

    names = selected.SOURCES+('prefill/reuse.md','prefill/reuse.py','lab/transmit.py','prefill/recipient.py')
    manifest = {name:f.sha((root/name).read_bytes()) for name in names}
    f.check(load('reuse/key')==load('recipient/key')==manifest,'source manifests')
    network,netkey = transport.snapshot(model_path)
    for buyer in selected.cold.BUYERS:
        lock = load('select/'+buyer+'/key')
        f.check(lock['keys']['live']==netkey and
                lock['files']=={n:manifest[n] for n in selected.SOURCES},'live checkpoint')
    registry,overall,by_kind,by_buyer,prices = [],defaultdict(Counter),defaultdict(Counter),defaultdict(Counter),Counter()
    groups = defaultdict(lambda:defaultdict(list))
    totals = defaultdict(Counter)
    for g in range(16):
        for k in f.NAMES:
            cache = {family:{} for family in FAMILIES}
            for buyer in selected.cold.BUYERS:
                path = f'/{buyer}/{g}-{k}.json'
                donor = load('select'+path)[0]
                tape = load('buy'+path)[0]['tape']
                sha,payload = extract(donor,tape)
                for family in FAMILIES:
                    name = f'/{buyer}-{family}-{g}-{k}.json'
                    choice = load('reuse'+name)[0]
                    grade = load('recipient'+name)[0]
                    try:
                        counts,bill = audit(g,k,family,sha,payload,network,choice,grade,cache[family])
                    except ValueError as exc:
                        raise ValueError(name+' '+str(exc)) from exc
                    overall[family].update(counts)
                    by_kind[family+'-'+k].update(counts)
                    by_buyer[family+'-'+buyer].update(counts)
                    label = f'{buyer}.{k}.{family}'
                    totals[label]['payload'] += int(any(payload))
                    for tag,row in grade['scores'].items():
                        groups[label][tag].append(row['hits'])
                        totals[label][tag+'-changed'] += int(row['sha']!=grade['scores']['absent']['sha'])
                        checks = choice['arms'][tag]['stats']['checks']
                        totals[label][tag+'-accepted'] += sum(a for _,_,a in checks)
                    prices.update(bill)
                    registry.append([g,k,buyer,family,f.sha(choice),f.sha(grade)])
    compare_report(json.loads((root/'prefill/select_report.json').read_bytes()),groups,totals,prices)
    n = len(registry)
    return dict(paths=n,decisions=n*5,checks=n*5*7,fresh_answers=n*5*128,
                checkpoint=netkey,digest=f.sha(registry),by_kind=by_kind,by_buyer=by_buyer,
                totals=overall,acquired=prices,bytes_per_transmitted_arm=n*14,
                role_indices_per_path=21,role_indices=n*21,recipient_groups=f.sha(groups))


if __name__=='__main__':
    records = Path(sys.argv[1])
    weights = Path(sys.argv[2]) if len(sys.argv)>2 else records
    print(json.dumps(run(Path.cwd(),records,weights),indent=2,sort_keys=True))
