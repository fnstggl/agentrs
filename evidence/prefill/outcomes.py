"""Read the frozen candidate choices and join them to grades without reselecting."""
from collections import Counter,defaultdict
import math
from pathlib import Path
import sys
import numpy as np
from work.route import canonical,digest
from .learned_data import MODES,PHASES
from .screen import load,check,BUYERS,KINDS,code


def training(root):
    runs = {}
    base = None
    expense = Counter()
    amounts = Counter()
    history = load(root/'lessons/index')
    check(len(history)==500)
    for j,h in enumerate(history):
        rows,bill = load(root/f'lessons/{j}.json')
        check(digest(canonical(rows))==h)
        for r in rows:
            amounts.update(r['bill'])
        expense['cpu'] += bill['time'][0]
        expense['wall'] += bill['time'][1]
        expense['peak'] = max(expense['peak'],bill['peak'])
    for mode in MODES:
        folder = root/f'effect-{mode}'
        stamp = load(folder/'lock')
        check(stamp['history']==digest(canonical(history)))
        check(all(digest(Path(f).read_bytes())==x for f,x in stamp['files'].items()))
        steps = load(folder/'steps.json')
        check([r['block'] for r in steps]==list(range(500)))
        rows = [{k:v for k,v in r.items() if k not in ('read','update','peak')} for r in steps]
        if mode=='live':
            base = rows
        if mode=='parity':
            check(rows==base)
        run = dict(cpu=sum(r['read'][0]+r['update'][0] for r in steps),
                   wall=sum(r['read'][1]+r['update'][1] for r in steps),
                   update=sum(r['update'][0] for r in steps),peak=max(r['peak'] for r in steps),
                   curve=[sum(x['loss'] for x in steps[i:i+50])/50 for i in range(0,500,50)],
                   digest=digest(canonical(rows)),final=rows[-1]['key'])
        runs[mode] = run
    return dict(charges=amounts,processing=expense,runs=runs,history=digest(canonical(history)))


def report(root):
    curves = training(root)
    totals = defaultdict(Counter)
    performance = defaultdict(lambda:defaultdict(list))
    cost = Counter()
    work = Counter()
    for b in BUYERS:
        stamp = load(root/'effects'/b/'key')
        check(load(root/'buy'/b/'key')==code())
        for phase in PHASES:
            src = load(root/phase/b/'key')
            check(src['keys']==stamp['keys'])
            check(all(digest(Path(p).read_bytes())==h for p,h in src['files'].items()))
        cost['setup'] += load(root/'effects'/b/'setup')[0]
        for g in range(16):
            for k in KINDS:
                file = f'{g}-{k}.json'
                bought = load(root/'buy'/b/file)[0]
                tape = bought['tape']
                a,fit = load(root/'effects'/b/file)
                check(a['tape']==digest(canonical(tape)))
                cost['fit'] += fit['total'][0]
                cost['fit_wall_sum'] += fit['total'][1]
                work['peak_fit'] = max(work['peak_fit'],fit['peak'])
                for n,lock in a['locks'].items():
                    key = f'{b}.{k}.{n}'
                    c = totals[key]
                    check(lock['prefix']==bought['locks'][n]['prefix'])
                    for arm,stats in lock['stats'].items():
                        c[arm+'-cost'] += stats['cost']
                        c[arm+'-fits'] += int(stats['cost']==0)
                        for h in stats['history']:
                            for r in h['rounds']:
                                work[arm+'-attempts'] += 128
                                for f in ('fit','accepted','repairs','duplicate'):
                                    work[arm+'-'+f] += r[f]
                        for f,t in fit[n][arm].items():
                            cost[arm+'-'+f] += t[0]
                    grade,paid = load(root/('eval'+n)/b/file)
                    cold = load(root/n/b/file)[0]
                    check(cold['truth']==grade['truth'] and grade['lock']==digest(canonical(a['locks'])))
                    check(cold['lock']==digest(canonical(bought['locks'])))
                    work['peak_eval'] = max(work['peak_eval'],paid['peak'])
                    cost['grade'] += paid['total'][0]
                    cost['grade_wall_sum'] += paid['total'][1]
                    for f in ('surgery','calibration','reference'):
                        cost[f] += paid[f][0]
                    for arm,obj in grade['calibration'].items():
                        for group,v in obj.items():
                            for field,value in zip(('n','positive','expected','se'),v,strict=True):
                                c[arm+'-'+group+'-'+field] += value
                    for typ,row in (('learned',grade),('cold',cold)):
                        for name,v in row['scores'].items():
                            arm,m = name.split('-')
                            source = a if typ=='learned' else bought
                            check(v['sha']==source['locks'][m]['graphs'][arm]['sha'])
                            if typ=='learned':
                                work['deployments'] += 1
                            for f in ('hits','loss','correct','mode','extra','missing'):
                                c[name+'-'+f] += int(v[f])
                            performance[key][name].append(v['hits'])
                    for m,row in grade['surgery'].items():
                        real = grade['scores']['live-'+m]
                        for tag,rec in row.items():
                            work['interventions'] += 1
                            if tag=='cut':
                                check(rec['answers']==cold['scores']['direct-'+m]['answers'])
                            else:
                                check(rec['answers']==real['answers'] and rec['paid']==real['paid'])
                            c[tag+'-'+m+'-hits'] += rec['hits']
                            for f,v in zip(('pairs','separated','both'),rec['pairs'],strict=True):
                                c[tag+'-'+m+'-'+f] += v
                            performance[key][tag+'-'+m].append(rec['hits'])
    gaps = {}
    for label,row in performance.items():
        check(all(len(v)==16 for v in row.values()))
        target = 'live-16'
        gaps[label] = {}
        for arm,v in row.items():
            if arm==target:
                continue
            d = (np.array(row[target])-np.array(v))/128.
            gaps[label][arm] = dict(pp=float(d.mean()*100),sd=float(d.std(ddof=1)*100),
                                    wins=int((d>0).sum()),losses=int((d<0).sum()))
    # Simultaneous distribution-free bounds over independent groups only.
    # Each difference lies in [-1,1]. Keep dependence between contrasts.
    count = sum(map(len,gaps.values()))
    radius = 100*math.sqrt(2*math.log(2*count/.05)/16)
    for bucket in gaps.values():
        for gap in bucket.values():
            gap['bounds'] = [max(-100.,gap['pp']-radius),min(100.,gap['pp']+radius)]
    return dict(training=curves,total=totals,work=work,cpu=cost,paired=gaps,
                comparisons=count,radius=radius,by_group=performance)


if __name__=='__main__':
    print(canonical(report(Path(sys.argv[1]))).decode())
