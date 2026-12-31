"""Group-paired descriptive comparisons of selective assignment and transfer."""
from collections import defaultdict,Counter
from pathlib import Path
import math
import sys
import numpy as np
from work.route import digest,canonical
from .select_data import MODES
from .screen import BUYERS,KINDS,check,load
from .recipient import FAMILIES


def train(root):
    runs = {}
    history = load(root/'options/index')
    bill,times = Counter(),Counter()
    check(len(history)==500)
    for i,h in enumerate(history):
        rows,t = load(root/f'options/{i}.json')
        check(digest(canonical(rows))==h)
        times['cpu'] += t['time'][0]
        times['wall'] += t['time'][1]
        times['peak'] = max(times['peak'],t['peak'])
        for r in rows:
            bill.update(r['bill'])
    for name in MODES:
        folder = root/f'select-{name}'
        check(load(folder/'lock')['history']==digest(canonical(history)))
        a = load(folder/'steps.json')
        check([v['block'] for v in a]==list(range(500)))
        steps = [{k:r for k,r in v.items() if k not in ('read','update','peak')} for v in a]
        if name=='live':
            live = steps
        if name=='parity':
            check(steps==live)
        runs[name] = dict(sha=digest(canonical(steps)),cpu=sum(v['read'][0]+v['update'][0] for v in a),
                          peak=max(v['peak'] for v in a),wall=sum(v['read'][1]+v['update'][1] for v in a),
                          losses=[sum(v['loss'] for v in a[i:i+50])/50 for i in range(0,500,50)])
    return dict(bill=bill,processing=times,runs=runs,history=digest(canonical(history)))


def bounds(rows):
    # Conditional on the one training run. One independent draw per group.
    count = sum(len(v)-1 for v in rows.values())
    radius = 100*math.sqrt(2*math.log(2*count/.05)/16)
    result = {}
    for case,series in rows.items():
        first = 'intact' if 'intact' in series else 'live-16'
        check(all(len(a)==16 for a in series.values()))
        result[case] = out = {}
        for name,z in series.items():
            a = (np.array(series[first])-np.array(z))*100/128
            m = float(a.mean())
            out[name] = [sum(z),m,float(a.std(ddof=1)),int((a>0).sum()),int((a<0).sum()),
                         max(-100,m-radius),min(100,m+radius)]
    return dict(count=count,radius=radius,fields=['hits','paired_pp','sd_pp','wins','losses','lower','upper'],
                contrast=result)


def report(root):
    measures = defaultdict(lambda:defaultdict(list))
    totals = defaultdict(Counter)
    cpu,work,transfer,extra = [Counter() for _ in range(4)]
    def peak(key,t):
        work[key+'-peak'] = max(work[key+'-peak'],t['peak'])
    for b in BUYERS:
        cpu['setup'] += load(root/'select'/b/'setup')[0]
        for g in range(16):
            for k in KINDS:
                name = f'{g}-{k}.json'
                a,t = load(root/'select'/b/name)
                cpu['select'] += t['total'][0]
                cpu['select_wall_sum'] += t['total'][1]
                peak('select',t)
                for n,lock in a['locks'].items():
                    label = f'{b}.{k}.{n}'
                    d = totals[label]
                    for arm,s in lock['stats'].items():
                        cpu[arm+'-search'] += t[n][arm]['search'][0]
                        cpu[arm+'-compile'] += t[n][arm]['lock'][0]
                        if arm in ('partial','large'):
                            work[arm+'-complete'] += s['search_complete']
                            work[arm+'-exhaustive'] += s['source']['complete']
                            work[arm+'-repaired'] += len(s['replaced'])
                            work[arm+'-fallback'] += s['fallback']
                            for z,w in s['work'].items():
                                work[arm+'-'+z] += w
                    for phase,prefix in [('judge',''),('eval','first.'),('','cold.')]:
                        grade,c = load(root/(phase+n)/b/name)
                        if phase=='judge':
                            check(digest(canonical(a['locks']))==grade['lock'])
                            truth = grade['truth']
                            peak('judge',c)
                            cpu['judge'] += c['total'][0]
                            cpu['judge_wall_sum'] += c['total'][1]
                            for m,row in grade['surgery'].items():
                                cpu['surgery'] += c['surgery-'+m][0]
                                for p,entry in row.items():
                                    measures[label][p+'-'+m].append(entry['hits'])
                                    d[p+'-'+m+'-pairs'] += entry['pairs'][0]
                                    d[p+'-'+m+'-both'] += entry['pairs'][2]
                        check(truth==grade['truth'])
                        for key,point in grade['scores'].items():
                            measures[label][prefix+key].append(point['hits'])
                            if phase=='judge':
                                for f in ('correct','missing','extra','mode','active','loss'):
                                    d[key+'-'+f] += point[f]
                                d[key+'-fit'] += int(min(point['paid'])==0)
                for phase in ('controls','replacement','followup'):
                    item,spent = load(root/phase/f'{b}-{name}')
                    cpu[phase] += spent['time'][0]
                    peak(phase,spent)
                    if phase=='controls':
                        for arm,r in item['picks'].items():
                            if 'bill' in r:
                                extra.update(r['bill'])
                    if phase=='replacement':
                        fixed = item
                    if phase=='followup':
                        check(item['lock']==digest(canonical(fixed)))
                        for arm,s in item['grades'].items():
                            totals[f'{b}.{k}.late'][arm] += s['hits']
                for family in FAMILIES:
                    file = f'{b}-{family}-{name}'
                    src,bill = load(root/'reuse'/file)
                    result,spent = load(root/'recipient'/file)
                    check(result['lock']==digest(canonical(src)))
                    check(src['donor']==a['locks']['16']['graphs']['live']['sha'])
                    check(len(bytes.fromhex(src['bytes']))==14)
                    peak('transfer',bill)
                    peak('recipient',spent)
                    transfer.update(src['tape']['bill'])
                    cpu['transfer'] += bill['total'][0]
                    cpu['acquire'] += bill['acquire'][0]
                    cpu['send'] += bill['send'][0]
                    cpu['recipient'] += spent['total'][0]
                    label = f'{b}.{k}.{family}'
                    d = totals[label]
                    d['payload'] += int(src['bytes']!='00'*14)
                    for arm,r in result['scores'].items():
                        measures[label][arm].append(r['hits'])
                        obj = src['arms'][arm]
                        d[arm+'-accepted'] += sum(int(z[2]) for z in obj['stats']['checks'])
                        d[arm+'-changed'] += int(r['sha']!=result['scores']['absent']['sha'])
                        cpu[arm+'-adapt'] += bill[arm][0]
                    check(result['scores']['intact']==result['scores']['restored'])
                    check(result['scores']['absent']==result['scores']['deleted'])
    for k in KINDS[:3]:
        _,r = load(root/f'consequences/fixed-0-{k}.json')
        cpu['invalid-partial'] += r['time'][0]
    return dict(learn=train(root),measures=measures,totals=totals,paired=bounds(measures),
                work=work,cpu=cpu,recipients=transfer,clones=extra)


if __name__=='__main__':
    print(canonical(report(Path(sys.argv[1]))).decode())
