"""Report all conditional challengers, held acquisition trajectories and work costs."""
from collections import Counter
from math import log,sqrt
from statistics import mean
import json
from .host import KINDS
from .archive import paths,HOME,read
from .curve_data import paths as curve_paths,HOME as curves
from .pair_data import dataset as pairs
from .cost_data import dataset,FIVE
from .extra_data import dataset as extra
from .screen import check
from .paired_report import assess


def readouts(records):
    effects,grades,cost = {},{},{}
    for b in FIVE:
        meter = Counter()
        for k in KINDS:
            per = {}
            for g in range(16):
                f = f'{b}/{g}-{k}.json'
                slate,bill = records['pool/'+f]
                meter.update(program_cpu=bill['time'][0],program_wall=bill['time'][1])
                meter['peak'] = max(meter['peak'],bill['peak'])
                for n in (16,32):
                    fit,times = records[f'cold{n}/'+f]
                    meter.update(deploy_cpu=times['time'][0],deploy_wall=times['time'][1])
                    meter['peak'] = max(meter['peak'],times['peak'])
                    for label,v in bill[str(n)].items():
                        if label!='exact_ns':
                            meter['cpu_'+label] += v[0]
                    for size,summary in slate['draws'][str(n)].items():
                        meter.update({f'{size}_{key}':q for key,q in summary['bill'].items()})
                    base = records[f'{n}/'+f][0]
                    check(fit['truth']==base['truth'])
                    scores = dict(fit['scores'])
                    for arm,value in base['scores'].items():
                        scores['prior.'+arm] = value
                    if b!='approval':
                        prior = records[f'execute{n}/'+f][0]
                        check(prior['truth']==fit['truth'])
                        for arm,value in prior['scores'].items():
                            scores['old.'+arm] = value
                    for name,v in scores.items():
                        tag = f'{n}/{name}'
                        meter['decisions'] += int('.' not in name)
                        row = per.setdefault(tag,Counter())
                        row.update({j:v.get(j,0) for j in ('hits','focus','lost','gained','approval','law','eligibility')})
                        row.update(perfect=v['hits']==256,paid=min(v['paid']))
                        for j,num in enumerate(v['parts']):
                            row['part'+str(j)] += num
                        if 'ranks' in v:
                            for which,items in v['ranks'].items():
                                row[which+'_selected'] += 1 in items
                                row[which+'_retained'] += bool(items)
                        if n==32 and name.endswith('-16') and '.' not in name:
                            early = records['cold16/'+f][0]['scores'][name]
                            check(v['sha']==early['sha'])
                            row['head_change'] += early['sign']!=v['sign']
                        if name!='live-16':
                            key = f'{b}/{k}/{tag}'
                            effects.setdefault(key,[]).append(scores['live-16']['hits']-v['hits'])
            grades[b+'/'+k] = per
        cost[b] = meter
    half = 100*sqrt(2*log(2*len(effects)/.05)/16)
    check(all(len(v)==16 for v in effects.values()))
    difference = {k:dict(values=v,points=mean(v)*100/256) for k,v in effects.items()}
    return dict(cells=grades,effects=difference,half_width=half,work=cost)


def learning(records):
    saved = read(curves,curve_paths)
    late = extra('late')
    cost = Counter()
    result = {}
    for k in KINDS:
        for a in ('flat','hundred','thousand','live','shuffled'):
            table = []
            for g in range(16):
                f = f'{g}-{k}.json'
                src,bill = saved['curve/'+f]
                if a=='live':
                    cost['cpu'] += bill['time'][0]
                    cost['wall'] += bill['time'][1]
                row = [src[str(n)]['answers'][a]['hits'] for n in (0,1,2,4,8)]
                row.extend(records[f'cold{n}/seek/'+f][0]['scores'][a+'-16']['hits'] for n in (16,32))
                fresh = records['cold32/seek/'+f][0]['scores'][a+'-32']['hits']
                threshold = [j*10>=9*256 for j in row]
                first = next((n for n,ok in zip((0,1,2,4,8,16,32),threshold) if ok),None)
                table.append(dict(trajectory=row,rebuild=fresh,first=first,
                                  lost=any(v and not u for v,u in zip(threshold,threshold[1:]))))
            report = dict(rows=table,correct=list(map(sum,zip(*(r['trajectory'] for r in table)))),
                          reached=sum(r['first'] is not None for r in table),
                          regressions=sum(r['lost'] for r in table),
                          capped=sum(32 if r['first'] is None else r['first'] for r in table))
            if a=='live':
                report['controls'] = {arm:sum(late[f'late/{g}-{k}.json'][0]['arms']['32']['scores'][arm]['hits']
                                         for g in range(16)) for arm in ('old','none','cold','reopen')}
            result[k+'/'+a] = report
    return dict(learning=result,cost=cost)


def practice():
    r = dataset('risk')
    totals = Counter()
    for j in range(500):
        block,b = r[f'outlook/{j}.json']
        totals['cpu'] += b['time'][0]
        totals['wall'] += b['time'][1]
        for record in block['rows']:
            totals['errors'] += sum(record['errors'])
            totals['measurements'] += record['tests']
            totals['comparisons'] += record['cost']['context_bits']
    fitted = {}
    for name in ('cost','cost63'):
        for run in ('live','parity','shuffled'):
            steps = r[f'{name}-{run}/steps.json']
            fitted[name+'-'+run] = dict(weights=[steps[j-1]['weights'] for j in (5,50,500)],
                cpu=sum(s['read'][0]+s['update'][0] for s in steps),
                wall=sum(s['read'][1]+s['update'][1] for s in steps),
                peak=max(s['peak'] for s in steps),mean_loss=mean(s['loss'] for s in steps))
    return dict(sample=totals,training=fitted)


if __name__=='__main__':
    rows = {**read(HOME,paths),**pairs('adaptive'),**pairs('programs'),**dataset('direct'),
            **dataset('offers'),**dataset('terminal')}
    print(json.dumps(dict(**readouts(rows),**learning(rows),practice=practice(),
                          benchmark=assess(rows,'approval')),sort_keys=True,separators=(',',':')))
