"""Paired development summaries from raw proposals, deployments and work records."""
from collections import defaultdict,Counter
from pathlib import Path
import sys
import numpy as np
from lab.rollup import check
from work.route import canonical,digest
from .trial import load,KINDS,DESIGNS


def contrasts(rows):
    out = {}
    for arm in rows[0]:
        d = np.asarray([a['live10000']-a[arm] for a in rows])*100/128
        check(len(d)==16)
        half = 2.131449545559323*np.std(d,ddof=1)/4
        out[arm] = dict(pp=float(d.mean()),range95=[float(d.mean()-half),float(d.mean()+half)] if half>0 else None,
                        better=int((d>0).sum()),worse=int((d<0).sum()))
    return out


def learning(root):
    info = {}
    cost = peak = 0
    index = load(root/'lessons'/'index')
    check(len(index)==500)
    for i,h in enumerate(index):
        data,b = load(root/'lessons'/f'{i}.json')
        check(digest(canonical(data))==h)
        cost += b['time'][0]
        peak = max(peak,b['peak'])
    info['lessons'] = dict(cpu=cost,peak=peak)
    for m in ('live','parity','blind','separate','shuffled'):
        steps = load(root/f'joint-{m}'/'steps.json')
        check(len(steps)==500)
        if m=='live':
            live = steps
        for j,r in enumerate(steps):
            check(j==r['block'] and r['features']==live[j]['features'])
            if m!='shuffled':
                check(r['labels']==live[j]['labels'])
            if m=='parity':
                check(all(r[k]==live[j][k] for k in ('key','loss','grad')))
        info[m] = dict(prepare=sum(a['read'][0] for a in steps),step=sum(a['update'][0] for a in steps),
                       peak=max(a['peak'] for a in steps),first=sum(a['loss'] for a in steps[:25])/25,
                       end=sum(a['loss'] for a in steps[-25:])/25,key=steps[-1]['key'])
    return info


def analyze(root):
    paid = defaultdict(Counter)
    scores = defaultdict(Counter)
    groups = defaultdict(list)
    by_pair = defaultdict(Counter)
    counts,work,meter = Counter(),Counter(),Counter()
    witness = None
    reduction = {}
    for design in DESIGNS:
        values = []
        for g in range(16):
            part = Counter()
            for k in KINDS:
                fname = f'{g}-{k}.json'
                def read(phase):
                    data,b = load(root/'paired'/phase/design/fname)
                    work[phase] += b['total'][0]
                    work['setup'] += b.get('setup',[0])[0]
                    counts['peak_kib'] = max(counts['peak_kib'],b['peak'])
                    if phase=='pick':
                        for n in ('16','32'):
                            for s,t in b[n].items():
                                if s=='nominate':
                                    meter.update(t)
                                else:
                                    meter[s] += t[0]
                    return data
                locks = read('pick')
                h = digest(canonical(locks))
                check(read('replay')==dict(hash=h,matched=True))
                counts['replay'] += 1
                for n in ('16','32'):
                    lock = locks[n]
                    actions = lock['actions']
                    stat = paid[f'{design}-{k}-{n}']
                    stat['cases'] += 1
                    if 'skip' not in lock:
                        counts['eligible'] += 1
                        stat['eligible'] += 1
                        record = lock['record']
                        check(digest(canonical(record))==lock['lock'])
                        for j,opp in enumerate(lock['opportunities']):
                            by_pair[f'{design}-{n}'][str(j)] += opp
                        for r in record['pairs']:
                            picks = r['arms']
                            for policy,plan in picks.items():
                                check(len(set(plan['order']))==8)
                                stat[policy+'-overlap'] += len(set(plan['order'])&set(picks['live10000']['order']))
                    else:
                        stat[lock['skip']] += 1
                    for arm,action in actions.items():
                        stat[arm+'-paid'] += action['paid']
                        stat[arm+'-fits'] += int(action['paid']==0)
                        stat[arm+'-benefit'] += actions['single']['paid']-action['paid']
                        stat[arm+'-calls'] += action.get('evaluated',0)
                        if action['kind']=='joint':
                            stat[arm+'-joint'] += 1
                            if min(action['singles'])>=lock['loss']:
                                stat[arm+'-both'] += 1
                                if witness is None and (design,n,arm)==('active','16','live10000'):
                                    witness = dict(group=g,kind=k,before=lock['parent']['tree'],loss=lock['loss'],
                                         action=action,after=lock['graphs'][arm]['tree'])
                        if k in KINDS[3:] and n=='16':
                            part[arm] += actions['single']['paid']-action['paid']
                    a = read('grade'+n)
                    check(a['lock']==h)
                    pilot = load(root/n/design/fname)[0]['scores']
                    for m in (['16','32'] if n=='32' else ['16']):
                        label = f'{design}-{k}-{m}-{n}'
                        result = {}
                        for arm,graph in locks[m]['graphs'].items():
                            s = a['scores'][arm+'-'+m]
                            check(s['sha']==graph['sha'])
                            if arm=='parent':
                                check(s==pilot['local-'+m])
                            for col in ('last','hits','loss','complete'):
                                scores[label][arm+'-'+col] += s[col]
                            counts['deployments'] += 1
                            result[arm] = s['last']
                        for arm in ('fixed','search','pool'):
                            result[arm] = pilot[arm+'-'+m]['last']
                            scores[label][arm+'-last'] += result[arm]
                        groups[label].append(result)
            values.append(part)
        reduction[design] = values
    return dict(training=learning(root),counts=counts,cpu=work,components=meter,example=witness,
                paid=paid,benefits=reduction,opportunities=by_pair,goals=scores,
                contrasts={k:contrasts(v) for k,v in groups.items()})


if __name__=='__main__':
    print(canonical(analyze(Path(sys.argv[1]))).decode())
