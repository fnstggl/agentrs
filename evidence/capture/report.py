"""Finite-sample score and cost accounting on committed measurements."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
from work.route import canonical,digest
from .benchmark import DESIGNS,KINDS,load,check
from .timing import METHODS


def charges(cost,bills):
    for k,v in bills.items():
        if k=='peak_kib':
            cost['peak'] = max(cost['peak'],v)
        elif isinstance(v,dict):
            charges(cost,v)
        else:
            check(len(v)==2 and min(v)>=0)
            cost['cpu'] += v[0]
            cost['wall_sum'] += v[1]
            key = ('lot' if k.startswith('lot') else 'search' if k.startswith('search')
                   else 'native' if k.startswith('native') else k)
            if key in ('search','lot','native','score','select','fit','diagnosis'):
                cost[key+'_cpu'] += v[0]


def grade(count,r):
    for k in ('hits','last','complete','loss'):
        count[k] += r[k]
    count['cases'] += 1
    count['paid_misses'] += int(min(r['errors'])>0)
    count['generalization'] += int(min(r['errors'])==0 and r['last']<128)


def report(root):
    costs = defaultdict(Counter)
    totals = defaultdict(Counter)
    coverage = defaultdict(Counter)
    flags,late = [],[]
    def get(folder,name,bucket):
        data,bill = load(root/folder/name)
        charges(costs[bucket],bill)
        return data

    for design in (*DESIGNS,'extended'):
        for g in range(16):
            for k in (KINDS[3:] if design=='extended' else KINDS):
                name = f'{g}-{k}.json'
                unit = design+'/'+k
                tape = get(design,name,design)
                ext = design=='extended'
                if not ext:
                    check(len(tape['x'])==len(tape['y'])==32)
                    pool = get('support/fit/'+design,name,design+'-pool')
                    for n,bank in sorted(tape['bank'].items(),key=lambda item:int(item[0])):
                        r = coverage[unit+'/'+n]
                        r['cases'] += 1
                        for j in ('complete','posterior_complete','full_support','visits','probes','payload_pairs'):
                            r[j] += int(bank[j])
                        r['canonical'] += (bank['canonical'] or 0)
                        r['single'] += int(bank['canonical']==1)
                        r['fit'] += int(bank['costs'][0]==0)
                        if n in ('16','32'):
                            r['pooled'] += int(pool[n]['fallback'] is None)
                        if not bank['full_support'] or bank['canonical']!=1:
                            flags.append([design,g,k,n,bank['canonical'],len(bank['survivors']),
                                          sum(bank['masses']),bank['total_mass']])
                for n in ('16','32'):
                    result = get('judge'+n+'/'+design,name,design+'-grade')
                    for arm,r in result['scores'].items():
                        grade(totals[unit+'/'+arm+'/'+n],r)
                    if ext:
                        continue
                    sup = get('support/'+n+'/'+design,name,design+'-pool-grade')
                    for m,r in sup['scores'].items():
                        grade(totals[unit+'/pool-'+m+'/'+n],r)
                    bound = sup['bound']
                    if bound is not None:
                        counts = coverage[unit+'/'+n]
                        counts['bounded'] += 1
                        counts['unanimous'] += bound['unanimous']
                        for j in ('ceiling','exact_value','best_graph'):
                            counts[j] += bound[j]*128/bound['denominator']
    for g in range(16):
        for k in KINDS:
            stem = f'{g}-{k}'
            plan = get('timing',stem+'-plan.json','inquiry-plan')
            book = get('timing',stem+'.json','inquiry-fit')
            out = get('timing',stem+'-grade.json','inquiry-grade')
            check(book['plan']==digest(canonical(plan)))
            check(out['lock']==digest(canonical(book['cases'])))
            counts = coverage['inquiry/'+k]
            counts['cases'] += 1
            counts['replaced'] += int(plan['value']!=0)
            counts['fallback'] += int(plan['fallback'])
            counts['different'] += int(plan['value']!=plan['entropy'])
            counts['uncertain'] += int(plan['stats']['canonical']!=1)
            saved = {}
            for a in METHODS:
                case = book['cases'][a]
                counts['lots'] += case['purchases']
                locks = case['locks']
                for j,r in out['arms'][a].items():
                    grade(totals['inquiry/'+k+'/'+a+'/'+j],r)
                saved[a] = [[locks[n]['count'],out['arms'][a][n+'-'+n]['last']] for n in ('16','24','32')]
            if plan['stats']['canonical']!=1:
                late.append(dict(g=g,k=k,models=plan['stats']['canonical'],choice=plan['value'],
                                 entropy=plan['entropy'],after=saved))
    return dict(scores=totals,support=coverage,costs=costs,
                flags_order=['design','group','case','prefix','classes','returned','weight','total'],
                nonsingle=flags,inquiries=late)


if __name__=='__main__':
    print(canonical(report(Path(sys.argv[1]))).decode())
