"""Recover development counts and charges without invoking a solver."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
from work.route import canonical,digest
from .trial import KINDS,DESIGNS,load,check,code


def report(root):
    end = defaultdict(Counter)
    bills = Counter()
    sizes = Counter()
    stages = defaultdict(Counter)
    supports = {}
    caps = {}
    def read(folder,name):
        folder = Path(folder)
        a,b = load(root/folder/name)
        phase = folder.parts[0]
        sizes['peak_kib'] = max(sizes['peak_kib'],b.pop('peak'))
        def cost(b):
            if isinstance(b,list):
                check(len(b)==2 and min(b)>=0)
                return b[0]
            return sum(cost(t) for t in b.values())
        bills[phase] += cost(b)
        if phase=='fit':
            for n in ('16','32'):
                for method,t in b[n].items():
                    stages[n][method] += cost(t)
        return a
    for d in DESIGNS:
        for phase in ('fit','16','32'):
            check(load(root/phase/d/'key')==code())
        for g in range(16):
            for k in KINDS:
                name = f'{g}-{k}.json'
                row = read('fit/'+d,name)
                tape = row['tape']
                if d=='dense':
                    check(read('visibility',name)['dense']==tape)
                for n,b in tape.get('bank',{}).items():
                    sizes['active_fits'] += 1
                    if not b['complete'] or b['canonical']>len(b['survivors']):
                        caps[f'{g}-{k}-{n}']=[b['canonical'],len(b['survivors']),b['sampled_strata']]
                for n,p in row['models'].items():
                    a = read(n+'/'+d,name)
                    check(a['lock']==digest(canonical(row)))
                    s = p['stats']
                    check(s['posterior_complete'] and len(p['trees'])==s['canonical'])
                    out = end[f'{d}-{k}-{n}']
                    out['cases'] += 1
                    out['paid_fit'] += int(p['local']['best_paid']==0)
                    out['programs'] += s['canonical']
                    if len(p['trees'])>1:
                        supports[f'{d}-{k}-{g}-{n}']=len(p['trees'])
                    sizes['local_calls'] += p['local']['evaluated']
                    sizes['local_ticks'] += p['local']['work_ticks']
                    sizes['moves'] += sum(len(r['moves']) for r in p['local']['starts'])
                    b = a['bound']
                    out['maximum'] += 128*b['ceiling']/b['denominator']
                    out['mean_pool'] += 128*b['utility'][b['chosen']]/b['denominator']
                    out['unanimous'] += b['unanimous']
                    for arm,record in a['scores'].items():
                        source = row['models'][arm.split('-')[1]]['graphs'][arm.split('-')[0]]
                        check(source['sha']==record['sha'])
                        for what in ('last','hits','complete','loss'):
                            out[arm+'-'+what] += record[what]
                        sizes['deployments'] += 1
    check(len(end)==30 and all(r['cases']==16 for r in end.values()))
    return dict(summary=end,bill=bills,stages=stages,work=sizes,ambiguous=supports,short=caps)


if __name__=='__main__':
    print(canonical(report(Path(sys.argv[1]))).decode())
