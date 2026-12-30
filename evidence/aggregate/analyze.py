"""Read complete case records, including controls and practice checkpoints."""
import json
import sys
from math import sqrt, log
from collections import Counter, defaultdict
from pathlib import Path
from .archive import ONE, TWO
from .plant import systems
from .report import TYPES
from work.route import digest, canonical
from lab.graph import check

PHASES = (('16', '16'), ('16', '32'), ('32', '32'))


def summarize(root):
    time = defaultdict(Counter)
    report = {}
    for method in ('live', 'parity', 'single', 'shuffled'):
        run = json.loads((root/method/'run.json').read_bytes())
        check(len(run) == 500)
        time['train-'+method].update(cpu=sum(i['cpu'] for i in run),
                                     wall=sum(i['wall'] for i in run),
                                     peak_kib=max(i['peak_kib'] for i in run))

    for k in TYPES:
        metrics = defaultdict(Counter)
        cases = defaultdict(list)
        for g in range(16):
            kind, triples, _ = systems(g)[k]
            target = set((kind, *t) for t in triples)
            def load(path, name):
                f = root/path/f'{g}-{k}-{name}.json'
                r, c = json.loads(f.read_bytes())
                costs = time[path+'-'+name]
                costs['peak_kib'] = max(costs['peak_kib'], c['peak_kib'])
                for label, val in c.items():
                    if isinstance(val, dict):
                        for tag, v in val.items():
                            costs[label+'-'+tag] += v
                    elif label != 'peak_kib':
                        costs[label] += val
                return r

            def add(name, early, late):
                score = [early['score']['16'], early['score']['32'], late['score']['32']]
                cases[name].append([z['hits'] for z in score])
                for j, z in enumerate(score):
                    for key in ('hits', 'absolute', 'measured'):
                        metrics[name][key+str(j)] += z[key]
                for j, graph in enumerate((early, late)):
                    terms = set(tuple(a) for a in graph['terms'])
                    metrics[name]['matches'+str(j)] += len(terms & target)
                    metrics[name]['law'+str(j)] += sum(v[0] == kind for v in terms)
                    metrics[name]['bytes'+str(j)] += graph['size']

            pilot = load('pilot', 'integrated')
            for name, graph in pilot['16']['graphs'].items():
                add(name, graph, pilot['32']['graphs'][name])
            rows = json.loads((root/'obs'/f'{g}-{k}-integrated.json').read_bytes())[0]['rows']
            for name in ONE:
                base = load('transfer', name)
                check(base['paid'] == pilot['paid'] == digest(canonical(rows)))
                add(name, base['16'], base['32'])
                for n in ('16', '32'):
                    metrics[name]['direct'+n] += base[n]['forecast']['hits']
                if name not in TWO:
                    continue
                pair = load('anticipate', name)
                for n in ('16', '32'):
                    check(pair[n]['paid'] == digest(canonical(rows[:int(n)])))
                    for mode in (('current', 'mean', 'full') if n == '16' else ('fresh',)):
                        check(len(pair[n][mode]['edits']) == 16)
                for mode in ('current', 'mean', 'full'):
                    tag = name+'-'+mode
                    a, b = pair['16'][mode], pair['32']['fresh']
                    add(tag, a, b)
                    metrics[tag]['changed'] += a['raw'] != base['16']['raw']
                    metrics[tag]['strict'] += sum(s['before']-s['after'] > 1.e-9 for s in a['edits'])

        report[k] = dict(outcomes=metrics, hits=cases)
    # Simultaneous descriptive fixed-procedure contrasts on the 16 draws only.
    # One history and reused development mechanisms prevent inference over practice.
    comparisons = {}
    for k in ('store', 'select'):
        cases = report[k]['hits']
        for name, idx in [('gaussian-full', 0), ('gaussian-full', 1),
                          ('live-current', 0), ('live-current', 1),
                          ('live-mean', 0), ('live-mean', 1), ('expanded', 2)]:
            j = min(idx, 1)
            delta = [a[j]-b[idx] for a, b in zip(cases['live-full'], cases[name], strict=True)]
            comparisons[f'{k}-{name}-{idx}'] = dict(d=delta, percentage_points=sum(delta)*100/4096,
                                                   wins=sum(x > 0 for x in delta),
                                                   losses=sum(x < 0 for x in delta))
    margin = 100*sqrt(2*log(2*len(comparisons)/.05)/16)
    return dict(panel=report, primary=comparisons, hoeffding_pp=margin, costs=time)


if __name__ == '__main__':
    print(canonical(summarize(Path(sys.argv[1]))).decode())
