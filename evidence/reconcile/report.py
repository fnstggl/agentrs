"""Aggregate the measured outcomes without importing any reference solutions."""
from collections import defaultdict
import json
import sys
from .archive import read, MODES, BUYERS, KINDS, check, digest, INDEX


def report(data):
    cells, bills = defaultdict(list), defaultdict(list)
    def add_cost(key, pair):
        bills[key].append(pair)
    def put(b, k, tag, lock, cap, grade, size=0, changes=0, flips=0):
        check(len(grade['decisions']) == 512)
        cells[f'{b}/{k}/{tag}/{lock}-{cap}'].append(
            (grade['hits'], grade['expected'], grade['regret'], size, changes, flips))
    for b in BUYERS:
        for k in KINDS:
            for g in range(16):
                f = f'{g}-{k}-{b}.json'
                tape, cost = data['base/'+f]
                for key, pair in cost.items():
                    if key != 'peak_kib':
                        add_cost(f'{b}/{key}', pair)
                results, grading = data['scores/'+f]
                add_cost(f'{b}/score', grading)
                sample, cost = data['post/'+f]
                add_cost(f'{b}/particle-grade', cost['judge'])
                for n in ('16', '32'):
                    add_cost(f'{b}/particle-{n}', cost[n]['elapsed'])
                    for cap in (('16', '32') if n == '16' else ('32',)):
                        for arm, z in tape['locks'][n]['graphs'].items():
                            put(b, k, arm, n, cap, results['scores'][f'{arm}-{n}-{cap}'], z['bytes'])
                        put(b, k, 'particle', n, cap, sample[n]['scores'][cap], sample[n]['length'])
                        if cap == n:
                            put(b, k, 'vote', n, cap, sample[n]['mixture'])
                            put(b, k, 'privileged', n, cap, results['oracle'])
                if b != 'active':
                    continue
                for stage in ('edits', 'values'):
                    fit, cpu = data[f'{stage}/{g}-{k}.json']
                    for key in ('setup', 'grade', 'both', 'assess'):
                        if key in cpu:
                            add_cost(f'{stage}/{key}', cpu[key])
                    for n in ('16', '32'):
                        for arm, pair in cpu[n].items():
                            add_cost(f'{stage}/{arm}/{n}', pair)
                        for arm, z in fit[n]['arms'].items():
                            for cap, grade in z['scores'].items():
                                put(b, k, stage+'-'+arm, n, cap, grade, z['bytes'],
                                    len(z['choices']), z.get('rounding', 0))
    table = {}
    for key, rows in cells.items():
        check(len(rows) == 16)
        hits, expected, regret, sizes, edits, diff = zip(*rows)
        table[key] = [sum(hits), round(sum(expected), 7), round(sum(regret), 7),
                      max(sizes), sum(edits), sum(diff)]
    for key in table:
        if key.endswith('16-32'):
            check(table[key] == table[key[:-5]+'16-16'])
    check(len(table) == 585)  # 15 buyer/law cells x 25 plus 5 x 42.
    add_cost('values/prepare', data['values/setup'])
    for x in data['practice/costs.json']:
        add_cost('practice', x['time'])
    count = kept = active = 0
    for i in range(500):
        moves, bill = data[f'forced/{i}.json']
        add_cost('forced', bill['elapsed'])
        for row in moves:
            active += bool(row['selected'])
            count += row['eligible']
            kept += len(row['selected'])
    for mode in MODES:
        for x in data['train-'+mode+'/steps.json']:
            add_cost('train/'+mode, [x['cpu'], x['wall']])
    for a, b in zip(data['train-live/steps.json'], data['train-parity/steps.json'], strict=True):
        check(all(a[k] == b[k] for k in ('sha', 'excess', 'grad', 'block')))
    return dict(index=digest(INDEX.read_bytes()), scores=table,
                charge={k: [round(sum(t), 6) for t in zip(*v)] for k, v in bills.items()},
                practice=dict(solves=sum(x['solves'] for x in data['practice/costs.json']),
                              eligible=count, kept=kept, qualifying=active,
                              labels=480000+480*active, public_pools=20000+15*active,
                              forced=kept*33*480))


if __name__ == '__main__':
    print(json.dumps(report(read()), indent=1, sort_keys=True))
