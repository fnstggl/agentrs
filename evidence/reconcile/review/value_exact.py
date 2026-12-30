"""Exact accuracy and every singleton deletion for the second intervention."""
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys

from lab.exchange import compile_edit
if __package__:
    from .paired_exact import compare, digest, KINDS, MAX_COMPONENT, measure, require, truth
else:
    from paired_exact import compare, digest, KINDS, MAX_COMPONENT, measure, require, truth


ARMS = ('zero', 'after100', 'after1000', 'live', 'greedy', 'single', 'shifted')
UNITS = {f'{g}-{k}-{n}': (g, k, n) for g, k, n in product(range(16), KINDS, ('16', '32'))}
ROOT = Path(__file__).resolve().parent


def read_locks(folder):
    key = (folder/'values'/'key').read_bytes()
    manifest = json.loads(key)
    require(manifest['base'] == digest((folder/'base'/'active.key').read_bytes()), 'active key')
    require(all(digest(Path(f).read_bytes()) == tag for f, tag in manifest['source'].items()), 'sources')
    recipes, declared = {}, {}
    for g, k in product(range(16), KINDS):
        name = f'{g}-{k}'
        base = json.loads((folder/'base'/(name+'-active.json')).read_bytes())[0]
        saved = json.loads((folder/'values'/(name+'.json')).read_bytes())[0]
        require(set(saved) == {'16', '32'}, 'caps')
        _, code = truth(g, k)
        require(base['paid'][:2] == [[0, 1-code], [1, code]], 'coding')
        for n, data in saved.items():
            unit = name+'-'+n
            anchor = base['locks'][n]['graphs']['em']
            require(data['paid'] == digest(base['paid'][:int(n)]), 'paid prefix')
            require(data['pivot'] == anchor['spec'], 'pivot')
            arms = data['arms']
            require(set(arms) == set(ARMS), 'arms')
            require(arms['zero']['choices'] == [] and anchor['key'] == arms['zero']['raw'], 'zero')
            require(arms['live']['raw'] == data['reversed'], 'reverse order')
            recipes[unit] = [data['pivot'], {a: rec['choices'] for a, rec in arms.items() if rec['choices']}]
            declared[unit] = []
            for arm in ARMS:
                row = arms[arm]
                checks = [row, *row['cuts']]
                require(len(checks) == 1+len(row['choices']), 'number of cuts')
                for detail in checks:
                    scores = detail['scores']
                    require(set(scores) == ({'16', '32'} if n == '16' else {'32'}), 'grade count')
                    require(scores['32'] == scores[n], 'frozen grade')
                declared[unit].append([row['bytes'], row['nodes'], [c['raw'] for c in checks]])
    return dict(source=digest(key), locks=recipes), digest(declared)


def score_family(pivot, choices, world):
    plans = [choices]+[choices[:i]+choices[i+1:] for i in range(len(choices))]
    rates, keys, width = [], [], []
    for selection in plans:
        vm = compile_edit(pivot, selection)
        raw = vm.dump()
        if not keys:
            signature = [len(raw.encode()), len(vm.ops), keys]
        keys.append(digest(raw.encode()))
        value, largest = measure(raw, world)
        rates.append(value)
        width.append(largest)
    return signature, rates, width


def reference(previous, unit, arm):
    index = previous['index'][unit][previous['arms'].index(arm)]
    require(index is not None, 'missing first diagnostic')
    return Fraction(int(previous['numerators'][index]), int(previous['denominator']))


def signs(a, b):
    return None if None in a or None in b else compare(a, b)


def evaluate(basis, declared):
    previous = json.loads((ROOT/'paired_exact.json').read_bytes())
    require(set(basis['locks']) == set(UNITS), 'coverage')
    denom = int(previous['denominator'])
    observed, outcomes, widths, caps = {}, {}, Counter(), []
    for unit, (g, k, n) in UNITS.items():
        pivot, changed = basis['locks'][unit]
        require(set(changed) <= set(ARMS[1:]) and all(changed.values()), 'choice encoding')
        world, _ = truth(g, k)
        bound = reference(previous, unit, 'privileged')
        observed[unit], outcomes[unit] = [], {}
        cache = {}
        for arm in ARMS:
            moves = changed.get(arm, [])
            tag = digest(moves)
            if tag not in cache:
                cache[tag] = score_family(pivot, moves, world)
            signature, rates, largest = cache[tag]
            widths.update(largest)
            for index, q in enumerate(rates):
                if q is None:
                    caps.append([unit, arm, index, largest[index]])
                else:
                    require(q <= bound, 'privileged bound')
            observed[unit].append(signature)
            outcomes[unit][arm] = rates
        require(outcomes[unit]['zero'][0] == reference(previous, unit, 'em'), 'point fit')
    require(digest(observed) == declared, 'changed lock or deletion')
    pool = sorted({q for row in outcomes.values() for series in row.values() for q in series if q is not None})
    require(all(denom % q.denominator == 0 for q in pool), 'denominator')
    ids = {q: i for i, q in enumerate(pool)}
    compact = {u: {arm: [ids.get(x) for x in series] for arm, series in row.items()
                   if arm == 'zero' or len(series) > 1} for u, row in outcomes.items()}
    summary = {}
    for k, n in product(KINDS, ('16', '32')):
        names = [f'{g}-{k}-{n}' for g in range(16)]
        line = {}
        for arm in ARMS:
            whole, intact, deleted = [], [], []
            affected = 0
            for unit in names:
                q, *others = outcomes[unit][arm]
                whole.append(q)
                intact.extend([q]*len(others))
                deleted.extend(others)
                affected += bool(others)
            contrasts = [signs(whole, [reference(previous, u, a) for u in names])
                         for a in ('em', 'fixed', 'live')]
            mean = None if None in whole else float(sum(whole)/16)
            line[arm] = [mean, affected, *contrasts, signs(intact, deleted)]
        summary[k+'-'+n] = line
    return dict(basis=basis, declared=declared, prior=digest(previous),
                layouts={'16': ['16-16', '16-32'], '32': ['32-32']},
                arms=ARMS, cap=MAX_COMPONENT, capped=caps, largest_component=widths,
                denominator=str(denom), numerators=[str(int(q*denom)) for q in pool],
                index=compact, summary=summary, columns=['mean', 'any_edit', 'vs_em',
                'vs_fixed', 'vs_first_live', 'intact_vs_cut'])


if __name__ == '__main__':
    if len(sys.argv) == 2:
        origin, tags = read_locks(Path(sys.argv[1]))
    else:
        receipt = json.loads((ROOT/'value_exact.json').read_bytes())
        origin, tags = receipt['basis'], receipt['declared']
    print(json.dumps(evaluate(origin, tags), sort_keys=True, separators=(',', ':')))
