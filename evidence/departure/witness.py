"""Evaluation-only input pairs that no sign fit of the installed scalar can separate."""
from itertools import permutations
import json
from lab.departure import INSTALLED, build, evaluate, check
from .host import simulate, systems, initial


def lot(i, j):
    return [[0]+[6*int(p == k) for k in range(12)] for p in (i, -1, j, -1, -1, -1)]


def case(system):
    books = [lot(i, j) for i, j in permutations(range(12), 2)]
    baseline = evaluate(build(INSTALLED).dump(), books)
    prediction = system[1]*evaluate(build(system[0]).dump(), books)
    seen = {}
    for i, (p, r) in enumerate(zip(baseline.tolist(), prediction.tolist())):
        check(simulate((INSTALLED, 1), books[i]) == p and simulate(system, books[i]) == r)
        key = tuple(p)
        if key in seen and seen[key][1][-1] != r[-1]:
            return dict(initial=p, correct=[seen[key], [books[i], r]])
        seen[key] = [books[i], r]
    return None


def run():
    out = {}
    for g in range(12):
        devices = systems(g)
        prefixes = {tuple(simulate(s, initial(0))) for s in devices.values()}
        check(len(prefixes) == 2)
        for k in ('join', 'block', 'reroute'):
            out[f'{g}-{k}'] = case(devices[k])
    return out


if __name__ == '__main__':
    print(json.dumps(run(), separators=(',', ':'), sort_keys=True))
