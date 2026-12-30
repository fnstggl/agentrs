"""Compute support, fresh-cell opportunity and separating schedules after assessment."""
import json
from math import factorial, perm
from pathlib import Path
import sys
import time
from lab.graph import check
from work.route import canonical, commit_once
from .frontier import solve
from .reach_finish import finish
from .host import KINDS

N = factorial(8)*perm(56, 7)


def profile(lock, n):
    solver = lock['solver']
    bank = list(lock['bank'])
    weights = [1]*len(bank)
    for i, matches in enumerate(lock['sources']):
        if matches == n*8:
            bank.append(('simple', [], [i]))
            weights.append(N//8+(2*N if i == 0 else 0))
    if solver['truncated'] or not bank:
        return dict(complete=False, solver=solver)
    check(len(lock['bank']) == solver['count'])
    sheets, labels, stats = finish(bank)
    bound = solve(bank, weights, cap=3000000)
    if bound['distinct'] is not None:
        check(bound['distinct'] == stats['classes'])
    return dict(complete=True, calculus=bound, separating=sheets, equivalence=labels, stats=stats)


def run(root):
    out = root/'profiles'
    out.mkdir(exist_ok=True)
    for buyer in ('active', 'uniform', 'balanced'):
        for g in range(16):
            for k in KINDS:
                name = f'{g}-{k}-{buyer}.json'
                path = out/name
                if path.exists():
                    continue
                record = json.loads((root/'fit'/name).read_bytes())[0]
                start = time.process_time()
                result = {n: profile(lock, int(n)) for n, lock in record['locks'].items()}
                commit_once(path, canonical([result, time.process_time()-start]))
            print(buyer, g, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
