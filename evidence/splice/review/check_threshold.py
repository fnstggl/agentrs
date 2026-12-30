"""Conditional risk for majority refits on published three-state prefixes."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import json
import os
import subprocess
import tempfile


def checked(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def word(r, lo, hi):
    return tuple(r.choice((0, 1, 2)) for _ in range(r.randint(lo, hi)))


def endpoint(t, w):
    s = 0
    for a in w:
        s = t[3*s+a]
    return s


def fixture(i):
    root = f'splice/test-pair/iid3/{i}'
    r = Random(root+'/words')
    paid = [(a,) for a in r.sample([0, 1, 2], 3)]
    while len(paid) < 32:
        if len(paid)%2:
            w = r.choice([v for v in paid if len(v)<8]) + (r.randrange(3),)
        else:
            w = word(r, 2, 8)
        if w not in paid:
            paid.append(w)
    goals = []
    while len(goals) < 64:
        w = word(r,2,8) if len(goals) < 32 else word(r,9,14)
        if w not in paid and w not in goals:
            goals.append(w)
    # This reset device supplies only the first 16 observed labels.
    r = Random(root+'/device')
    t = [r.randrange(3) for _ in range(9)]
    b = [r.randrange(2) for _ in range(3)]
    return [(w,b[endpoint(t,w)]) for w in paid[:16]], paid[16:], goals


def support(early, later, goals):
    """Enumerate all named pairs. Keep a full multiplicity for every joint reply."""
    result, first = Counter(), {}
    for reverse in product(range(3), repeat=9):
        t = reverse[::-1]
        labels = [-1]*3
        for w, bit in early:
            s = endpoint(t, w)
            if labels[s] not in (-1, bit):
                break
            labels[s] = bit
        else:
            targets = [endpoint(t, w) for w in later+goals]
            for bits in product(*[(0,1) if c<0 else (c,) for c in labels]):
                branch = sum(bits[s]<<i for i,s in enumerate(targets[:16]))
                goals_word = sum(bits[s]<<i for i,s in enumerate(targets[16:]))
                result[branch, goals_word] += 1
                if branch not in first:
                    known = labels.copy()
                    for i, state in enumerate(targets[:16]):
                        known[state] = (branch >> i) & 1
                    default = int(sum(y for _,y in early) + branch.bit_count() > 16)
                    head = [v if v >= 0 else default for v in known]
                    first[branch] = sum(head[s]<<i for i,s in enumerate(targets[16:]))
    hits = sum(n * (64 - (first[b]^truth).bit_count()) for (b,truth),n in result.items())
    return result, hits


def native(worlds):
    blocks = []
    for ones, counts in worlds:
        blocks.append(f'{ones} {len(counts)}')
        blocks.extend(f'{a} {b} {n}' for (a,b),n in counts.items())
    with tempfile.TemporaryDirectory() as folder:
        exe = Path(folder)/'review'
        cpp = Path(__file__).with_name('threshold_pack.cpp')
        subprocess.run(['g++','-O3','-std=c++17',cpp,'-o',exe],check=True,
                       env=dict(os.environ,TMPDIR=folder))
        payload = ('\n'.join(blocks)+'\n').encode()
        raw = subprocess.check_output([exe], input=payload)
    fields = 'worlds groups early packed feasible relax unrestricted strict'.split()
    return [dict(zip(fields, map(int,line.split()), strict=True)) for line in raw.splitlines()]


def run():
    # Opposite monotonicity, and two functions individually representable
    # but requiring the same late word in different states.
    all_bits, low = 2**64-1, 2**32-1
    blocks = [(8,{(0,all_bits): 1, (1,0): 1}),
              (8,{(0,0): 1, (1,all_bits): 1, (2,all_bits^low): 1, (3,all_bits): 1})]
    lower = []
    for i in range(32):
        rows, later, goals = fixture(i)
        counts, hit = support(rows,later,goals)
        blocks.append((sum(v for w,v in rows),counts))
        lower.append(hit)
    anti, shared, *actual = native(blocks)
    checked(anti['relax'] == 64 and anti['unrestricted'] == 128, 'monotone fixture')
    checked(shared['feasible'] == 256 and shared['packed'] == 224, 'shared state fixture')
    records = json.loads(Path('splice/threshold.json').read_bytes())
    for i,(row, receipt, first) in enumerate(zip(actual, records, lower, strict=True)):
        row.update(index=i, first=first, total=64*row['worlds'])
        checked(all(row[k] == receipt[k] for k in row if k not in
                    ('early','packed','feasible')), f'case {i}')
    average = {}
    for k in ('early','packed','feasible','relax','first','unrestricted'):
        value = sum(Fraction(r[k],r['total']) for r in actual) / len(actual)
        average[k] = round(float(value),12)
    return dict(details=digest(actual), cases=len(actual), branches=sum(r['groups'] for r in actual),
                conditional=average, packed=[r['packed'] for r in actual],
                feasible=[r['feasible'] for r in actual])


if __name__ == '__main__':
    print(json.dumps(run(),sort_keys=True))
