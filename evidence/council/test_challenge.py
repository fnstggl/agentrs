"""Checks on invented installations. Not an estimator of panel quality."""
from itertools import product
import json
import math
import random
import resource
import time
import unittest
if __package__:
    from . import challenge
else:
    import challenge


def simulate(rule, word):
    appeal, ballots = rule
    def wins(a, b):
        return 2*sum(row[a] > row[b] for row in ballots) > len(ballots)
    leader = word[0]
    decisions = []
    for prev, c in zip(word, word[1:]):
        accept = c != leader and (wins(c, leader) or (appeal and wins(c, prev)))
        decisions.append(int(accept))
        if accept:
            leader = c
    return decisions


def fixture(i):
    rng = random.Random(9518112091+i)
    order = list(range(25))
    ranks = [[0] + rng.sample(order[1:], 24) for _ in range(3)]
    rule = [(False, [order]), (False, ranks[:1]), (False, ranks), (True, ranks)][i%4]
    x = [[0]*9, [0]+[1]*8]
    for _ in range(30):
        pool = rng.sample(order[1:], 9) if i<4 else order
        x.append(rng.choices(pool,k=9))
    f, m = (.03, .08) if i%2 else (.15, .03)
    y = []
    for word in x:
        y.append([int(rng.random() < (1-m if bit else f)) ^ (i//2%2)
                  for bit in simulate(rule, word)])
    return x, y


def check_report(x, y, report):
    appeal, ranks, w = (report[z] for z in ('appeal', 'ranks', 'work'))
    assert type(appeal) is bool and len(ranks) in (1, 3)
    assert not appeal or len(ranks) == 3
    assert all(row[0] == 0 and sorted(row)==list(range(25)) for row in ranks)
    assert w['loss'] <= w['anchor_loss'] + 1e-12
    assert w['trajectories'] == len(x)*sum(w['scores'])
    assert w['endpoints'] == 768 and w['predictive_frames'] == 768 * 2304 * 24
    assert w['slot_steps'] == 48*(384-w['draws'][0])
    assert w['slots'] == w['slot_steps'] * 24 + w['double_steps'] * 552
    assert w['coordinates'] == w['sweeps'] * 72
    assert w['slot_losses'] == w['coordinates']+w['switches']
    assert w['final_frames'] == w['finalists'] * 2304 * 24
    assert w['finalists'] == 1 + w['starts'] + w['sweeps']
    assert w['starts_scored'] == 69
    assert 0 <= w['winner'] < w['finalists']
    counts = [[0, 0], [0, 0]]
    for word, answers in zip(x, y):
        for bit, v in zip(simulate((appeal, ranks), word), answers):
            counts[bit][v] += 1
    # Integer likelihood and posterior moments on all 18 sensor settings.
    total, moments = 0, [0, 0]
    for f, m, rev in product((3, 8, 15), (3, 8, 15), (False, True)):
        theta = (100-f, m) if rev else (f, 100-m)
        weight = math.prod(p**o*(100-p)**z for p,(z,o) in zip(theta,counts))
        total += weight
        for j in (0,1):
            moments[j] += theta[j]*weight
    expected = math.log(total) - math.log(18) - 8*len(x)*math.log(100)
    assert abs(expected-w['ll']) < 2e-12
    assert max(abs(a/(100*total)-b) for a,b in zip(moments,w['head'])) < 2e-13


class ChallengeTest(unittest.TestCase):
    def test_invalid(self):
        x, y = fixture(0)
        for a, b in ((x, y[1:]), (x[:-1]+[[25]*9], y), (x, y[:-1]+[[2]*8])):
            with self.assertRaises(ValueError):
                challenge.solve(a,b)

    def test_deterministic(self):
        x, y = fixture(3)
        report = challenge.solve(x[:16], y[:16])
        check_report(x[:16], y[:16], report)
        self.assertEqual(report, challenge.solve(x[:16], y[:16]))


def bench():
    start = time.process_time()
    challenge.setup()
    result = dict(setup_s=time.process_time()-start, runs=[])
    for i in (0,1,2,3,6,7):
        x, y = fixture(i)
        for n in (16, 32):
            start = time.process_time()
            report = challenge.solve(x[:n], y[:n])
            duration = time.process_time()-start
            check_report(x[:n], y[:n], report)
            w = report['work']
            result['runs'].append(dict(i=i, n=n, cpu_s=round(duration,6),
                paid_trajectories=w['trajectories'], conditional_slots=w['slots'],
                conditional_fits=w['distinct'], proxy_frames=sum(w[k] for k in
                ('anchor_frames','predictive_frames','search_frames','final_frames')),
                anchor=w['anchor_loss'], selected=w['loss'], index=w['winner']))
    result['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == '__main__':
    bench()
