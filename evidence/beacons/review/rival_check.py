"""Disjoint public examples for the local-action posterior challenge."""
import functools
import itertools
import json
import random
import resource
import time

from beacons.review import rival


def read(triple, visible):
    """An ordered dictionary records the last response at each contacted site."""
    a, b, c = triple
    if c == 0:
        return 0
    if abs(c) == 1:
        latest = next((k for k in reversed(visible) if k in (a, b)), None)
        z = visible.get(latest, 0)
    elif abs(c) == 2:
        z = visible.get(a, 0) * visible.get(b, 0)
    elif abs(c) in (3, 4):
        z = visible.get(a if abs(c) == 3 else b, 0)
    elif abs(c) == 5:
        z = 1
    else:
        raise ValueError('bad code')
    return z if c > 0 else -z


def role(spec, site):
    key, rules = spec
    if key < 0:
        return rules[site]
    return [-1, -2, -5 if key == site else 5]


def response(spec, word, observe):
    visible = {}
    result = []
    for t, token in enumerate(word):
        site = token // 2
        v = read(role(spec, site), visible) * (1 if token % 2 else -1)
        visible.pop(site, None)
        visible[site] = observe(t, v)
        result.append(v)
    return result


def dot(spec, x, y):
    return sum(sum(a * b for a, b in zip(response(spec, w, lambda t, _: r[t]), r))
               for w, r in zip(x, y))


@functools.lru_cache(None)
def per_row(p, q):
    # Enumerate the seen-site order and all visible signs on the union of inputs.
    n = len({x for rule in [p, q] for x in rule[:2] if x >= 0})
    loss = []
    for h in range(n + 1):
        total = count = 0
        for order in itertools.permutations(range(n), h):
            for signs in itertools.product((-1, 1), repeat=h):
                state = dict(zip(order, signs))
                total += (read(p, state) - read(q, state)) ** 2
                count += 1
        loss.append(total / count)
    seen = [1.] + [0.] * n
    result = 0.
    for _ in range(24):
        result += sum(a * b for a, b in zip(seen, loss))
        for j in range(n, -1, -1):
            step = seen[j] * (n - j) / 10
            if j < n:
                seen[j + 1] += step
            seen[j] -= step
    return result / 24


def pair_loss(a, b):
    names = {}
    def normalized(z):
        return (*(names.setdefault(x, len(names)) if x >= 0 else x for x in z[:2]), z[2])
    return per_row(normalized(a), normalized(b))


def quality(spec, h, truth, true_sign):
    total = 0.
    for i in range(10):
        a, b, c = role(spec, i)
        u, v, w = role(truth, i)
        total += pair_loss((a, b, h*c), (u, v, true_sign*w))
    return 1 - total / 40


def draw(index, mode):
    g = random.Random(64112 + index)
    ring = g.sample(range(10), 10)
    sign = g.choice([-1, 1])
    if mode in (1, 2):
        rows = [None] * 10
        for t, site in enumerate(ring):
            rows[site] = sorted([ring[t-1], ring[(t+1) % 10]]) + [mode]
        truth = [-1, rows]
    elif mode == 3:
        truth = [g.randrange(10), []]
    else:
        truth, sign = [10, []], 1 if mode == 0 else -1
    return truth, sign


def simulate(index, mode):
    truth, sign = draw(index, mode)
    g = random.Random(841120 + index)
    def ask(word):
        out = []
        def contact(_, value):
            out.append(1 if g.random() < .5 + .25 * sign * value else -1)
            return out[-1]
        response(truth, word, contact)
        return out

    start = time.process_time()
    data = rival.active(ask)
    cpu = time.process_time() - start
    x, y = data['x'], data['y']
    assert len(x) == len(y) == len(data['events']) == 32
    assert x[:2] == [[1]*12, [3]*12]
    assert data['work']['moves'] == 448 and data['work']['candidate_words'] == 900
    for k, ev in enumerate(data['events']):
        assert ev['before'] == rival.digest([x[:k], y[:k], x[k]])
        if k >= 2:
            assert ev['information'] >= -1e-8 and ev['movement'] >= -1e-8 and ev['switch'] >= -1e-8
    case = dict(index=index, mode=mode, trace=rival.digest([x, y, data['events']]),
                buyer_cpu=round(cpu, 6), path_cells=data['work']['path_cells'])
    for n in (16, 32):
        start = time.process_time()
        spec, log = rival.solve(x[:n], y[:n])
        elapsed = time.process_time() - start
        assert abs(sum(log['mass'].values()) - 1) < 1e-8
        assert log['work']['rings'] == 181440 and log['work']['hypothesis_terms'] == 725782
        assert log['work']['local_tests'] == 1630
        assert log['corr'] == dot(spec, x[:n], y[:n])
        if spec[0] < 0:
            assert log['corr'] >= 0
        head = -1 if log['corr'] < 0 else 1
        peak = log['peak']['spec']
        peak_head = -1 if dot(peak, x[:n], y[:n]) < 0 else 1
        q = quality(spec, head, truth, sign)
        q_map = quality(peak, peak_head, truth, sign)
        case[str(n)] = dict(actual=q, peak=q_map, predicted=log['q'], cpu=round(elapsed, 6),
                            used_dp=bool(log['work']['knapsack_steps']),
                            neutral=sum(c == 0 for a, b, c in spec[1]))
    return case


def main():
    cases = [simulate(j, m) for j in range(4) for m in (1, 2)]
    cases.extend(simulate(0, m) for m in (0, -1, 3))
    print(json.dumps(dict(cases=cases, process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                     sort_keys=True, separators=(',', ':')))


if __name__ == '__main__':
    main()
