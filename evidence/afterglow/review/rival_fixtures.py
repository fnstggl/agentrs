"""Isolated synthetic experiments for the conventional calibration method."""
import json
import random
import resource
import sys
import time

if __package__:
    from . import rival
else:
    import rival


def sample(s, mode):
    rng = random.Random(s)
    z = list(range(5))
    q = [rng.sample(z, 5) + rng.choices((1, 2, 3), k=5) for _ in range(8)]
    r = [rng.choice([k for k in z if k != j]) for j in z]
    gain = rng.uniform(.85, 1.15) * rng.choice((-1, 1))
    b = rng.uniform(-2, 2)
    if not mode:
        return [0, [], []], 1 - 2 * (s % 2), 0.
    if mode == 1:
        return [1, [q[0][:5]], []], gain, b
    return [mode, q, r if mode == 3 else []], gain, b


def predict(model, word):
    m, rows, old = model
    u = v = [0] * 5
    y = []
    for w in word:
        p, x, h = w // 1024, w // 32 % 32, w % 32
        a = list(range(5)) if not m else rows[0] if m == 1 else rows[p]
        bit = [(x >> k) & 1 for k in a[:5]]
        if m < 2:
            u = [8 * q for q in bit]
        else:
            t = [(u[j] + v[old[j]] + 1) // 2 for j in range(5)] if old else u
            v, u = u, [(t[j] * (4-z) + 8*z*bit[j] + 2) // 4
                       for j, z in enumerate(a[5:])]
        y.append(sum(k for j, k in enumerate(u) if h >> j & 1))
    return y


def linearfit(m, x, y):
    r = [v for w in x for v in predict(m, w)]
    obs = sum(y, [])
    z0 = sum(r) / len(r)
    y0 = sum(obs) / len(obs)
    g = (sum((v-y0) * (z-z0) for z, v in zip(r, obs)) /
         max(sum((z-z0)**2 for z in r), 1e-20))
    return g, y0 - z0 * g


def episode(s, m, active):
    rng = random.Random(3160000+s)
    truth, g, b = sample(s, m)

    def ask(w):
        return [v*g + b + rng.gauss(0, .8) for v in predict(truth, w)]

    if active:
        t = time.process_time()
        tape = rival.buyer(ask)
        buyer_cost = time.process_time()-t
        x, y = tape['x'], tape['y']
        assert len(tape['events']) == len(x) == len(y) == 32
        for i, f in enumerate(tape['events']):
            assert f['before'] == rival._hash([x[:i], y[:i], x[i]])
        json.dumps(tape, allow_nan=False)
    else:
        buyer_cost = 0.
        seq = random.Random(3170000+s)
        x = rival.OPEN + [[1024 * (k % 8) + seq.randrange(1024)
                           for _ in range(6)] for k in range(30)]
        y = [ask(w) for w in x]
    a = random.Random(9253330+s)
    goals = [[a.randrange(8192) for _ in range(n)]
             for n in (12, 16) for _ in range(64)]
    target = [v*g+b for u in goals for v in predict(truth, u)]
    first = None
    for cap in (16, 32):
        t = time.process_time()
        model, w = rival.solve(x[:cap], y[:cap])
        secs = time.process_time()-t
        json.dumps([model, w], allow_nan=False)

        def score(z):
            gain, d = linearfit(z, x[:cap], y[:cap])
            v = [q*gain+d for u in goals for q in predict(z, u)]
            return round(sum(max(0., 1.-abs(q-r)/8) for q, r in zip(v, target))/len(target), 6)

        def errors(u, v):
            return sum(a != b for a, b in zip(u, v)) if len(u) == len(v) else None

        if cap == 16:
            first = model
        result = dict(seed=s, active=active, law=m, cap=cap, selected=model[0],
                      exact=truth == model, entries=errors(sum(truth[1], []), sum(model[1], [])),
                      older=errors(truth[-1], model[-1]), picked=score(model),
                      peak=score(w['peak']), known=score(truth), frozen=score(first),
                      joined=w['joined_rows'], candidates=w['candidates'])
        yield result, secs, buyer_cost


if __name__ == '__main__':
    data = []
    clock = {'buyer': 0, '16': 0, '32': 0}
    for active in (False, True):
        for seed in range(16604, 16610):
            for mode in (range(4) if active else (2, 3)):
                for record, seconds, policy in episode(seed, mode, active):
                    cap = str(record['cap'])
                    clock[cap] = max(clock[cap], seconds)
                    clock['buyer'] = max(clock['buyer'], policy)
                    data.append(record)
    clock['peak_KiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(data, sort_keys=True, separators=(',', ':')))
    print(json.dumps(clock, sort_keys=True), file=sys.stderr)
