"""Disjoint engineering examples and a finite expectation for deployed queue scores."""
import json
import random
import resource
import time

import numpy as np

from backlog.review import rival


def play(spec, w, observe):
    key, gains, writes, readout = spec
    old = [0] * 3
    out = []
    for j, req in enumerate(w):
        kind, bit = divmod(req, 2)
        d = 2*bit-1
        if key >= 0:
            z = -5 if key == kind and key else 5
        else:
            z = sum(a*b for a, b in zip(old, readout))
        out.append(d*z)
        result = observe(j, d*z)
        if key < 0:
            cells = [0, d*gains[kind], *old]
            old = [cells[c] for c in writes[int(result > 0)]]
    return out


def head(spec, x, y):
    a = b = 1
    for word, replies in zip(x, y):
        levels = play(spec, word, lambda t, z: replies[t])
        for q, ans in zip(levels, replies):
            a *= 10+ans*q
            b *= 10-ans*q
    return 1 if a >= b else -1


def tables(spec, sign):
    key, loads, wires, readout = spec
    states = np.arange(125, dtype=np.int32)
    jobs = np.arange(28, dtype=np.int32)
    directions = 2*(jobs % 2)-1
    if key >= 0:
        levels = np.broadcast_to(np.where((jobs//2 == key) & (key != 0), -5, 5), (125, 28))
        dest = np.full((125, 28, 2), 62, np.int32)
    else:
        cells = ((states[:, None] // (5 ** np.arange(3))) % 5)-2
        levels = np.broadcast_to((cells @ np.array(readout))[:, None], (125, 28))
        sources = [0, directions*np.array(loads)[jobs//2], *[v[:, None] for v in cells.T]]
        dest = np.empty((125, 28, 2), np.int32)
        for y in (0, 1):
            dest[:, :, y] = sum((2+sources[c]) * 5**j for j, c in enumerate(wires[y]))
    return sign*levels*directions, dest


def quality(spec, fitted, truth, orientation):
    """Average over all fresh requests and host replies, conditional on fixed programs."""
    actual, host = tables(truth, orientation)
    predicted, client = tables(spec, fitted)
    error = np.abs(actual[:, None, :] - predicted[None, :, :]).mean(axis=2).ravel()
    # Both queues advance on the true host response, including the client queue.
    destination = (125*host[:, None] + client[None]).reshape(125*125, 56)
    probability = ((10 + actual[:, :, None] * np.array([-1, 1]))/560.).reshape(125, 56)
    dist = np.zeros(125*125)
    dist[62*126] = 1.
    total = 0.
    for t in range(24):
        assert abs(dist.sum() - 1.) < 1.e-11
        total += np.dot(dist, error)
        if t < 23:
            active = np.flatnonzero(dist)
            p = dist[active, None] * probability[active//125]
            dist = np.bincount(destination[active].ravel(), weights=p.ravel(), minlength=125*125)
    return 1-total/(16*24)


def synthetic(index, mode):
    g = random.Random(651347 + index)
    loads = [0, 2]+g.choices([-2, -1, 1, 2], k=12)
    stripe = g.randint(1, 13)
    h = g.choice([-1, 1])
    if mode in (0, 1):
        truth = [-1, loads, [[3, 4, 0] if mode else [2, 3, 4], [1, 2, 3]], [2, 1, 1]]
    else:
        truth = [stripe if mode == 4 else 0, [], [], []]
        if mode < 4:
            h = 1 if mode == 2 else -1
    g = random.Random(138151 + index)
    def ask(w):
        replies = []
        def see(t, level):
            replies.append(1 if g.random() < (.5+h*level/20) else -1)
            return replies[t]
        play(truth, w, see)
        return replies

    start = time.process_time()
    data = rival.active(ask)
    cpu = time.process_time()-start
    x, y = data['x'], data['y']
    assert x[:2] == [[1]*12, [0]*12]
    assert len(x) == len(y) == len(data['events']) == 32
    assert sorted(w[0]//2 for w in x[2:15]) == list(range(1, 14))
    assert data['work']['moves'] == 448 and data['work']['candidate_orders'] == 5304
    for j, event in enumerate(data['events']):
        assert event['before'] == rival.digest([x[:j], y[:j], x[j]])
        if j >= 2:
            assert min(event['information'], event['law'], event['median']) > -1e-9
            assert abs(sum(event['weights'])-1.) < 1.e-9
    result = dict(index=index, mode=mode, buyer_cpu=round(cpu, 6), sign=h,
                  transcript=rival.digest([x, y, data['events']]))
    for n in [16, 32]:
        a, b = x[:n], y[:n]
        start = time.process_time()
        spec, log = rival.solve(a, b)
        seconds = time.process_time()-start
        assert log['work']['assignments'] == 67108864
        assert abs(sum(log['mass'].values())-1.) < 1.e-9
        for r in log['effective']:
            assert abs(sum(r)-1.) < 1.e-9
        sign = head(spec, a, b)
        assert sign == log['calibrated']
        if spec[0] < 0:
            assert all(-2 <= g <= 2 for g in spec[1])
            assert sum(abs(q) for q in spec[3]) <= 4
            assert all(0 <= u <= 4 for w in spec[2] for u in w)
        peak = log['map']['spec']
        result[str(n)] = dict(cpu=round(seconds, 6), spec=spec, head=sign,
                              estimated=log['estimate'], actual=quality(spec, sign, truth, h),
                              peak=quality(peak, head(peak, a, b), truth, h),
                              true_mass=log['mass'][('Hold','Undo','Keep','Flip','Stripe')[mode]],
                              subproducts=log['work']['subproducts'])
    return result


def main():
    rows = [synthetic(i, m) for i in range(3) for m in (0, 1)]
    rows.extend(synthetic(0, m) for m in (2, 3, 4))
    print(json.dumps(dict(cases=rows, process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                     sort_keys=True, separators=(',', ':')))


if __name__ == '__main__':
    main()
