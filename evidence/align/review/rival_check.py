"""Disjoint offline checks of the reverse solver without a scoring or source import."""
import itertools
import json
import random
import resource
import time
from align.review import rival

LETTERS = tuple(itertools.combinations(range(10), 2))


def clean(spec, word):
    """Compute directly from a prefix DP with actual skip/edit costs."""
    start, labels = spec
    if not labels:
        return [int(c == start) for c in word]
    if start == [0] * 8:
        # LCS on a reference with a choice at each position.
        z = [0] * 9
        ans = []
        for c in word:
            v = [0]
            for j, label in enumerate(labels):
                v.append(max(v[-1], z[j + 1], z[j] + (c in LETTERS[label])))
            ans.append(v[-1])
            z = v
        return ans
    if start != [1] * 8:
        raise AssertionError('expected one of the two structural laws')
    # Edit distance with a free leading run of strokes.
    z = list(range(9))
    ans = []
    for c in word:
        v = [0]
        for j, label in enumerate(labels):
            v.append(min(v[-1] + 1, z[j + 1] + 1, z[j] + (c not in LETTERS[label])))
        ans.append(8 - v[-1])
        z = v
    return ans


def signed_error(spec, sign, x, y):
    return [abs(a * sign - b) for w, row in zip(x, y) for a, b in zip(clean(spec, w), row)]


def recorded(phase, g, mode):
    # Synthetic only. All phases use the same label draw. None use evaluation goals.
    stream = random.Random(567890 + g)
    true_word = [stream.randrange(45) for _ in range(8)]
    ref = [[mode] * 8, true_word]
    if mode == 2:
        ref = [g % 10, []]
    sign = -1 if (g + mode) % 2 else 1
    noise = [[stream.choice([-1, 0, 0, 1]) for _ in range(12)] for _ in range(32)]
    cursor = 0

    def read(word):
        nonlocal cursor
        row = [sign * a + b for a, b in zip(clean(ref, word), noise[cursor])]
        cursor += 1
        return row

    if phase == 'active':
        tick = time.process_time()
        data = rival.active(read)
        seconds = time.process_time() - tick
        x, y = data['x'], data['y']
        assert cursor == 32 and data['work']['moves'] == 448
        for i, event in enumerate(data['events']):
            assert event['purchase'] == i + 1
            assert event['before'] == rival.digest([x[:i], y[:i], x[i]])
        price = {'seconds': round(seconds, 6),
                 'vector_updates': data['work']['vector_updates'],
                 'proposal_count': data['work']['probes'],
                 'rescue_evaluations': data['work']['walk_fits']}
    else:
        n = 10 if phase == 'count' else 2
        x = [[k] * 12 for k in range(n)]
        for _ in range(32 - n):
            x.append(stream.sample(range(10), 10) + stream.choices(range(10), k=2))
        y = [read(w) for w in x]
        price = {}
    assert x[:2] == [[0] * 12, [1] * 12]
    return ref, sign, x, y, price


def score(phase, case, mode):
    ref, sign, x, y, work = recorded(phase, case, mode)
    result = dict(phase=phase, case=case, mode=mode, sign=sign, seal=rival.digest([x, y]),
                  buyer=work)
    for cap in (16, 32):
        a, b = x[:cap], y[:cap]
        tick = time.process_time()
        obj, log = rival.solve(a, b)
        seconds = time.process_time() - tick
        assert log['selected']['spec'] == obj
        for arm in ['peak', 'selected']:
            z = log[arm]
            if log['hard']:
                e = signed_error(z['spec'], z['sign'], a, b)
                assert max(e) <= 1 and sum(e) == z['loss']
        if log['complete']:
            e = signed_error(ref, sign, a, b)
            assert max(e) <= 1 and log['candidates'] > 0
            family = 2 * 45**8 if mode < 2 else 18 if ref[0] else 1
            assert log['top_weight'] * log['mass'] * family * 2.**sum(e) >= 1. - 1.e-9
            if log['candidates'] == 1:
                assert obj == ref and log['selected']['sign'] == sign
        result[str(cap)] = dict(selected=obj == ref, peak=log['peak']['spec'] == ref,
                                complete=log['complete'], hard=log['hard'],
                                size=log['candidates'], seconds=round(seconds, 6),
                                vector_updates=log['work']['vector_updates'],
                                rescue_evaluations=log['work']['walk_fits'])
    return result


def main():
    rows = []
    for phase, cases in [('active', 8), ('count', 3), ('spread', 3)]:
        for case in range(cases):
            for mode in [0, 1]:
                rows.append(score(phase, case, mode))
    for key in [0, 1, 7]:
        rows.append(score('active', key, 2))
    print(json.dumps(dict(cases=rows, process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                     sort_keys=True, separators=(',', ':')))


if __name__ == '__main__':
    main()
