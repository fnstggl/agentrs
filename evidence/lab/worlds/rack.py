"""Development host. Only the final bit of a journey is observable.

The high bit is oldest. Every assignment reads the pre-command state.
Device handles, command roles and transition tables belong to the judge.
"""
from operator import index
from random import Random


def device(h, j, kind):
    if type(h) is not int or type(j) is not int:
        raise TypeError('integer history and job required')
    if kind not in ('keep', 'relabel', 'sensor', 'wire', 'interaction', 'double'):
        raise ValueError('unknown variant')
    hist = Random(f'rack/actions/{h}')
    order = hist.sample(range(4), 4)
    permutations = [hist.sample(range(6), 6)]
    while len(permutations) < 2:
        candidate = hist.sample(range(6), 6)
        if candidate != permutations[0]:
            permutations.append(candidate)

    # Draw the same edits across variants before selecting which to use.
    rng = Random(f'rack/change/{h}/{j}')
    sensor = rng.randrange(5) if kind == 'sensor' else 5
    edits = {}
    for side in rng.sample(range(2), 2):
        dst = rng.randrange(6)
        other = rng.choice([i for i in range(6) if i != permutations[side][dst]])
        edits[side] = dst, other, rng.randrange(3), rng.randrange(2)
    first = next(iter(edits))

    def permute(state, side):
        bits = [(state >> i) & 1 for i in permutations[side]]
        if kind == 'double' or (kind in ('wire', 'interaction') and side == first):
            dst, other, op, flip = edits[side]
            x, y = bits[dst], (state >> other) & 1
            if kind == 'wire':
                bits[dst] = y
            else:
                y ^= flip
                bits[dst] = (x & y, x | y, x ^ y)[op]
        return sum(bit << i for i, bit in enumerate(bits))

    graph, labels = [], []
    for s in range(64):
        moved = (s << 1) & 63
        row = [moved, moved | 1, permute(s, 0), permute(s, 1)]
        graph.append([row[i] for i in order])
        labels.append(((s >> sensor) & 1) ^ int(kind == 'relabel'))
    return dict(graph=graph, labels=labels)


def read(device, w):
    state = 0
    for a in w:
        key = index(a)
        if isinstance(a, bool) or not 0 <= key < 4:
            raise ValueError('expected an action in 0..3')
        state = device['graph'][state][key]
    return device['labels'][state]
