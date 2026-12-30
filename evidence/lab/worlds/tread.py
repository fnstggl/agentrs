"""Development host for a robot crossing a periodic 4 by 4 floor.

The public outcome of one journey is the terminal color only. Keep the
machine, terrain, seed and edit kind on the host side of the boundary.
"""
from operator import index
from random import Random


def _move(s, v):
    return ((s % 4 + v % 4) % 4) + 4 * ((s // 4 + v // 4) % 4)


def _independent(a, b):
    return ((a % 4) * (b // 4) - (a // 4) * (b % 4)) % 2 == 1


def _neg(v):
    return (-v % 4) + 4 * (-(v // 4) % 4)


# Every invertible change of basis takes the original commands to one
# of these ordered quadruples. In a reachable translation graph each
# state is a sum of commands. A rooted, command-preserving isomorphism
# therefore respects sums, so this test also excludes arbitrary renamings.
_BASES = tuple((a, _neg(a), b, _neg(b))
               for a in range(16) for b in range(16) if _independent(a, b))


def _wiring(h, j, kind):
    order = Random(f'tread/order/{h}').sample(range(4), 4)
    distance = dict(keep=0, relabel=0, practice=1, two=2, three=3)[kind]
    original = (1, 3, 4, 12)
    if not distance:
        return [original[k] for k in order]
    rng = Random(f'tread/map/{h}/{j}/{kind}')
    while True:
        vec = list(original)
        for k in rng.sample(range(4), distance):
            vec[k] = rng.randrange(1, 16)
        if len(set(vec)) < 4 or not any(_independent(a, b) for a in vec for b in vec):
            continue
        # Every one-edit graph keeps an opposite pair, for any wiring.
        if distance >= 2 and any(_neg(a) == b for i,a in enumerate(vec) for b in vec[:i]):
            continue
        # A true three-edit graph can have primitive moves only on one
        # original axis, otherwise a transverse basis can keep two moves.
        primitive = sum(_neg(a) != a for a in vec)
        if (distance == 2 and primitive < 3) or (distance == 3 and primitive != 2):
            continue
        if min(sum(a != b for a,b in zip(vec, base)) for base in _BASES) == distance:
            return [vec[k] for k in order]


def _terrain(h, j):
    rng = Random(f'tread/floor/{h}/{j}')
    labels = [0, 1] * 8
    while True:
        rng.shuffle(labels)
        # Exclude every nontrivial period. Some suffix can now distinguish
        # any pair of positions because all displacements are reachable.
        if all(any(labels[s] != labels[_move(s, v)] for s in range(16))
               for v in range(1, 16)):
            return labels


def device(history: int, job: int, kind: str):
    if type(history) is not int or type(job) is not int:
        raise TypeError('integer history and job required')
    if kind not in ('keep', 'relabel', 'practice', 'two', 'three'):
        raise ValueError('unknown kind')
    moves = _wiring(history, job, kind)
    labels = _terrain(history, job)
    if kind == 'relabel':
        labels = [1-y for y in labels]
    return dict(graph=[[_move(s,v) for v in moves] for s in range(16)], labels=labels)


def read(device, word):
    state = 0
    for command in word:
        key = index(command)
        if isinstance(command, bool) or not 0 <= key < 4:
            raise ValueError('command must be an integer in range(4)')
        state = device['graph'][state][key]
    return device['labels'][state]
