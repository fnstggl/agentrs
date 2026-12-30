"""Post-hoc behavior intersections only. Neither transcripts nor scores are used."""
from itertools import product
import json
from random import Random


def iid(name, n):
    r = Random(name + '/device')
    return [tuple(r.randrange(n) for _ in range(3)) for _ in range(n)], [r.randrange(2) for _ in range(n)], 0


def evaluation(law, i):
    name = f'splice/test-pair/{law}/{i}'
    if law != 'copy':
        return iid(name, int(law[-1]))
    r = Random(name + '/device')
    operations = list(range(3))
    r.shuffle(operations)
    measure, polarity = r.randrange(4), r.randrange(2)
    table, read = [], []
    for a,b in product((0, 1), repeat=2):
        next_states = [2 * (a ^ 1) + b, 3*a, 0]
        table.append(tuple(next_states[o] for o in operations))
        read.append((a, b, 1 ^ a ^ b, a*b)[measure] ^ polarity)
    return table, read, r.randrange(4)


def agree(first, second):
    """Every nonempty word is represented by the target of a product edge."""
    ta, la, a = first
    tb, lb, b = second
    todo, seen = [(a,b)], {(a,b)}
    for x,y in todo:
        for i,j in zip(ta[x], tb[y], strict=True):
            # Crucially this comparison runs even on edges returning to reset.
            if la[i] != lb[j]:
                return False
            if (i,j) not in seen:
                seen.add((i,j))
                todo.append((i,j))
    return True


def canonical(device):
    """Independent finite-depth color refinement and reachable renumbering."""
    rows, labels, start = device
    ids = labels.copy()
    for _ in range(len(rows)):
        keys = [(ids[i], *(ids[v] for v in edges)) for i, edges in enumerate(rows)]
        classes = sorted(set(keys))
        ids = [classes.index(k) for k in keys]
    order, access, code = {}, [], []
    def edge(x):
        grp = ids[x]
        if grp not in order:
            order[grp] = len(order)
            access.append(x)
        return order[grp]
    code.append(tuple(map(edge, rows[start])))
    for s in access:
        code.append((labels[s], *map(edge, rows[s])))
    return tuple(code)


def audit():
    train = [iid(f'splice/course/{i}/{j}', 3 + (j % 2)) for i in range(256) for j in range(32)]
    keys = list(map(canonical, train))
    answer = {}
    for law in ('iid3', 'iid4', 'copy'):
        matches = []
        for i in range(32):
            query = evaluation(law, i)
            signature = canonical(query)
            occurred = False
            for ref, key in zip(train, keys, strict=True):
                direct = agree(ref, query)
                if direct != (signature == key):
                    raise ValueError('product and refinement disagree')
                occurred |= direct
            matches.append(occurred)
        answer[law] = dict(count=sum(matches), matches=matches)
    return answer


if __name__ == '__main__':
    print('{\n' + ',\n'.join('  ' + json.dumps(law) + ': ' + json.dumps(found)
                              for law, found in audit().items()) + '\n}')
