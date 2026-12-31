"""A local synthetic log source. Only inspect receives a purchased partition."""
from itertools import combinations
from random import Random
import sqlite3

KINDS = ('keep', 'invert', 'reroute', 'branch', 'path')
BINARY = ('add', 'sub', 'min', 'max')
UNARY = ('lag', 'delta', 'sum3', 'min3', 'max3')


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _walk(tree, location=()):
    yield location
    if type(tree) is list:
        for side in (1, 2):
            yield from _walk(tree[side], location + (side,))


def _wrap(tree, selected, location=()):
    out = tree
    if type(tree) is list:
        out = [tree[0], _wrap(tree[1], selected, location+(1,)),
               _wrap(tree[2], selected, location+(2,))]
    return [selected[location], out] if location in selected else out


def systems(g):
    """Return five (expression, sign) instances. No pilot group is drawn on import."""
    r = Random(8261710+g)
    forest = list(range(6)) + [r.randrange(6)]
    r.shuffle(forest)
    while len(forest) > 1:
        i = r.randrange(len(forest)-1)
        item = [r.choice(BINARY), forest[i], forest[i+1]]
        forest[i:i+2] = [item]
    tree = forest[0]
    branch, path = [], []
    for a, b in combinations(_walk(tree), 2):
        # Preorder implies that only a can be a strict ancestor of b.
        options = path if b[:len(a)] == a else branch
        options.append((a, b))
    apart, nested = r.choice(branch), r.choice(path)
    names = r.choice(UNARY), r.choice(UNARY)
    sign = 1-2*r.randrange(2)
    channel = r.randrange(1, 6)
    return dict(keep=(0, 1), invert=(0, -1), reroute=(channel, sign),
                branch=(_wrap(tree, dict(zip(apart, names))), sign),
                path=(_wrap(tree, dict(zip(nested, names))), sign))


def initial(i):
    _check(type(i) is int and i in (0, 1), 'commissioning index')
    return [[3 if i and tick == 0 else 0 for _ in range(6)] for tick in range(8)]


def goals(g):
    r = Random(8361710+g)
    return [[[r.randrange(-3, 4) for _ in range(6)] for _ in range(13)] for _ in range(128)]


def _query(system):
    _check(type(system) in (list, tuple) and len(system) == 2, 'system')
    tree, sign = system
    _check(type(sign) is int and sign in (-1, 1), 'sign')
    layers = []
    ancestors = set()
    order = 'PARTITION BY lot ORDER BY tick'

    def emit(t):
        if type(t) is int:
            _check(0 <= t < 6, 'unknown reading')
            return 'c'+str(t)
        _check(type(t) is list and len(t) in (2, 3) and type(t[0]) is str, 'node')
        _check(id(t) not in ancestors, 'cyclic expression')
        ancestors.add(id(t))
        op = t[0]
        if op in BINARY:
            _check(len(t) == 3, 'binary arity')
            x, y = emit(t[1]), emit(t[2])
            if op == 'add':
                result = f'({x}+{y})'
            elif op == 'sub':
                result = f'({x}-{y})'
            else:
                fn = 'min' if op == 'min' else 'max'
                result = f'{fn}({x},{y})'
        else:
            _check(op in UNARY and len(t) == 2, 'window operation or arity')
            x = emit(t[1])
            if op in ('lag', 'delta'):
                prev = f'lag({x},1,0) OVER ({order})'
                expr = prev if op == 'lag' else f'({x}-{prev})'
            else:
                fn = {'sum3':'sum', 'min3':'min', 'max3':'max'}[op]
                expr = f'{fn}({x}) OVER ({order} ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)'
            # One CTE per window in postorder. Each uses only earlier columns.
            i = len(layers)
            prev = 'readings' if i == 0 else 'step'+str(i-1)
            result = 'w'+str(i)
            layers.append(f'step{i} AS (SELECT *, {expr} AS {result} FROM {prev})')
        ancestors.remove(id(t))
        return result

    value = emit(tree)
    source = 'step'+str(len(layers)-1) if layers else 'readings'
    prefix = 'WITH '+', '.join(layers)+' ' if layers else ''
    expression = value if sign == 1 else f'(-({value}))'
    return prefix+f'SELECT lot, tick, {expression} FROM {source} ORDER BY lot, tick'


def _evaluate(sql, lots):
    _check(type(lots) is list and len(lots) > 0 and type(lots[0]) is list, 'partitions')
    width = len(lots[0])
    _check(1 <= width <= 13, 'partition length')
    for lot in lots:
        _check(type(lot) is list and len(lot) == width, 'partition shape')
        for row in lot:
            _check(type(row) is list and len(row) == 6 and
                   all(type(v) is int and -3 <= v <= 3 for v in row), 'reading')
    db = sqlite3.connect(':memory:')
    try:
        db.execute('CREATE TABLE readings(lot,tick,c0,c1,c2,c3,c4,c5,'
                   'PRIMARY KEY(lot,tick)) WITHOUT ROWID')
        db.executemany('INSERT INTO readings VALUES (?,?,?,?,?,?,?,?)',
                       ((k, t, *row) for k, lot in enumerate(lots) for t, row in enumerate(lot)))
        answer = [[] for _ in lots]
        for lot, tick, value in db.execute(sql):
            _check(type(value) is int and len(answer[lot]) == tick, 'invalid SQL result')
            answer[lot].append(value)
        _check(all(len(seq) == width for seq in answer), 'incomplete SQL result')
        return answer
    finally:
        db.close()


def labels(system, lots):
    """Evaluate independent equal-length partitions in a fresh in-memory database."""
    return _evaluate(_query(system), lots)


def port(system):
    """Give one signed response per legal, complete eight-row partition."""
    sql = _query(system)
    purchases = 0

    def inspect(lot):
        nonlocal purchases
        _check(purchases < 32 and type(lot) is list and len(lot) == 8, 'purchase')
        if purchases < 2:
            _check(lot == initial(purchases), 'commissioning order')
        result = _evaluate(sql, [lot])[0]
        purchases += 1
        return result

    return inspect
