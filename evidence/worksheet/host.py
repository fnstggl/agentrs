"""Local worksheet renderer. Use only the bounded public port for acquisition."""
from itertools import permutations
from random import Random
import sqlite3
from lab.graph import check

KINDS = ('keep', 'invert', 'simple', 'current', 'history')
OPEN = tuple(tuple(((value,)*8 for _ in range(8))) for value in (0, 3))


def systems(group):
    r = Random(1512901+group)
    pairs = tuple(r.sample(list(permutations(range(8), 2)), 7))
    leaves = tuple(r.sample(range(8), 8))
    flip, simple = r.randrange(2), r.randrange(8)
    return dict(keep=('simple', (), (0,), 0), invert=('simple', (), (0,), 1),
                simple=('simple', (), (simple,), flip), current=('current', pairs, leaves, flip),
                history=('history', pairs, leaves, flip))


def generate(r, height, balanced=False):
    if not balanced:
        return tuple(tuple(r.randrange(4) for _ in range(8)) for _ in range(height))
    check(height == 8)
    columns = []
    for _ in range(8):
        col = list(range(4))*2
        r.shuffle(col)
        columns.append(col)
    return tuple(zip(*columns))


def blind(group, mode):
    check(mode in ('uniform', 'balanced'))
    r = Random((1522901 if mode == 'uniform' else 1532901)+group)
    return OPEN + tuple(generate(r, 8, mode == 'balanced') for _ in range(30))


def goals(group):
    r = Random(1542901+group)
    return tuple(generate(r, 24) for _ in range(32))


def sql(system):
    law, pairs, leaves, flip = system
    check(law in ('simple', 'current', 'history') and flip in (0, 1))
    check(all(type(i) is int and i in range(8) for i in leaves))
    check(all(type(i) is int and i in range(8) for pair in pairs for i in pair))
    def term(i):
        if law == 'simple':
            return f'w.c{leaves[0]}'
        if i >= 7:
            return f'w.c{leaves[i-7]}'
        a, b = pairs[i]
        right = (f'w.c{b}' if law == 'current' else
                 f'coalesce((select h.c{b} from cells h where h.sheet=w.sheet and h.line=w.t{b}),0)')
        return f'(case when w.c{a} < {right} then {term(2*i+1)} else {term(2*i+2)} end)'
    refs = ','.join(f'max(line) filter (where c{j}<>0) over old as t{j}' for j in range(8))
    expr = term(0)
    if flip:
        expr = '3-'+expr
    return (f'with w as (select *, {refs} from cells window old as '
            '(partition by sheet order by line rows between unbounded preceding and 1 preceding)) '
            f'select {expr} from w order by sheet,line')


def render(system, sheets):
    count = len(sheets[0])
    check(all(len(s) == count for s in sheets))
    db = sqlite3.connect(':memory:')
    try:
        db.execute('create table cells(sheet,line,c0,c1,c2,c3,c4,c5,c6,c7,primary key(sheet,line))')
        db.executemany('insert into cells values(?,?,?,?,?,?,?,?,?,?)',
                       [(k, i, *row) for k, s in enumerate(sheets) for i, row in enumerate(s)])
        y = tuple(a for a, in db.execute(sql(system)))
        check(len(y) == count*len(sheets))
        return tuple(y[i:i+count] for i in range(0, len(y), count))
    finally:
        db.close()


def port(system):
    paid = []
    def submit(book):
        check(len(paid) < 32 and type(book) is tuple and len(book) == 8)
        check(all(type(row) is tuple and len(row) == 8 and
                  all(type(v) is int and v in range(4) for v in row) for row in book))
        reply = render(system, [book])[0]
        paid.append((book, reply))
        return reply
    return submit, paid
