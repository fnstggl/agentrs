"""Public command space. Integer indices are ordered by the two endpoint slots."""
from itertools import permutations
from lab.graph import check

OPEN=[[0]*24,[1]*24]
PAIRS=tuple(permutations(range(6),2))


def validate(row):
    check(type(row) is list and len(row)==24 and all(type(v) is int and 0<=v<30 for v in row))


def spec_ok(spec):
    m,p=spec
    check(type(m) is int and 0<=m<=3 and type(p) is list)
    check(all(type(i) is int for i in p) and (p==[] if m<2 else sorted(p)==list(range(30))))
