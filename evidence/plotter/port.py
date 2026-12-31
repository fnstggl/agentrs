"""Public order constraints. No simulator access."""
from council.records import require

OPEN=[[0]*4,[1]*4]


def check(word,j):
    require(type(j) is int and 0<=j<32 and type(word) is list,'order')
    require(len(word)==(4 if j<2 else 32) and (j>=2 or word==OPEN[j]),'size')
    require(all(type(i) is int and 0<=i<48 for i in word),'key')


def valid(spec):
    m,p=spec
    require(type(m) is int and 0<=m<4 and type(p) is list,'spec')
    require(all(type(i) is int for i in p) and
            (p==[] if m<2 else sorted(p)==list(range(1,49))),'displacements')
