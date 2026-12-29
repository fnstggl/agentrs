"""Keep competing internal sign conventions until composed observations disambiguate them."""
from dataclasses import dataclass


from . import combine as C, assembly as A


@dataclass(frozen=True)
class Oriented:
    op: object
    sign: int

    def apply(self,a,b):
        return self.sign*A.step(self.op,a,b)


@dataclass(frozen=True)
class Alternatives:
    policies: tuple
    settings: tuple


def signs(ops,i):
    return tuple(Oriented(op,-1 if i&(1<<j) else 1) for j,op in enumerate(ops))


def conventions(ops,policy=C.Search()):
    if len(ops)!=2:
        raise ValueError("exactly two operations required")
    return Alternatives((policy,)*4,tuple(signs(ops,i) for i in range(4)))
