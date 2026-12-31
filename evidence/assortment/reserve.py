"""Independent reserved acquisitions. Retain the practice index and the actual new seed."""
from . import buy
from .records import archive


def unit(g,k,shift):
    t=buy.unit(g+shift,k,'rival')
    return dict(t,installation=t['g'],g=g)


if __name__=='__main__':
    archive('buy-late',lambda g,k:unit(g,k,2000))
