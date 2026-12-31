"""Separate general reconstruction with posterior projection and two controls."""
import sys
from .review.alt import solve
from .challenge import unit
from .records import archive,read


def other(t,z):
    r=unit(t,z,solve,('mixture','minimum','medoid'))
    r['arms']={'alt-'+k:v for k,v in r['arms'].items()}
    return r


if __name__=='__main__':
    for b in sys.argv[1:]:
        t,z=read('buy-'+b),read('base-'+b)
        archive('alt-'+b,lambda g,k:other(t[g,k],z[g,k]))
