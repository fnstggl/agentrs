"""Additional competitive restart. Keep both original discrete fits."""
import sys
from .records import read,archive,measure
from .solve import unit,release
from .refine import solve_both


def refit(x,y):
    z,fee=measure(solve_both,x,y)
    return dict(refined=release(z['peak'],fee),consensus=release(z['distilled'],fee)),dict(work=z['work'])


if __name__=='__main__':
    for b in sys.argv[1:]:
        t=read('buy-'+b)
        archive('refine-'+b,lambda g,k:unit(t[g,k],refit))
