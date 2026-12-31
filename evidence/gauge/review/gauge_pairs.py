"""Post hoc paired limitations under shared stochastic choices and identical prefixes."""
from fractions import Fraction
from math import gcd
import numpy as np
if __package__:
    from . import gauge_source as a
else:
    import gauge_source as a


def line(x,y):
    # Minimize sum |y_i - m x_i - c| over |m|<=1 and arbitrary c.
    best = None
    x,y = np.asarray(x,np.int64).ravel(),np.asarray(y,np.int64).ravel()
    for d in range(1,65):
        for p in range(-d,d+1):
            if gcd(p,d)!=1:
                continue
            v = y*d-p*x
            c = int(np.partition(v,len(v)//2)[len(v)//2])
            value = Fraction(int(np.abs(v-c).sum()),d)
            if best is None or value<best[0]:
                best = (value,p,d,c)
    return best


def floor(f,h):
    x,y = np.array(f['z']),np.array(h['z'])
    a.check(f['x']==h['x'] and (f['a'],f['b'])==(h['a'],h['b']),'common task inputs')
    early = int(np.abs(x-y).sum())
    direct,reverse = line(x,y),line(y,x)
    error,p,d,c = min(direct,reverse)
    scale = Fraction(abs(f['b']),3200*2*x.size)
    return dict(early=str(early*scale),late=str(error*scale),
                upper_quality=[1-float(early*scale),1-float(error*scale)],
                line=dict(swap=(reverse<direct),slope_num=p,intercept_num=c,den=d))


def limits():
    goals = a.read('goals')
    results = {}
    solved = {}
    for buyer in a.BUYERS:
        records = a.read('tapes-'+buyer)
        locked = a.read('fit-'+buyer)
        matches = []
        for i in range(3,40,5):
            f,h = records[i:i+2]
            if (f['x'][:16],f['y'][:16])!=(h['x'][:16],h['y'][:16]):
                continue
            left,right = locked[i:i+2]
            checks = [k for k in left['arms'] if not k.endswith('-cold')]
            a.check(all(left['arms'][k]['sha']==right['arms'][k]['sha'] for k in checks),'graph lock')
            if f['g'] not in solved:
                solved[f['g']] = floor(goals[i],goals[i+1])
            matches.append(dict(group=f['g'],frozen_programs=len(checks),**solved[f['g']]))
        results[buyer] = matches
    return results


if __name__=='__main__':
    print(a.canonical(limits()).decode())
