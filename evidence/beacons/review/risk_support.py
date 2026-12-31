"""Deterministic support refinement of online goal uncertainty."""
from math import log
from fractions import Fraction as F
from pathlib import Path
import json


def limit(t,agreement):
    # t earlier polls. At most t-1 (t-2) informative signs.
    ratio=3**max(0,t-1-int(agreement))
    low=F(3-ratio,3+ratio)
    high=F(3*ratio-1,3*ratio+1)
    return max(F(0),-low,(1-2*low)/4,(2*high-1)/4)


def interval(m,lo,hi,n):
    # Union over 40 original coefficients plus 12 sharpened intervals.
    r=hi-lo
    p=(m-lo)/r
    if not 0<=p<=1:
        raise ArithmeticError('outside support')
    def side(endpoint):
        a,b=p,endpoint
        for _ in range(52):
            q=(a+b)/2
            if q in (0,1):
                break
            kl=(p*log(p/q) if p>0 else 0)+((1-p)*log((1-p)/(1-q)) if p<1 else 0)
            if n*kl>log(2080):
                b=q
            else:
                a=q
        return lo+r*b
    return [side(0),side(1)]


def report():
    data=json.loads(Path(__file__).with_name('online_risk.json').read_text())
    n=data['histories']
    out={}
    for tag,v in data['values'].items():
        b=float(sum(limit(t,tag.startswith('Agreement')) for t in range(24))/24)
        d=out[tag]=dict(gain_support_upper=b)
        for key in ('online_continuous','online_ternary','ternary_gain'):
            low,high=(0,b) if key=='ternary_gain' else (.75,1.)
            d[key]=interval(v[key]['mean'],low,high,n)
    return out


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
