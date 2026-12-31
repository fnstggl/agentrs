"""Arithmetic certificate for the triple acquisition policy. No site data."""
from itertools import combinations_with_replacement
from math import erfc,factorial,prod,sqrt
import json


def untouched():
    slots=(s for s in combinations_with_replacement(range(7),6) if sum(s)==17)
    return min(factorial(17)//(prod(factorial(t) for t in s)*factorial(s.count(6))) for s in slots)


def numbers(ramp,high,maximum):
    sigma=.12
    fixed=[0,9,ramp,high,high,0,high,high]
    mean=sum(fixed)/len(fixed)
    denom=1+sum((b-mean)**2 for b in fixed)
    sign=erfc(24/(sqrt(2)*sigma))
    mode=erfc(5/(2*sigma))
    query=48*erfc(.9/(2*sigma))
    bias=.1*maximum/denom
    risk=[]
    for t in (0,maximum):
        sd=sigma*sqrt(1/len(fixed)+(t-mean)**2/denom)
        risk.append(erfc((.8-bias)/(sqrt(2)*sd)))
    return dict(fixed=fixed,maximum=maximum,bias=bias,reading_risk=query,
                head_endpoints=risk,all_hits_lower=1-sign-mode-query-sum(risk))


if __name__=='__main__':
    print(json.dumps(dict(completions=untouched(),Delta=numbers(30,90,216),
                          Trend=numbers(12,108,262)),sort_keys=True,separators=(',',':')))
