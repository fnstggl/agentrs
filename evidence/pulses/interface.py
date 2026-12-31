"""Public pulse protocol. No keys, labels or scoring operations."""
from math import isfinite


def validate(line,n=10):
    if type(line) is not list or len(line)>n or any(type(t) is not int or not 0<=t<64 for t in line):
        raise ValueError('trace')


def opening():
    return [[],[0]]


def check(x,y):
    if not (type(x) is list and type(y) is list and x[:2]==opening() and
            len(x)==len(y) and len(x) in (16,32) and all(map(isfinite,y))):
        raise ValueError('purchases')
    for word in x:
        validate(word)


def costs(x):
    n = len(x)
    m = sum(map(len,x))
    return dict(pulses=m,requests=n,resets=n,actions=m+2*n)
