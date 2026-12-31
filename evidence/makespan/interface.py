"""Public scheduling prices and action meter."""
from math import isfinite


def validate(line,n=10):
    if type(line) is not list or len(line)>n or any(type(t) is not int or not 0<=t<192 for t in line):
        raise ValueError('order')


def opening():
    return [[],[7]]


def check(x,y):
    if not (type(x) is list and type(y) is list and x[:2]==opening()
            and len(x)==len(y) and len(x) in (16,32) and all(map(isfinite,y))):
        raise ValueError('schedule')
    for word in x:
        validate(word)


def costs(x):
    m,n = sum(map(len,x)),len(x)
    return dict(jobs=m,fields=2*m,resets=n,requests=n,actions=m+2*n,
                duration=sum(1+t%8 for w in x for t in w))
