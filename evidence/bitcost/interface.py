"""Token format and metering only. No private simulator context."""
from math import isfinite


def validate(word,maxsize=10):
    if type(word) is not list or len(word)>maxsize or any(
            type(j) is not int or not 0<=j<576 for j in word):
        raise ValueError('records')


def opening():
    return [[],[15]]


def check(x,y):
    if type(x) is not list or type(y) is not list or len(x)!=len(y) or (
            len(x) not in (16,32) or x[:2]!=opening() or not all(map(isfinite,y))):
        raise ValueError('price tape')
    for w in x:
        validate(w)


def costs(words):
    n,r = len(words),sum(map(len,words))
    return dict(resets=n,requests=n,actions=r+2*n,records=r,fields=2*r)
