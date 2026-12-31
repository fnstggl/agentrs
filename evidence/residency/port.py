"""Public requests reset all local state. One integer per file access."""
from lab.graph import check

OPEN=[[0]*16,[0,1]*8]
DISTINGUISH=[0,1,0,2,0,3,0,4]+[0]*8
SPACE=(16,17,18)


def validate(x):
    check(type(x) is list and len(x)==16 and all(type(v) is int and 0<=v<20 for v in x))


def collision():
    return [[0,1,2,0],[3,1,2,0]]
