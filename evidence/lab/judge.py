"""Isolated binary action scorer. No agent or training imports."""
import json
import sys


def grade(table, cases):
    if (type(table) is not list or len(table)!=64 or
        any(type(x) is not int or x not in (0,1) for x in table)):
        return 0.0
    if not cases or any(not (0<=k<64 and target in (0,1)) for k,target in cases):
        raise ValueError('invalid challenge')
    return sum(table[k]==target for k,target in cases)/len(cases)


if __name__=='__main__':
    print(grade(*json.loads(sys.stdin.readline(65536))))
