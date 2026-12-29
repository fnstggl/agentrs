"""Post hoc falsifier. Compare all action rankings including ties.
Any available move is one of five types. Skips after a read or a unique
fit expose only STOP in both arms. Same recurrent weights for tie breaks.
"""
import json
from itertools import combinations
import sys


def ranks(v,press,read):
    scores=[0,v['(True, False)']-read,v['(True, True)']-read,
            v['(False, False)']-(press+read),v['(False, True)']-(press+read)]
    return [(x>y)-(x<y) for x,y in combinations(scores,2)]


def check(data,reachable=False):
    fixed={'(True, False)':0.,'(True, True)':.5,'(False, False)':.1,'(False, True)':.3}
    counter=[]
    for h in data:
        for p,r in [(0,0),(.005,.03),(.005,.52)]:
            if reachable and r==.52:
                # Every high-price start has agreed predictions at the base.
                # Even the highest-value press falls below the combined fee.
                # If both versions stop, split-reading states are unreachable.
                if all(x['(True, False)']<r and max(x['(False, False)'],x['(False, True)'])<p+r
                       for x in (fixed,h['values'])):
                    continue
            if ranks(h['values'],p,r)!=ranks(fixed,p,r):
                counter.append((h['seed'],p,r))
    return counter


if __name__=='__main__':
    for name in sys.argv[1:]:
        with open(name) as f:
            data=list(map(json.loads,f))
        assert len(data)==8
        print(name, 'histories and fee pairs with a different ordering',check(data),
              'reachable differences',check(data,True))
