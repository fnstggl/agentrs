"""Synthetic observability and delayed-recurrence checks. No measured cases."""
from itertools import product
import json
import numpy as np
if __package__:
    from .read_world import require,scalar,signal,sha
else:
    from read_world import require,scalar,signal,sha


def fixture(a,b):
    row=list(range(5))+[a,b,1,2,3]
    return [2,[row]*8,[]],[3,[row]*8,[1,0,1,2,3]],[3,[row]*8,[2,0,1,2,3]]


def check():
    tests=[]
    for a,b in product(range(1,4),repeat=2):
        fade,one,two=fixture(a,b)
        query=[32*(2+int(a==3))+1,1,1]
        responses=[scalar(s,query) for s in (one,two)]
        require(responses[0][:2]==responses[1][:2])
        require(responses[0][2]>0 and responses[1][2]==0)
        step=[33,1]
        require(scalar(fade,step)[1]==2 and scalar(one,step)[1]==1)
        tests.append([a,b,query,responses])
    a=[0,1,2,3,4]+[1]*5
    b=[0,1,2,3,4]+[3]*5
    s=[3,[a,b]+[a]*6,[1,0,1,2,3]]
    w=[[65,1025,1],[1,1025,1]]
    z,q=signal(s,w)
    require(z.tolist()==[[0,0,1],[0,0,0]])
    require((q[:,1,:5]==0).all() and (q[0,1,5:]!=q[1,1,5:]).any())
    return dict(speed_cases=tests,states=q[:,1].tolist(),commands=w,values=z.tolist(),profile=sha(s))


if __name__=='__main__':
    print(json.dumps(check(),sort_keys=True,indent=2))
