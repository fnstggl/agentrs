"""Isolated model adapter. Executed from a temporary source directory via -I.
Only data crosses stdin. The supplied reader is a calibration control.
"""
import json
from pathlib import Path
import sys
import importlib.util
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from schema import load,dump,Decision,View,LIMIT,require


def rows(v):
    data=dict(v.items)
    x=np.asarray([data[j][1:] for j in range(6)],dtype=np.int8)
    y=np.asarray(data[v.goal.handle][1:],dtype=np.int8)
    return x,y


def distribution(v,weights):
    # Exact single-board arithmetic of control_power.forward.
    x,y=rows(v)
    def bias(z):
        return np.concatenate([z,np.ones_like(z[...,:1])],-1)
    z=bias(np.stack((2*x-1,np.broadcast_to(2*y-1,x.shape)),axis=-1).astype(float))
    a,b,c=weights
    u=np.tanh(z@a)
    q=bias(np.tanh(bias(u.mean(1)**2)@b))
    score=np.append((q@c)[:,0],0.)
    r=np.asarray([score[args[0] if args else 6] for _,args in v.legal])
    p=np.exp(r-r.max())
    return p/p.sum(),r


def consistent(v):
    x,y=rows(v)
    b=x[:,0]^y[0]
    return np.flatnonzero(((x^b[:,None])==y).all(1)),b


def before(v,w):
    p,scores=distribution(v,w)
    x,_=rows(v)
    paths,b=consistent(v)
    # Forecast each rival's lamp bit, in candidate order, before payment.
    f=tuple(tuple(int(x[j,0]^int(args==(int(j),))^b[j]) for j in paths)
            for _,args in v.legal)
    return dump(Decision(v.legal[int(p.argmax())],f)),p.tolist(),scores.tolist()


def after(v):
    js,b=consistent(v)
    j=int(js[0])
    return [int(((word>>j)&1)^b[j]) for word in range(64)]


def main():
    assert all(importlib.util.find_spec(x) is None for x in
               ('lab','control_rig','control_power','judge','port'))
    line=sys.stdin.readline(LIMIT+1)
    require(len(line)<=LIMIT)
    w=[np.asarray(x,float) for x in json.loads(line)]
    print('isolated',flush=True)
    while line:=sys.stdin.readline(LIMIT+1):
        v=load(line,View)
        reply=before(v,w) if v.legal else after(v)
        print(json.dumps(reply,separators=(',',':'),allow_nan=False),flush=True)


if __name__=='__main__':
    main()
