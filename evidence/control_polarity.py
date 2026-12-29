"""Post hoc replay for sign split. Uses training code unchanged."""
import json
import numpy as np
import control_actor as model
from control_rig import assess,build


def replay(seed):
    saved=model.test
    out=[]
    def record(w,h):
        p=h.visible
        a=model.forward(w,p)[0].argmax(1)
        value=assess(h,a)[2]
        sign=h.bias[np.arange(len(a)),p.goal]
        out.append([float(value[sign==j].mean()) for j in [0,1]])
        return saved(w,h)
    try:
        model.test=record
        r=model.train(seed)
    finally:
        model.test=saved
    assert json.loads(json.dumps(r))==json.load(open("control_dev.json"))[seed-10]
    return out[-1]


if __name__=="__main__":
    print(json.dumps([replay(i) for i in range(10,18)]))
