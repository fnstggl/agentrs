"""Run on the real chooser. Tests public equivalence and a known leak."""
from dataclasses import replace
import numpy as np
import control_rig as rig
from .port import FixturePort
from .schema import dump,require


def audit(pipe,leak=False):
    h=rig.build(128,907)
    p=h.visible
    i=np.arange(128)
    ok,b=rig.hypotheses(p)
    w=h.wire.copy()
    d=h.bias.copy()
    old=w[i,p.goal]
    alt=(ok & (np.arange(6)!=old[:,None])).argmax(1)
    w[i,p.goal]=alt
    d[i,p.goal]=b[i,alt]
    opposite=rig.Host(p,w,d)
    for k in i:
        a=FixturePort(h,k)
        u=a.reset()
        first=pipe.choose(u)
        logits=pipe.logits
        z=FixturePort(opposite,k)
        # Metadata and scoring order are host-only. Reverse public item order separately.
        z.filename='different/'+str(k)
        z.identity=10000-int(k)
        z.cases=lambda: iter([(1,0)])
        v=z.reset()
        if leak:
            v=replace(v,items=v.items+((42,(int(alt[k]),)),))
        require(dump(u)==dump(v))
        for q in (v,replace(v,items=v.items[::-1])):
            require(first==pipe.choose(q) and np.asarray(logits).tobytes()==np.asarray(pipe.logits).tobytes())
        # For every non-diagnostic action the response is also identical.
        for action in u.legal:
            if action[1] and ok[k,action[1][0]]:
                continue
            a.reset()
            z.reset()
            require(a.step(action)==z.step(action))
    return len(i)
