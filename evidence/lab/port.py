"""Trusted host only. The fixture costs 30 milli-reward per intervention."""
import numpy as np
import control_rig as rig
from .schema import View, Goal, require, command

PRESS, FINISH, SAMPLE, RESET, PRESS_READ = range(5)
STOP=(FINISH,())


def table(data):
    require(type(data) in (list,tuple) and len(data)==64 and
            all(type(x) is int and x in (0,1) for x in data))
    return tuple(data)


def columns(x,y):
    return tuple((k, (int(k>=6),)+tuple(map(int,a))) for k,a in enumerate(np.c_[x,y].T))


class FixturePort:
    def __init__(self, host, index=0):
        p=host.visible
        i=slice(index,index+1)
        self._h=rig.Host(rig.Public(p.x[i],p.y[i],p.goal[i]),host.wire[i],host.bias[i])

    def reset(self):
        p=self._h.visible
        self._frozen=None
        self.view=View(columns(p.x[0],p.y[0]),Goal(6+int(p.goal[0]),0),
                       tuple((PRESS_READ,(k,)) for k in range(6))+(STOP,),(30,)*6+(0,),1)
        return self.view

    def observe(self):
        return self.view

    def step(self,a):
        v=self.view
        require(command(a) and a in v.legal)
        i=v.legal.index(a)
        x,y=rig.intervene(self._h,np.array([i]))
        items=tuple((h,z+(int(bit),)) for (h,z),bit in zip(v.items,np.r_[x[0],y[0]]))
        self.view=View(items,v.goal,(),(),0)
        return self.view,v.prices[i]

    def commit(self,artifact):
        require(not self.view.legal and self._frozen is None)
        self._frozen=table(artifact)

    def cases(self):
        require(self._frozen is not None)
        p=self._h.visible
        g=int(p.goal[0])
        w=int(self._h.wire[0,g])
        b=int(self._h.bias[0,g])
        ok,bias=rig.hypotheses(p)
        alt=next(j for j in range(6) if j!=w and ok[0,j])
        for x in range(64):
            y=((x>>w)&1)^b
            if y!=(((x>>alt)&1)^int(bias[0,alt])):
                yield x,y
