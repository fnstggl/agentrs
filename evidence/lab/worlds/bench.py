"""Small observable console. Machine truth, bindings and potential outcomes stay here.
The last column in time is the current setting or a paid lamp reading.
"""
from dataclasses import dataclass
from ..schema import View,Goal,require,uint,command
from ..port import columns,table,PRESS,RESET,SAMPLE,STOP

READ=(SAMPLE,())
HOME=(RESET,())


def press(j):
    return PRESS,(j,)


def bits(x,n):
    return tuple((x>>j)&1 for j in range(n))


def pack(a):
    return sum(int(b)<<j for j,b in enumerate(a))


def circuit(fn):
    return pack(fn(x) for x in range(64))


def output(rule,x):
    return (rule>>x)&1


def direct(w,b=0):
    return circuit(lambda x: ((x>>w)&1)^b)


def pairs(order):
    return tuple(tuple(order[k:k+2]) for k in range(0,6,2))


def commission(order):
    return tuple(sum((1<<u | 1<<v)*b for (u,v),b in zip(pairs(order),bits(i,3)))
                 for i in range(8))


@dataclass(frozen=True,slots=True)
class World:
    # bit i of each lamp rule gives its output at setting i
    laws:tuple=tuple(direct(i) for i in (0,2,4))
    rows:tuple=commission(range(6))
    movement:tuple=tuple(range(64))  # latched button mask -> net movement
    goal:int=0
    target:int=0
    fees:tuple=(5,30,20)
    initial:tuple=()  # old laws for commissioning, when different
    extra:tuple=()  # distractor lamps only
    base:int=0

    def __post_init__(self):
        require(len(self.laws)==3 and len(self.rows)==8 and len(self.movement)==64)
        require(self.movement[0]==0 and uint(self.goal) and self.goal<3 and self.target in (0,1))
        require(all(uint(x) and x<64 for x in self.rows+self.movement+(self.base,)))
        require(not self.initial or len(self.initial)==3)
        require(len(self.fees)==3 and all(map(uint,self.fees)))
        require(all(type(n) is int and 0<=n<2**64 for n in self.laws+self.initial+self.extra))

    def lamps(self,x,old=False):
        rules=(self.initial if old and self.initial else self.laws)+self.extra
        return tuple(output(t,x) for t in rules)

    def position(self,buttons):
        return self.base^self.movement[buttons]

    def correct(self,x):
        return output(self.laws[self.goal],x)^self.target


class Console:
    def __init__(self,world,cap=16):
        require(uint(cap) and cap<=16)
        self.w,self.cap=world,cap

    def reset(self):
        self.buttons=0
        self.left=self.cap
        self._frozen=None
        self.observed=set(self.w.rows)
        self.base=columns([bits(x,6) for x in self.w.rows],
                          [self.w.lamps(x,True) for x in self.w.rows])
        self.actions=tuple(press(j) for j in range(6))+(READ,HOME,STOP)
        p,s,r=self.w.fees
        self.prices=(p,)*6+(s,r,0)
        return self._publish(False)

    def _publish(self,measured,stopped=False):
        x=self.w.position(self.buttons)
        lamps=self.w.lamps(x) if measured else (-1,)*(3+len(self.w.extra))
        if measured:
            self.observed.add(x)
        items=tuple((h,v+(z,)) for (h,v),z in zip(self.base,bits(x,6)+lamps))
        live=self.left>0 and not stopped
        self.view=View(items,Goal(6+self.w.goal,self.w.target),
                       self.actions if live else (),self.prices if live else (),self.left)
        return self.view

    def observe(self):
        return self.view

    def step(self,a):
        require(command(a) and a in self.view.legal)
        price=self.prices[self.actions.index(a)]
        if a[0]==PRESS:
            self.buttons^=1<<a[1][0]
        elif a==HOME:
            self.buttons=0
        self.left-=1
        return self._publish(a==READ,a==STOP),price

    def commit(self,artifact):
        require(not self.view.legal and self._frozen is None)
        self._frozen=table(artifact)

    def act(self,word):
        require(self._frozen is not None and uint(word) and word<64)
        return self._frozen[word]
