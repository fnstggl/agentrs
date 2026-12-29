"""The only shared wire types. Costs are integers in thousandths of reward.
Numbers do not authenticate provenance. Paired host audits check that separately.
"""
from dataclasses import asdict, dataclass, fields
import json
import math

VERSION = 1
LIMIT = 65536
Command = tuple[int,tuple[int,...]]
Features = tuple[float,...]


def require(condition):
    if not condition:
        raise ValueError("invalid lab message")


def uint(x):
    return type(x) is int and 0 <= x < 2**31


def vector(xs, n=512, lo=0):
    return type(xs) is tuple and lo <= len(xs) <= n


def number(x):
    return type(x) in (float,int) and abs(x) < 2**31 and math.isfinite(x)


def command(a):
    return (vector(a,2,2) and uint(a[0]) and vector(a[1],8)
            and all(map(uint,a[1])))


@dataclass(frozen=True, slots=True)
class Goal:
    handle: int
    target: int

    def __post_init__(self):
        require(uint(self.handle) and uint(self.target))


@dataclass(frozen=True, slots=True)
class View:
    items: tuple[tuple[int,Features],...]
    goal: Goal
    legal: tuple[Command,...]
    prices: tuple[int,...]
    remaining: int

    def __post_init__(self):
        require(type(self.goal) is Goal and uint(self.remaining))
        require(vector(self.items,256,1))
        for pair in self.items:
            require(vector(pair,2,2) and uint(pair[0]) and vector(pair[1],256,1))
            require(all(map(number,pair[1])))
        ids = {k for k,_ in self.items}
        require(len(ids)==len(self.items) and self.goal.handle in ids)
        require(vector(self.legal,256) and vector(self.prices,256))
        require(len(self.legal)==len(self.prices) and all(map(uint,self.prices)))
        require(all(command(a) for a in self.legal))
        require(len(set(self.legal))==len(self.legal))
        require(all(set(args)<=ids for _,args in self.legal))

    def padded(self, size, width):
        require(uint(size) and uint(width) and len(self.legal)<=size<=256 and width<=8)
        require(all(len(a)<=width for _,a in self.legal))
        extra = size-len(self.legal)
        rows = tuple((op,)+a+(-1,)*(width-len(a)) for op,a in self.legal)
        return rows+((-1,)*(width+1),)*extra,(True,)*len(rows)+(False,)*extra


@dataclass(frozen=True, slots=True)
class Decision:
    command: Command
    forecasts: tuple[Features,...]  # Bernoulli marginals in legal order

    def __post_init__(self):
        require(command(self.command) and vector(self.forecasts,256,1))
        for row in self.forecasts:
            require(vector(row,128,1) and all(number(x) and 0<=x<=1 for x in row))
        require(len(set(map(len,self.forecasts)))==1)

    def check(self, view):
        require(type(view) is View and self.command in view.legal
                and len(self.forecasts)==len(view.legal))


@dataclass(frozen=True, slots=True)
class Step:
    pre: View
    decision: Decision
    post: View
    paid: int
    terminal: bool

    def __post_init__(self):
        require(type(self.pre) is View and type(self.post) is View
                and type(self.decision) is Decision and type(self.terminal) is bool)
        self.decision.check(self.pre)
        idx = self.pre.legal.index(self.decision.command)
        require(uint(self.paid) and self.paid==self.pre.prices[idx])
        require(self.post.remaining+1==self.pre.remaining)
        require(self.terminal==(not self.post.legal))
        require(self.terminal or self.post.remaining>0)


@dataclass(frozen=True, slots=True)
class Bill:
    steps: int=0
    readings: int=0
    fees: int=0
    resets: int=0
    replays: int=0
    simulations: int=0
    proposals: int=0
    rejected: int=0
    fits: int=0
    updates: int=0
    calls: int=0
    stored: int=0
    traffic: int=0
    cpu_ns: int=0
    wall_ns: int=0
    peak_kib: int=0

    def __post_init__(self):
        require(all(type(v) is int and v>=0 for v in asdict(self).values()))
        require(self.rejected<=self.proposals)


def dump(message):
    require(type(message) in (Step,View,Goal,Bill,Decision))
    s=json.dumps(dict(version=VERSION,kind=type(message).__name__,payload=asdict(message)),
                 separators=(',',':'),sort_keys=True,allow_nan=False)
    require(len(s)<=LIMIT)
    return s


def unique(pairs):
    require(len(dict(pairs))==len(pairs))
    return dict(pairs)


def freeze(x):
    if type(x) is list:
        return tuple(map(freeze,x))
    return x


def decode(cls, obj):
    require(type(obj) is dict and set(obj)=={f.name for f in fields(cls)})
    return cls(**{f.name: decode(f.type,obj[f.name]) if f.type in (View,Goal,Decision)
                  else freeze(obj[f.name]) for f in fields(cls)})


def load(s, cls):
    require(cls in (Step,View,Goal,Bill,Decision) and type(s) is str and len(s)<=LIMIT)
    try:
        r=json.loads(s,object_pairs_hook=unique)
        require(type(r) is dict and set(r)=={'version','kind','payload'}
                and uint(r['version']) and r['version']==VERSION and r['kind']==cls.__name__)
        return decode(cls,r['payload'])
    except (TypeError,RecursionError,OverflowError) as exc:
        raise ValueError("invalid record") from exc
