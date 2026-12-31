"""Active black-box calibration using only legal packed expressions."""
from itertools import permutations

OPCODES=(1,5,6,0,4,3,2)
RANKS=tuple(permutations((0,1,2)))
LAWS=('priority','pending')

# Templates alternate rating and slot, ending with a rating.
# Slots 0..2 are the target keys in numeric order. Slots 3..5 are a
# previously decoded operation's keys in increasing binding-level order.
ROOT='32504000412'
FIRST='0003130003130'
NEXT={
    0:('60320101302','4123236533330'),
    1:('51300052011','0040452250550'),
    3:('62410041523','0200030225260'),
}

# (anchor, target, Priority word, its six replies, Pending word, its six replies).
# Reply positions use lexicographic order of the six level permutations.
STEPS=(
    (3,2,'10321564102','352614','30544254301','461523'),
    (2,0,'14411035542','123456','34120025542','305264'),
    (3,4,'14516210142','512046','62215524205','520146'),
    (4,1,'32055115544','012453','14215045342','543210'),
    (3,5,'53601512116','104253','64016044220','425031'),
    (3,6,'21653442102','634152','30226544504','562301'),
)


def word(pattern,slots):
    return [int(pattern[0])]+[7*(1+slots[int(pattern[i])])+int(pattern[i+1])
                              for i in range(1,len(pattern),2)]


def start(first,second):
    if first not in NEXT:raise ValueError('unknown initial subtraction result')
    follow=NEXT[first][1]
    hits=[i for i in range(13) if int(FIRST[i])==first and int(follow[i])==second]
    if len(hits)!=1:raise ValueError('inconsistent subtraction trace')
    if hits[0]==12:return 'immediate',(0,1,2)
    mode,perm=divmod(hits[0],6)
    return LAWS[mode],RANKS[perm]


def identify(ask,all_keys=True):
    """Return ((style,keys), reverse, tape). The only device access is ask(list)."""
    tape={'x':[],'y':[]}
    def buy(x):
        y=ask(x.copy())
        if type(y) is not int or not 0<=y<=6:raise ValueError('rating reply')
        tape['x'].append(x)
        tape['y'].append(y)
        return y

    literal=buy([1])
    if literal not in (1,5):raise ValueError('literal calibration')
    reverse=literal==5

    def read(x):
        y=buy(x)
        return 6-y if reverse else y

    groups=[[] for _ in range(7)]
    for b in range(21 if all_keys else 20):
        y=read([1,7*(b+1)+5])
        groups[OPCODES.index(y)].append(b)
    if not all_keys:
        missing=[buttons for buttons in groups if len(buttons)==2]
        if len(missing)!=1:raise ValueError('multiplicity violation')
        missing[0].append(20)
    if any(len(buttons)!=3 for buttons in groups):raise ValueError('unbalanced operations')
    u=read(word(ROOT,groups[3]))
    if u not in NEXT:raise ValueError('unknown association response')
    v=read(word(NEXT[u][0],groups[3]))
    style,perm=start(u,v)
    ranks={3:perm}
    if style!='immediate':
        mode=LAWS.index(style)
        for anchor,target,*table in STEPS:
            pattern,replies=table[2*mode:2*mode+2]
            known=sorted(groups[anchor],key=dict(zip(groups[anchor],ranks[anchor])).__getitem__)
            answer=read(word(pattern,groups[target]+known))
            ranks[target]=RANKS[replies.index(str(answer))]
    mapping=[None]*21
    for f,buttons in enumerate(groups):
        for button,level in zip(buttons,ranks.get(f,(0,1,2)),strict=True):
            mapping[button]=7*level+f
    if sorted(mapping)!=list(range(21)):raise ValueError('dictionary')
    return (style,mapping),reverse,tape
