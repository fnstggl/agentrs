"""Six reset traces to screen a proposed 16-edge logger. Only public masks and replies."""
from itertools import combinations

PAIRS=tuple((1<<i)|(1<<j) for i,j in combinations(range(16),2))
OPEN=([0]*8,[65535,0]*4)


def ordered(edges):
    values=tuple(edges)
    if len(values)!=16 or any(type(v) is not int or v not in PAIRS for v in values):
        raise ValueError('sixteen two-bit masks required')
    if len(set(values))!=16:
        raise ValueError('duplicate')
    return [v for v in PAIRS if v in values]


def probes(edges):
    """Test 12 public edges, then distinguish the two update rules."""
    pairs=ordered(edges)
    words=[list(v) for v in OPEN]
    for i in (0,4,8):
        words.append([x for pair in pairs[i:i+4] for x in (pair,0)])
    a=pairs[0]&-pairs[0]
    return words+[[a,pairs[0]^a]*4]


def decide(edges,y):
    ordered(edges)
    if len(y)!=6 or any(len(t)!=8 or any(type(v) is not int or v not in (0,1)
                                        for v in t) for t in y):
        raise ValueError('six binary response rows required')
    mismatches=sum(y[0])+8-sum(y[1])
    flip=int(mismatches>8)
    votes=sum(bit^flip for row in y[2:5] for bit in row)
    mode_votes=sum(bit^flip for bit in y[5][1:])
    return dict(flip=flip,anchor_errors=min(mismatches,16-mismatches),votes=votes,
                accepted=votes>=15,mode_votes=mode_votes,
                mode='Adjacent' if mode_votes>=4 else 'Posted')
