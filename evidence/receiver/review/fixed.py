"""Constant sequence of legal purchases, independent of all replies."""
POINTS=(105,8,15,85,60,19,150,153,102,236,195,247,170,240,68,59)


def event(i,parent,metadata,value):
    return ((7*i+parent)*32+metadata)*2+value


def flags(b):
    return (b&1)*4+(b&2)+(b>>2&1)


def context_pair(x):
    # Bits from low to high: equal author, equal section, p flags, q flags.
    current=16*(1-(x&1))+8*(1-(x>>1&1))+flags(x>>2)
    return current,flags(x>>5)


def fixed():
    tape=[[event(1,0,2,1)],[event(1,0,0,1)]]
    tail=[]
    for point in POINTS:
        p,q=context_pair(point)
        word=[event(1,0,p,0),event(2,0,q,1)]
        tape.append(word)
        tail.append(word+[event(3,1,p^31,0),word[1]])
    return tape+tail[:14]


if __name__=='__main__':
    import json
    print(json.dumps(fixed(),separators=(',',':')))
