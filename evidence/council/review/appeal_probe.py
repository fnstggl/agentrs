"""Six fixed traces identifying the appeal rule. No preferences or labels as inputs."""


def probes():
    pair=[[a,0,b,0,a,0,b,0,a] for a,b in ((1,2),(2,1))]
    return [[0]*9,[0]+[1]*8,*pair,*(w.copy() for w in pair)]


def decide(y):
    if len(y)!=6 or any(len(w)!=8 or any(type(b) is not int or b not in (0,1)
                                        for b in w) for w in y):
        raise ValueError('six rows of eight displayed bits required')
    mismatches=sum(y[0])+(1-y[1][0])+sum(y[1][1:])
    mismatches+=sum(sum(w[::2]) for w in y[2:])
    flip=int(mismatches>16)
    votes=sum(v^flip for w in y[2:] for v in w[1::2])
    return dict(flip=flip,mismatch=mismatches,votes=votes,appeal=votes>=9)


def short_decision(y):
    if len(y)!=4 or any(len(w)!=8 or any(type(b) is not int or b not in (0,1)
                                        for b in w) for w in y):
        raise ValueError('four rows of eight displayed bits required')
    mismatches=sum(y[0])+(1-y[1][0])+sum(y[1][1:])
    flip=int(mismatches>8)
    early=sum(w[1]^flip for w in y[2:])
    late=sum(b^flip for w in y[2:] for b in w[3::2])
    return dict(flip=flip,appeal=late>=4 or (late==3 and early==2))
