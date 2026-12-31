"""Independent fixed interventions. No simulator or group access."""
from random import Random


def schedule(buyer):
    if buyer not in ('blind','blocks'):
        raise ValueError('policy')
    r = Random({'blind':17605,'blocks':76429}[buyer])
    x = [[[],[]],[[0],[0]]]
    for i in range(30):
        if buyer=='blind':
            pair = [[r.randrange(256) for _ in range(6)] for _ in range(2)]
        else:
            a,b,c,d = [r.randrange(256) for _ in range(4)]
            pair = [[a]*6,[b,c,c,d,d,d]]
            if i%2:
                pair.reverse()
        x.append(pair)
    return x
