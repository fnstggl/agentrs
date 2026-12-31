"""Recipient sees just a three-byte fragment and its own purchased words."""
import math
import numpy as np
from . import infer,mass,port
from .learned import DENIALS,spec
from .compile import emit
from .records import require,digest,canonical

ABSENT=b'\xff'*3


def strip(program):
    return ABSENT if program[0]!=-1 else bytes(program[2][0])


def wrong(fragment):
    if fragment==ABSENT:
        return fragment
    return bytes(0 if v else i+2 for i,v in enumerate(fragment))


def restore(empty,original):
    require(empty==ABSENT,'deleted')
    return original[:]


def receive(x,y,fragment):
    port.history(x,y)
    require(type(fragment) is bytes and (fragment==ABSENT or tuple(fragment) in DENIALS),
            'fragment')
    bank,loads,extras=mass.calculate([x],[y],3)
    score=extras[0,:,0]*10
    control,base=infer.control(np.asarray(x),np.asarray(y))
    bypass=bool(base/np.size(x)+np.log(2)>score.max()/np.size(x))
    rated=score.copy()
    if fragment!=ABSENT:
        rated[DENIALS.index(tuple(fragment))]+=math.log(17.)
    index=int(rated.argmax())
    choice=control if bypass else spec(loads[0,index],index)
    return dict(emit(choice),prefix=digest(canonical([x,y])),
                work=dict(fragment=fragment.hex(),scores=score.tolist(),index=index,
                          bypass=bypass,bank=digest(bank.tobytes()),transmitted=len(fragment)))
