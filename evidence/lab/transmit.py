"""The only donor-dependent input to adaptation is a 14-byte routing fragment."""
from struct import pack,unpack
import numpy as np
from .graph import check
from .sparse_writes import validate,dispatch,learned
from .bindings import unpack as observations,run_mode
from .prefill import OBSERVED

MASK = (1<<14)-1


def extract(model):
    validate(model)
    _,laws,masks = model
    words = []
    for i in range(7):
        v = masks[i]&MASK
        words.append(v|(laws[i]<<14) if v else 0)
    return pack('<7H',*words)


def read(message):
    check(type(message) is bytes and len(message)==14)
    q = unpack('<7H',message)
    check(all(v<1<<15 and v!=1<<14 for v in q))
    return q


def rotate(message,step=1):
    check(step in (1,13))
    data = []
    for v in read(message):
        m = v&MASK
        r = ((m<<step)&MASK)|(m>>(14-step))
        data.append((v&~MASK)|r)
    return pack('<7H',*data)


def bind(net,x,y,roles,message):
    w,r = roles
    check(len(w)==len(set(w))==14 and len(r)==len(set(r))==7)
    check(all(type(v) is int and 0<=v<21 for v in w+r))
    q = read(message if message is not None else bytes(14))
    direct = dispatch(x,y)
    if direct is None:
        base,_ = learned(net,x,y)
    else:
        base = direct
    shift,laws,masks = base
    _,_,ids,amount,reader,present,truth = observations(x,y)
    out = [shift,laws.copy(),masks.copy()]
    changes = []
    for j,b in enumerate(r):
        mask = sum(1<<u for i,u in enumerate(w) if q[j]>>i&1)
        merged = masks[b]|mask
        law = q[j]>>14 if mask else laws[b]
        def error(bits,mode):
            if shift:
                # Shift dispatch cannot use imported memory.
                return 0
            used = (((bits>>ids)&1)!=0)&present
            arg = run_mode(mode,used,amount)
            return int(np.abs(OBSERVED[b%7,arg]-truth)[reader==b].sum())
        old,new = error(masks[b],laws[b]),error(merged,law)
        accept = bool(direct is None and mask and new<=old)
        if accept:
            out[1][b],out[2][b] = law,merged
        changes.append([old,new,accept])
    validate(out)
    return out,dict(direct=direct is not None,checks=changes)
