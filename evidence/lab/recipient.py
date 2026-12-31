"""Capacity-matched expression slots for the survey recipient."""
from bookflow.compile import Emitter
from .graph import check
from .traverse import STEP
from .waypoint import CODES


def build(code,field):
    check(type(code) is list and all(type(i) is int for i in code) and tuple(code) in CODES)
    check(type(field) is list and len(field)==576 and all(type(x) is int and x in (0,1) for x in field))
    e=Emitter()
    token=e.node('input')
    init,pos,prev,mem,d=e.bank([0,0,0,0,4])
    first=e.eq(e.read(init),e.literal(0))
    one=e.literal(1)
    e.write(init,one)
    cmd=e.choose(first,e.literal(4),token)
    move=e.add(e.node('affine',e.read(pos),5,0),cmd)
    p=e.choose(first,token,e.gather(move,STEP))
    e.write(pos,p)
    s=e.gather(p,field)
    last=e.read(prev)
    kept=e.read(mem)
    e.write(prev,s)
    same=e.eq(e.read(d),cmd)
    e.write(d,cmd)
    read=[last,kept]
    source=[kept,last,s]
    ref=e.choose(same,read[code[1]],read[code[0]])
    # A dedicated input wire keeps the two selectors distinct under CSE.
    repeat=e.node('affine',source[code[3]],1,0)
    write=e.choose(same,repeat,source[code[2]])
    e.write(mem,e.choose(first,s,write))
    return e.finish(e.choose(e.eq(s,ref),one,e.literal(2)))
