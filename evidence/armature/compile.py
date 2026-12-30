"""Compile a signed-axis serial chain using ordinary D01 integer operations."""
from bookflow.compile import Emitter
from lab.graph import check


def pack(vector,*tail):
    """Encode an integer vector, passed as a triple or three arguments."""
    xyz = (vector,*tail) if tail else vector
    check(type(xyz) in (tuple,list) and len(xyz)==3)
    check(all(type(t) is int and -24<=t<=24 for t in xyz))
    x,y,z = xyz
    return ((x+32)*64+y+32)*64+z+32


def unpack(code):
    check(type(code) is int and 0<=code<64**3)
    xyz = [code//place%64-32 for place in (4096,64,1)]
    check(pack(xyz)==code)
    return xyz


def validate(program):
    check(type(program) is list and 1<=len(program)<=6)
    for link in program:
        check(type(link) is list and len(link)==4)
        axis,offset,drives,play = link
        check(type(axis) is int and 1<=abs(axis)<=3)
        check(type(offset) is list and len(offset)==3 and
              all(type(v) is int and -4<=v<=4 for v in offset))
        check(type(drives) is list and 1<=len(drives)<=2 and
              all(type(i) is int and 0<=i<6 for i in drives) and drives==sorted(set(drives)))
        check(type(play) is int and play in (0,1))


def negate(e,value):
    return e.node('affine',value,-1,0)


def engage(e,delta):
    """Keep the most recent nonzero direction. A reversal consumes one pulse."""
    cell = e.cell()
    old = e.read(cell)
    zero = e.literal(0)
    e.write(cell,e.choose(e.eq(delta,zero),old,delta))
    return e.choose(e.eq(delta,negate(e,old)),zero,delta)


def phase(e,delta):
    """Emit the old angle and schedule one signed step modulo four."""
    cell = e.cell()
    angle = e.read(cell)
    index = e.node('affine',e.add(angle,delta),1,1)
    e.write(cell,e.gather(index,[3,0,1,2,3,0]))
    return angle


def rotate(e,xyz,axis,angle):
    """The ordered pair perpendicular to a signed axis turns (a,b) into (-b,a)."""
    j = abs(axis)-1
    s = 1 if axis>0 else -1
    u,v = (j+s)%3,(j-s)%3
    a,b = xyz[u],xyz[v]
    na,nb = negate(e,a),negate(e,b)
    q1,q2,q3 = (e.eq(angle,e.literal(k)) for k in (1,2,3))
    result = list(xyz)
    result[u] = e.choose(q1,nb,e.choose(q2,na,e.choose(q3,b,a)))
    result[v] = e.choose(q1,a,e.choose(q2,nb,e.choose(q3,na,b)))
    return result


def encode(e,xyz):
    x,y,z = xyz
    xy = e.add(e.node('affine',x,64,32*64+32),y)
    return e.add(e.node('affine',xy,64,32),z)


def build(program):
    """Return a D01 Program. Append token 12 to read the final position."""
    validate(program)
    e = Emitter()
    command = e.node('input')
    xyz = [e.literal(0)]*3
    for axis,offset,drives,play in reversed(program):
        pulse = [int(k in drives) for k in range(6)]
        delta = e.gather(command,pulse+[-v for v in pulse]+[0])
        angle = phase(e,engage(e,delta) if play else delta)
        translated = [e.node('affine',ref,1,b) if b else ref
                      for ref,b in zip(xyz,offset,strict=True)]
        xyz = rotate(e,translated,axis,angle)
    return e.finish(encode(e,xyz))
