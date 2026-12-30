"""Conventional calibration via integer moments and incidence-cycle reconstruction."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations,permutations,product
from numbers import Integral

AXES = (1,-1,2,-2,3,-3)
ZERO = (0,0,0)
PLAY = ((),)+tuple(combinations(range(6),3))


class Exhausted(Exception):
    pass


def charge(bill,key):
    if bill['work']>=bill['limit']:
        raise Exhausted
    bill[key] += 1
    bill['work'] += 1


def validate(ok,reason):
    if not ok:
        raise ValueError(reason)


def add(u,v):
    return (u[0]+v[0],u[1]+v[1],u[2]+v[2])


def sub(u,v):
    return (u[0]-v[0],u[1]-v[1],u[2]-v[2])


def rotate(axis,k,v):
    i = abs(axis)-1
    a,b = (i+1)%3,(i+2)%3
    k = k%4 if axis>0 else (-k)%4
    result = list(v)
    if k==1:
        result[a],result[b] = -v[b],v[a]
    if k==2:
        result[a],result[b] = -v[a],-v[b]
    if k==3:
        result[a],result[b] = v[b],-v[a]
    return tuple(result)


def move(axis,t,u):
    return sub(rotate(axis,t,u),u)


def curve(a,b,u,v):
    values = []
    for t in (1,2,3):
        values.extend(add(move(a,t,u),rotate(a,t,move(b,t,v))))
    return tuple(values)


@lru_cache(None)
def decode(a,b):
    # Four-column exact left inverse on any pair except opposite parallel axes.
    coords = [idx for idx in range(6) if idx not in (abs(a)-1,abs(b)+2)]
    columns = []
    for j in coords:
        unit = [0]*6
        unit[j] = 1
        columns.append(curve(a,b,unit[:3],unit[3:]))
    eq = [[Fraction(n) for n in row]+[Fraction(int(j==i)) for j in range(9)]
          for i,row in enumerate(zip(*columns))]
    for j in range(4):
        pivot = next(i for i in range(j,9) if eq[i][j])
        eq[j],eq[pivot] = eq[pivot],eq[j]
        d = eq[j][j]
        eq[j] = [v/d for v in eq[j]]
        for i in range(9):
            if i!=j:
                eq[i] = [v-eq[i][j]*w for v,w in zip(eq[i],eq[j])]
    return [(coord,[(q,v) for q,v in enumerate(row[4:]) if v]) for coord,row in zip(coords,eq)]


def options(displacements):
    y = tuple(t for d in displacements[:3] for t in d)
    candidates = []
    for a,b in product(AXES,repeat=2):
        if a==-b:
            # Curve determines only U_first minus U_second in this case.
            d = tuple(-x//2 for x in displacements[1])
            if d[abs(a)-1]==0 and curve(a,b,d,ZERO)==y:
                candidates.append((a,b,d,None))
        else:
            projection = [0]*6
            for j,weights in decode(a,b):
                val = sum(c*y[i] for i,c in weights)
                if val.denominator>1 or abs(val)>24:
                    break
                projection[j] = int(val)
            else:
                u,v = tuple(projection[:3]),tuple(projection[3:])
                if curve(a,b,u,v)==y:
                    candidates.append((a,b,u,v))
    return candidates


def follow(link,point):
    a,b,u,v = link
    axis,m = point
    if a==axis and (v is None or u==m):
        yield (b,sub(m,u) if v is None else v),True
    if b==axis and (v is None or v==m):
        yield (a,add(m,u) if v is None else u),False


def rings(edges,bill):
    # Start with the lowest-numbered determined edge. The simple cycle is
    # connected, so its singular opposite-axis edges can be filled in sequence.
    def visit(motors,points,arrows):
        for i in range(6):
            if i in motors:
                continue
            for info in edges[i]:
                charge(bill,'join_checks')
                if i<motors[0] and info[-1] is not None:
                    bill['anchor_skips'] += 1
                    continue
                found = False
                for p,direction in follow(info,points[-1]):
                    found = True
                    bill['directions'] += 1
                    if len(motors)==5:
                        if p==points[0]:
                            bill['cycles'] += 1
                            yield motors+(i,),points,arrows+(direction,)
                        else:
                            bill['not_closed'] += 1
                    elif max(map(abs,p[1]))<=24:
                        yield from visit(motors+(i,),points+(p,),arrows+(direction,))
                    else:
                        bill['point_bounds'] += 1
                if not found:
                    bill['no_match'] += 1
    for i,choices in enumerate(edges):
        for a,b,u,v in choices:
            if v is not None:
                bill['anchors'] += 1
                yield from visit((i,),((a,u),(b,v)),(True,))


@lru_cache(None)
def orders(arrows):
    def fits(p):
        pos = list(map(p.index,range(6)))
        return all((pos[i]<pos[(i+1)%6])==forward for i,forward in enumerate(arrows))
    return tuple(p for p in permutations(range(6)) if fits(p))


def offsets(points,rest,bill):
    # S_i is the rest-frame sum from joint i to the tip. Its axial component
    # is free. Keep one suffix construction for each feasible integer S_i.
    states = {ZERO:[]}
    for j in range(5,-1,-1):
        axis,u = points[j]
        k = abs(axis)-1
        left = points[j-1][1][k] if j>0 else None
        right = points[j+1][1][k] if j<5 else 0
        lo = max(right-4,left-4) if j else right-4
        hi = min(right+4,left+4) if j else right+4
        saved = {}
        for h in range(lo,hi+1):
            charge(bill,'axial_trials')
            now = u[:k]+(h,)+u[k+1:]
            if j==0 and max(map(abs,sub(rest,now)))>10:
                bill['translation_skips'] += 1
                continue
            for tail,path in states.items():
                charge(bill,'offset_trials')
                d = sub(now,tail)
                if d!=ZERO and max(map(abs,d))<=4:
                    saved[now] = [list(d)]+path
                    break
        if not saved:
            return None
        states = saved
    s,path = next(iter(states.items()))
    return path,list(sub(rest,s))


def shapes(edges,rest,bill):
    for motors,verts,arrows in rings(edges,bill):
        legal = orders(arrows)
        bill['precedence_skips'] += 720-len(legal)
        for order in legal:
            charge(bill,'orders')
            axes = [abs(verts[v][0]) for v in order]
            if any(i==j for i,j in zip(axes,axes[1:])):
                bill['adjacency_skips'] += 1
                continue
            points = [verts[v] for v in order]
            if any(max(map(abs,u))>4*(6-j) for j,(ax,u) in enumerate(points)):
                bill['reach_skips'] += 1
                continue
            choice = offsets(points,rest,bill)
            if choice is None:
                bill['offset_skips'] += 1
                continue
            path,translation = choice
            drives = [sorted([motors[v-1],motors[v]]) for v in order]
            bill['shapes'] += 1
            yield [[axis,d,pair,0] for (axis,u),d,pair in zip(points,path,drives)],translation


def simulate(links,translation,commands,bill=None):
    angles = [0]*6
    previous = [0]*6
    for cmd in [None]+list(commands):
        if cmd is not None:
            if bill is not None:
                charge(bill,'pulses')
            sign = 1 if cmd<6 else -1
            for i,(_,_,drives,play) in enumerate(links):
                if cmd%6 in drives:
                    if not play or previous[i]!=-sign:
                        angles[i] = (angles[i]+sign)%4
                    previous[i] = sign
        out = ZERO
        for j in reversed(range(6)):
            a,d,p,t = links[j]
            out = rotate(a,angles[j],add(out,d))
        yield list(add(out,translation))


def fits(pair,records,bill):
    for x,y in records:
        for z,v in zip(simulate(*pair,x,bill),y,strict=True):
            if tuple(v)!=tuple(z):
                return False
    return True


def static_model(rest,records,bill):
    # If all six curves vanish, a nonparallel edge has both U values zero.
    # Zero propagates around the cycle, even through opposite-axis edges.
    bill['static_class'] = 1
    for first in (1,2,3):
        points = [(first if j%2==0 else 1+first%3,ZERO) for j in range(6)]
        solution = offsets(points,rest,bill)
        if solution is not None:
            path,translation = solution
            links = [[a,path[j],sorted((j,(j+1)%6)),0] for j,(a,u) in enumerate(points)]
            if fits((links,translation),records,bill):
                return [(links,translation)]
            break
    return []


def recover(paid,limit=500000):
    """Return public-evidence-compatible (links,translation) tuples and counts.

    A complete non-static run retains all signed axes, drives, play masks and
    perpendicular tail moments and one feasible axial realization for each.
    Empty support after exhaustion is inconclusive. No host access is used.
    """
    validate(len(paid)>=6 and type(limit) is int and limit>=0,'commissioning count or budget')
    data = []
    for cmd,tape in paid:
        validate(len(cmd)==6 and all(isinstance(x,Integral) and 0<=x<12 for x in cmd),'input')
        validate(len(tape)==7 and all(len(v)==3 and all(isinstance(t,Integral) for t in v)
                 for v in tape),'observation')
        data.append((list(map(int,cmd)),[tuple(map(int,v)) for v in tape]))
    bill = Counter(limit=limit,work=0,capped=0,complete=1,static_class=0,timeout=0,
                   accepted=0,empty=1,pulses=0)
    rest = data[0][1][0]
    for i,(cmd,tape) in enumerate(data[:6]):
        validate(cmd==[i]*6,'commissioning order')
    if any(t[0]!=rest for c,t in data) or any(t[:3]!=t[4:] for c,t in data[:6]):
        bill['incompatible'] = 1
        return [],dict(bill)
    positive = [r for r in data[6:] if max(r[0])<6]
    other = [r for r in data[6:] if max(r[0])>=6]
    accepted = []
    try:
        if all(v==rest for c,t in data[:6] for v in t):
            accepted = static_model(rest,data[6:],bill)
        else:
            if limit<216:
                raise Exhausted
            edges = [options([sub(v,rest) for v in ys[1:4]]) for cmd,ys in data[:6]]
            count = sum(map(len,edges))
            bill.update(pair_trials=216,work=216,pair_choices=count,pair_rejected=216-count,
                        singular=sum(op[-1] is None for opts in edges for op in opts))
            if all(edges):
                for links,t in shapes(edges,rest,bill):
                    if not fits((links,t),positive,bill):
                        bill['mixed_skips'] += 1
                        continue
                    bill['mixed_fits'] += 1
                    for play in PLAY:
                        charge(bill,'play_trials')
                        g = [[a,d,p,int(j in play)] for j,(a,d,p,_) in enumerate(links)]
                        if fits((g,t),other,bill):
                            if len(accepted)>=4096:
                                bill['storage_cap'] = 1
                                raise Exhausted
                            accepted.append((g,t))
                        else:
                            bill['play_skips'] += 1
    except Exhausted:
        bill['complete'],bill['capped'] = 0,1
    bill['accepted'],bill['empty'] = len(accepted),int(not accepted)
    return accepted,dict(bill)
