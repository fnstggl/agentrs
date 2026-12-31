"""Audit forest assignments, forked observations, meter and deployment goals."""
from pathlib import Path
from collections import Counter
from itertools import product
import sys
if __package__:
    from . import late_math as a
else:
    import late_math as a
s,h,require=a.s,a.h,a.require


def first(x,y):
    return next((j for j,(p,q) in enumerate(zip(x,y,strict=True),1) if p!=q),None)


def proof(x,nx):
    # Under both changed laws every allowed mask has a nonempty row for
    # either starting position. A single-root path extends one edge at a time.
    for mask in (6,9,7,11,13,14):
        require(mask&3 and mask&12,'total source')
    for w in x[2:24]+nx[24:]:
        i,_=s.token(w[0])
        visited={i}
        for tok in w[1:]:
            _,src,dst=s.token(tok)
            require(src==i and dst not in visited,'rooted path')
            visited.add(dst)
            i=dst
        require(len(visited)==4,'spanning')
    # Verify catalog-wide separation on all three conflict probes.
    for masks,verdict in (((6,9),0),((7,11,13,14),1)):
        for p in masks:
            require(s.feasible([x[24],x[25],x[31]],False,[p]*5)==[verdict]*3,'separator')


def verify(tape,x,nx):
    g,k=tape['g'],tape['k']
    y,ny=tape['y'],tape['ny']
    require(tape['x']==x and tape['nx']==nx and s.sha([x,y])==tape['sha'],'schedule')
    require(y==s.replies(g,k,x) and ny==s.replies(g,k,nx) and y[:24]==ny[:24],'sensor')
    require(all(type(u) is int for u in y+ny),'replies')
    bill=a.tariff(x,nx)
    require(tape['bill']==dict(prefix=bill['common'],actual=bill['charged'],
                               neutral=bill['neutral'],total=bill['fork']),'meter')
    require(h.eligible(tape['cost']) and bill['fork']['actions']<=256,'exposure caps')


def review(folder):
    tapes=h.read(folder,'late-tapes')
    goals=h.read(folder,'late-goals')
    x,nx=a.paths()
    proof(x,nx)
    blocked=set(map(tuple,x+nx))
    cases=[]
    totals=Counter()
    for g in s.GROUPS:
        initial,excluded,held,retry=s.goals(g,blocked)
        for k in s.LAWS:
            r=tapes[g,k]
            verify(r,x,nx)
            totals.update(r['bill']['total'])
            q=goals[g,k]
            require(q['initial']==initial and q['x']==held and q['excluded']==excluded,
                    'strata and exclusion')
            require(q['truth']==s.site(g,k).prices(held) and q['digest']==s.sha(held),'prices')
        left,right=(tapes[g,k] for k in ('Mesh','Stop'))
        mesh,stop=(s.site(g,k) for k in ('Mesh','Stop'))
        clean=first(mesh.clean(x),stop.clean(x))
        visible=first(left['y'],right['y'])
        require(clean==25 and (visible is None or visible>=25)
            and mesh.prices(nx)==stop.prices(nx) and left['ny']==right['ny'],'matched twinning')
        cases.append(dict(g=g,clean=clean,actual=visible,drop=excluded,
                differences=[i+1 for i in range(32) if left['y'][i]!=right['y'][i]]))
    return dict(orders=s.sha([x,nx]),unique=len(blocked),rates=a.tariff(x,nx),totals=totals,
             clocks=h.timing(r['cost'] for r in tapes.values()),pairs=cases,
             evidence=s.sha(list(tapes.values())),goals=s.sha(list(goals.values())))


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints')
    print(s.canonical(review(folder)).decode())
