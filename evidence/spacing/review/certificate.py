"""Finite integer checks for the classifier and the least-squares head bound."""
from itertools import combinations,product
import numpy as np
if __package__:
    from . import instrument as instr
else:
    import instrument as instr


def check(cond):
    if not cond:
        raise ValueError('certificate failure')


def edges(row,fuse):
    joined = 0
    pos = 0
    while pos+1<len(row):
        if row[pos]%3==row[pos+1]//3:
            joined += 1
            pos += int(fuse)
        pos += 1
    return joined


def check_codes():
    sig,balanced = {},{}
    for f in (False,True):
        for a,pattern in enumerate(instr.SCAN):
            values = [edges([a if x=='0' else g for x in pattern],f) for g in range(9)]
            partitions = {tuple(i for i,v in enumerate(values) if v==j) for j in values}
            expected = ({(0,),(1,2),(3,6),(4,8),(5,7)} if a==0 else
                        {(0,),(1,2,7),(3,),(4,),(5,),(6,),(8,)})
            check(partitions==expected and len(pattern)==16)
            if a==1:
                check(values[1]==0 and all((values[i]>=4)==(i in (0,4,8)) for i in range(9)))
                check(all((values[i]<8)==f for i in (0,4,8)))
                check([edges([3,3,g,g]*4,f) for g in (1,2,7)]==[7,4,3])
            sig[f,a] = values
        for group,pair in instr.PAIRED.items():
            out = {}
            for low in combinations(range(4),2):
                v = [0,4]+[group[int(i not in low)] for i in range(4)]
                target = [v[int(ch)] for ch in pair[int(f)]]
                check(len(target)==16)
                out[edges(target,f)] = v[2:]
            check(len(out)==6 and out==instr.choices(group,f))
            balanced[f,group] = out
    # Both types of full joins can indicate the same scale loss. A single
    # joining pair at mixed weight exactly breaks every such two-way tie.
    for a,b in product(range(80,113),range(8,25)):
        codes = set()
        for cap,c in product((8,15),range(16,33)):
            w = (a*16-cap*c+4)//8
            check(w<16*((a+4)//8)-8<=2*a)
            codes.add((w,(2*a+b-c+4)//8))
        check(len(codes)==34)
    return sig,balanced


def patterns(kind,sig,balanced):
    # Return all join-count multisets of the length-16 rows and whether
    # the scale was inferred from a loop or two-way relation.
    fuse = kind=='Fuse'
    limit = 8 if fuse else 15
    if kind in ('Keep','Flip'):
        yield [0]*8,False
        return
    if kind=='Repeat':
        scan = instr.SCAN[0]
        adjacent = sum(a==b for a,b in zip(scan,scan[1:]))
        check(adjacent==sig[False,0][4])
        yield [15,15]+[adjacent]*17+[15,0],True
        return
    # Loop anchor with the first nonidentical class a nonloop or a loop.
    loop = [limit]+sig[fuse,0]*2
    codes = [[j for j,v in balanced[fuse,pair].items() if pair!=(4,8) or v[0]==4]
             for pair in instr.PAIRED]
    for calibration in ([0],[limit,0]):
        for extension in product(*codes):
            yield loop+calibration+list(extension),True
    # Nonloop anchor. Stop when the unobserved labels have only one type.
    nonloop = [0]+sig[fuse,1]*2
    for calibration,scale in (([limit],True),([0,limit,limit],True),([0,7,8],False)):
        for seq in product((1,2,7),repeat=5):
            if sorted(seq)!=[1,2,2,7,7]:
                continue
            k = next(i for i in range(5) if len(set(seq[i:]))==1)
            yield nonloop+calibration+[edges([3,3,g,g]*4,fuse) for g in seq[:k]],scale


def residual(u):
    return 8*((u+4)//8)-u


def verify():
    sig,balanced = check_codes()
    report = {}
    # All operations in the finite inequality check are signed integers.
    a,b = np.indices((8,8),dtype=np.int64).reshape(2,-1)
    p,q = residual(a),residual(a+b)
    for law in ('Keep','Flip','Repeat','Touch','Fuse'):
        M = dict(Repeat=15,Touch=15,Fuse=8).get(law,0)
        final = dict(Repeat=47,Touch=47,Fuse=24).get(law,0)
        shapes = set((tuple(sorted(hist)),flag) for hist,flag in patterns(law,sig,balanced))
        covered,worst = 0,0
        for c in range(16,33):
            # The extra two-glyph calibration is used only on an ambiguous loss.
            for size in {len(v) for v,_ in shapes}:
                for extra in (0,1):
                    rows = [v for v,flag in shapes if len(v)==size and
                            int(flag and (c*M+3)//8 in (30,32))==extra]
                    if not rows:
                        continue
                    worst = max(worst,size+extra+2)
                    remaining = 30-size-extra
                    check(remaining>=3)
                    matrix = np.array(rows,dtype=np.int64)
                    err = residual(-c*matrix)
                    e2 = residual(2*a+b-c)*extra
                    n2 = 2+4*extra+256*(30-extra)
                    xj = 2*extra+16*matrix.sum(axis=1,keepdims=True)
                    jj = extra+(matrix*matrix).sum(axis=1,keepdims=True)
                    xe = p+q+2*e2+16*err.sum(axis=1,keepdims=True)
                    je = e2+(err*matrix).sum(axis=1,keepdims=True)
                    ok = np.zeros_like(xe,dtype=bool)
                    for j in range(M+1):
                        for t in (range(1,remaining+1) if j else (0,)):
                            cross = xj+16*j*t
                            square = jj+j*j*t
                            first = xe+16*t*residual(-c*j)
                            second = je+t*j*residual(-c*j)
                            if M:
                                det = n2*square-cross*cross
                                dx = first*square-second*cross
                                dz = second*n2-first*cross
                            else:
                                det,dx,dz = n2,first,0
                            check(np.all(det>0))
                            bound = np.maximum(abs(48*dx),abs(48*dx+final*dz))
                            # 8-scaled width residual <= 7.5, i.e. <= 15/16 pixel.
                            ok |= 2*(257*bound+24*abs(q-p)*det)<=15*257*det
                        if ok.all():
                            break
                    check(ok.all())
                    covered += ok.size
        check(covered==len(shapes)*17*64)
        report[law] = dict(shapes=len(shapes),scale_cases=covered,max_lines=worst)
    return dict(bound=[15,16],classes=report,scans={str(k):v for k,v in sig.items()})
